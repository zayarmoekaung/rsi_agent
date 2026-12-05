#!/usr/bin/env python3
"""rsi.py — a gated recursive-self-improvement loop for a local Ollama model.

Layout it expects (it discovers this itself):

    <root>/
      rsi-agent/      <- this repo (the agent: "self")
      BareSexp/       <- sibling repo it improves ("target")
      ...other repos  <- other siblings, listed in its world map (read-only)

Two loops:
  * Outer (target) loop: propose a small search/replace edit to the target repo ->
    apply on branch rsi/work -> run tests + benchmark -> keep the commit or roll back.
  * Inner (self) loop: every N iterations, reflect on its own journal and rewrite
    its own lessons, strategy and proposer prompt (agent/). Each rewrite is a
    "generation" committed in this repo; if the next generation performs worse,
    it is reverted automatically.

The harness (this file, bench/, config.json) is never modified by the model.
It never pushes and never touches your main branch.

Usage:
    python rsi.py --check                # environment + world map, no changes
    python rsi.py --dry-run -n 1         # propose one edit, show it, apply nothing
    python rsi.py -n 20                  # run 20 iterations
    python rsi.py --reflect              # force one self-reflection now
    python rsi.py --status               # stats per generation
"""

from __future__ import annotations

import argparse
import ast
import difflib
import fnmatch
import json
import os
import py_compile
import random
import re
import shutil
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from fnmatch import fnmatchcase
from pathlib import Path

SELF_DIR = Path(__file__).resolve().parent
ROOT = SELF_DIR.parent
AGENT_DIR = SELF_DIR / "agent"
MEM_DIR = SELF_DIR / "memory"
JOURNAL = MEM_DIR / "journal.jsonl"
GENS = MEM_DIR / "generations.json"

# Globs for files the agent may modify in its own repo.
# Includes tools and skills so the action-loop can create them (Part B/C/D).
SELF_EDITABLE_GLOBS = [
    "agent/lessons.md",
    "agent/strategy.json",
    "agent/prompts/propose.md",
    "agent/tools/**/*.py",
    "agent/skills/**/*.md",
    "agent/requirements.txt",
]

# Legacy list kept for backwards compatibility; prefer SELF_EDITABLE_GLOBS.
SELF_EDITABLE = [g for g in SELF_EDITABLE_GLOBS if "**" not in g]

CFG: dict = {}

# How much of a rejection reason the model, the reflector and the console get to see.
# Reasons put the fix early, but the list of allowed values must still fit.
REASON_CHARS = 300

# Failure classification (A2)
FAILURE_CLASSES = ("infra", "model_format", "gate", "score", "review")

# Patterns that indicate an infrastructure failure (not the model's fault)
INFRA_RE = re.compile(
    r"No module named |"
    r"FileNotFoundError|"
    r"'[a-z_\.]+'.* not found|"
    r"timeout|"
    r"Ollama|connection refused|ECONNREFERR",
    re.I,
)

# ----------------------------------------------------------------------------- action schemas (B)

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": [
            "read_file", "list_files", "grep", "try_reduce",
            "run_tool", "propose_edit", "give_up",
            "write_tool", "delete_tool",
            "write_skill", "delete_skill",
            "request_package"]},
        "args": {"type": "object"},
    },
    "required": ["thought", "action", "args"],
}

TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")

# Forbidden imports/calls in agent tools (C — tripwire, not sandbox)
TOOL_FORBIDDEN_IMPORTS = {"socket", "urllib", "http", "requests", "ctypes", "shutil", "subprocess", "multiprocessing"}
TOOL_FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "os.system", "os.remove",
                        "os.unlink", "os.rmdir", "os.popen"}


# ----------------------------------------------------------------------------- utils

def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


IS_WINDOWS = sys.platform == "win32"


def _kill_tree(p: subprocess.Popen) -> None:
    """Kill a process and everything it started. Killing only the direct child is not enough:
    a grandchild (npx -> node, pytest workers) keeps the output pipes open, and reading them
    then blocks until it exits on its own."""
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=10)
    else:
        import signal
        try:
            os.killpg(p.pid, signal.SIGKILL)  # the child leads its own session (start_new_session)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        p.kill()
    except OSError:
        pass


def run(cmd: list[str], cwd: Path, env: dict | None = None, timeout: int = 120, check: bool = False):
    """Run a subprocess with UTF-8 encoding and process-tree cleanup on timeout.

    Returns a CompletedProcess. On timeout (or Ctrl+C) the whole tree is killed and the
    exception is re-raised, so callers still see subprocess.TimeoutExpired.
    """
    e = os.environ.copy()
    e["PYTHONUTF8"] = "1"
    e["PYTHONIOENCODING"] = "utf-8"
    if env:
        e.update(env)
    group = {} if IS_WINDOWS else {"start_new_session": True}
    p = subprocess.Popen(cmd, cwd=cwd, env=e, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", **group)
    try:
        out, err = p.communicate(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        _kill_tree(p)
        try:
            p.communicate(timeout=10)  # reap it; the pipes close once the whole tree is gone
        except subprocess.TimeoutExpired:
            pass
        raise
    result = subprocess.CompletedProcess(cmd, p.returncode, out, err)
    if check and result.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed in {cwd}:\n{result.stdout}\n{result.stderr}")
    return result


def git(repo: Path, *args: str, check: bool = True) -> str:
    return run(["git", *args], cwd=repo, check=check).stdout.strip()


def match_any(path: str, globs: list[str]) -> bool:
    """Match a posix-style path against a list of glob patterns."""
    return any(fnmatchcase(path, g) or fnmatchcase(path, g.replace("**/", "")) for g in globs)


def load_json(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def journal_entries(last: int | None = None, include_dry: bool = False) -> list[dict]:
    """Journal entries, oldest first. Entries from --dry-run are left out unless asked for:
    a dry run is a human check, so it must not move generation stats, reflection timing,
    focus choice or what the agent learns."""
    if not JOURNAL.exists():
        return []
    lines = [json.loads(l) for l in JOURNAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not include_dry:
        lines = [e for e in lines if not e.get("dry")]
    return lines[-last:] if last else lines


def append_journal(entry: dict) -> None:
    MEM_DIR.mkdir(exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def classify_failure(text: str) -> str:
    """Classify a failure reason string into one of the FAILURE_CLASSES."""
    if INFRA_RE.search(text):
        return "infra"
    keywords = {
        "model_format": ["JSON", "json", "search text not found", "path escapes repo",
                         "file path is empty", "no edits proposed", "not allowed to"],
        "gate": ["pytest", "tsc", "vitest", "failed", "tests", "gate"],
    }
    for cls, kws in keywords.items():
        if any(k in text for k in kws):
            return cls
    return "gate"  # default for test failures


def read_keep_eol(path: Path) -> str:
    """Read a file preserving its native line endings (CRLF stays CRLF)."""
    return path.read_text(encoding="utf-8", newline="")


def write_keep_eol(path: Path, text: str) -> None:
    """Write text preserving the file's existing line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")


def normalise_for_match(text: str) -> str:
    """Normalise line endings for search/replace matching."""
    return text.replace("\r\n", "\n")


def resolve_path(repo: Path, rel: str, editable_globs: list[str]) -> tuple[Path, bool]:
    """Resolve a file path, auto-correcting if needed (A3).

    Returns (resolved_path, was_corrected).
    """
    # Strip quotes and whitespace
    rel = rel.strip().strip("\"'`")
    if not rel:
        raise ValueError("file path is empty")
    rel = rel.replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    rel = rel.lstrip("/")

    path = (repo / rel).resolve()
    if path.exists():
        return path, False

    # Try to find a unique same-named file in editable_globs
    base = Path(rel).name
    candidates = []
    for g in editable_globs:
        for p in repo.glob(g):
            if p.name == base and p.is_file():
                candidates.append(p.relative_to(repo))
    if len(candidates) == 1:
        return repo / candidates[0], True
    if len(candidates) > 1:
        # Pick the candidate with the longest common prefix with the input path
        rel_parts = rel.split("/")
        best = max(candidates, key=lambda c: sum(
            1 for a, b in zip(rel_parts, str(c).replace("\\", "/").split("/")) if a == b
        ))
        return repo / best, True

    # Suggest close matches via difflib
    all_editable = []
    for g in editable_globs:
        for p in repo.glob(g):
            if p.is_file() and p.name != base:
                all_editable.append(str(p.relative_to(repo)))
    close = difflib.get_close_matches(rel, all_editable, n=5, cutoff=0.4)
    hint = f"\nDid you mean one of: {', '.join(close)}" if close else ""
    raise ValueError(f"{rel} does not exist{hint}")


# ----------------------------------------------------------------------------- ollama

def ollama_chat(model: str, system: str, user: str, schema: dict, temperature: float,
                max_tokens: int | None = None) -> dict:
    """Call Ollama /api/chat with a JSON schema (structured output). Returns parsed JSON."""
    opts: dict = {"temperature": temperature, "num_ctx": CFG["num_ctx"]}
    if max_tokens is not None:
        opts["num_predict"] = max_tokens
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "format": schema,
        "options": opts,
        "keep_alive": "10m",
    }
    if CFG.get("think") is not None:
        body["think"] = CFG["think"]

    def post(b):
        req = urllib.request.Request(
            CFG["ollama_url"].rstrip("/") + "/api/chat",
            data=json.dumps(b).encode(), headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=CFG["request_timeout_s"]) as r:
            return json.loads(r.read())

    try:
        resp = post(body)
    except urllib.error.HTTPError as e:
        if "think" in body and e.code == 400:  # model without thinking support
            body.pop("think")
            resp = post(body)
        else:
            raise
    content = resp.get("message", {}).get("content", "")
    if resp.get("done_reason") == "length":
        # The reply hit num_predict and is cut off mid-JSON. Say so, instead of a parse error
        # the model can't learn from.
        raise ValueError(f"reply was cut off at the {opts.get('num_predict', '?')}-token limit before the JSON "
                         f"ended; keep \"thought\" to one short sentence and propose smaller edits")
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    m = re.search(r"\{.*\}", content, flags=re.S)
    if not m:
        raise ValueError(f"model returned no JSON: {content[:300]!r}")
    return json.loads(m.group(0))


# ----------------------------------------------------------------------------- awareness

def discover_world() -> dict:
    """Who am I, where am I, what is around me."""
    siblings = []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir() or d == SELF_DIR or not (d / ".git").exists():
            continue
        siblings.append({
            "name": d.name,
            "branch": git(d, "rev-parse", "--abbrev-ref", "HEAD", check=False),
            "last_commit": git(d, "log", "-1", "--format=%h %s", check=False),
            "role": "target" if d.name == CFG["target_repo"] else "read-only sibling",
        })
    strategy = load_json(AGENT_DIR / "strategy.json", {})
    entries = journal_entries()
    tried = [e for e in entries if e.get("kind") == "target"]
    return {
        "self": {
            "name": SELF_DIR.name,
            "path": str(SELF_DIR),
            "generation": strategy.get("generation", 0),
            "iterations_so_far": len(tried),
            "accepted_so_far": sum(e.get("accepted", False) for e in tried),
            "editable_self_files": SELF_EDITABLE,
            "models": {k: CFG[k] for k in ("proposer_model", "reviewer_model", "reflector_model")},
        },
        "root": str(ROOT),
        "siblings": siblings,
    }


def run_target_python(target: Path, code: str, *argv: str, timeout: int = 20) -> subprocess.CompletedProcess:
    """Run Python code against the target's working-tree package (python/src on rsi/work).

    Agent-written code never runs inside the harness process. `-I` keeps the environment,
    user site and cwd out; the source dir is put first on sys.path inside the child, because
    `-I` ignores PYTHONPATH and would otherwise import an installed copy of the package.
    """
    src = target / "python" / "src"
    prelude = f"import sys; sys.path.insert(0, {str(src)!r})\n"
    return run([sys.executable, "-I", "-c", prelude + code, *argv], cwd=target / "python", timeout=timeout)


_WORLD_BLOCK_CODE = """\
import json
from baresexp import BareSexpDocument
d = json.loads(sys.argv[1])
doc = BareSexpDocument()
for c in d:
    doc = doc.context(name=c["name"], role=c["role"], domain=c["domain"])
print(doc.compile().baresexp)
"""

_dogfood_warned: set[str] = set()


def world_block(world: dict) -> str:
    """Render the world map. Dogfoods BareSexp itself if possible (the target's own
    current code builds the agent's context — improvements to it flow back here)."""
    s = world["self"]
    sib = "; ".join(f"{x['name']}({x['role']},{x['branch']})" for x in world["siblings"])
    plain = (f"self: {s['name']} gen={s['generation']} iterations={s['iterations_so_far']} "
             f"accepted={s['accepted_so_far']}\nroot: {world['root']}\nsiblings: {sib}")
    if not CFG.get("dogfood_baresexp"):
        return plain
    contexts = [
        {"name": "self", "role": f"RSI agent {s['name']} generation {s['generation']}",
         "domain": f"iterations {s['iterations_so_far']} accepted {s['accepted_so_far']}"},
        {"name": "world", "role": f"root {world['root']}", "domain": f"siblings {sib}"},
    ]
    try:
        p = run_target_python(ROOT / CFG["target_repo"], _WORLD_BLOCK_CODE, json.dumps(contexts),
                              timeout=CFG.get("tool_timeout_s", 20))
        out = p.stdout.strip()
        if p.returncode == 0 and out.startswith("("):
            return out
        problem = ((p.stderr or p.stdout).strip().splitlines() or [f"exit code {p.returncode}"])[-1]
    except Exception as e:  # timeout, missing interpreter, ...
        problem = f"{type(e).__name__}: {e}"
    # Say so, once per distinct problem: a silent fallback hid whether dogfooding still worked.
    if problem not in _dogfood_warned:
        _dogfood_warned.add(problem)
        log(f"dogfood: BareSexp could not compile the world block, using plain text ({problem[:200]})")
    return plain


# ----------------------------------------------------------------------------- scoring + gates

def bench(target: Path) -> dict:
    p = run([sys.executable, "-I", str(SELF_DIR / "bench" / "score.py"), "--repo", str(target)],
            cwd=SELF_DIR, timeout=120)
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {"score": 0.0, "error": (p.stderr or p.stdout)[-500:], "worst": []}


def run_gates(target: Path) -> tuple[bool, str]:
    for g in CFG["gates"]:
        if g.get("skip_if_missing") and not (target / g["skip_if_missing"]).exists():
            continue
        cmd = [sys.executable if c == "{python}" else c for c in g["cmd"]]
        exe = shutil.which(cmd[0])          # finds npx.cmd on Windows
        if exe:
            cmd[0] = exe
        try:
            p = run(cmd, cwd=target / g["cwd"], env=g.get("env"), timeout=CFG["gate_timeout_s"])
        except subprocess.TimeoutExpired:
            return False, f"{g['name']}: timeout"
        except FileNotFoundError as e:
            return False, f"{g['name']}: {e}"
        if p.returncode != 0:
            tail = (p.stdout + p.stderr).strip().splitlines()[-25:]
            return False, f"{g['name']} failed:\n" + "\n".join(tail)
    return True, "all gates passed"


# ----------------------------------------------------------------------------- editing

EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "edits": {"type": "array", "items": {"type": "object", "properties": {
            "file": {"type": "string"},
            "search": {"type": "string"},
            "replace": {"type": "string"},
            "op": {"type": "string", "enum": ["replace", "append", "create", "insert_after", "json_append"]},
        }, "required": ["file", "replace"]}},
        "commit_message": {"type": "string"},
    },
    "required": ["thought", "edits", "commit_message"],
}


GRAMMAR_RULES_NAME = "default-rules.json"
# Must match RuleAction / RuleCategory in BareSexp's grammar/types.py and grammar/types.ts.
RULE_ACTIONS = ("remove", "replace", "rewrite", "normalize")
RULE_CATEGORIES = ("politeness", "articles", "auxiliaries", "filler", "conjunctions",
                   "relative-clauses", "verb-form", "prepositions", "pronouns", "structure")


def validate_grammar_rules(rel: str, text: str) -> None:
    """Check every rule in a default-rules.json the way BareSexp's loaders will read it.

    A bad rule (the model kept inventing a "protect" action) would otherwise only fail later
    in a gate, or load and do nothing, with a much less useful message.
    """
    try:
        rules = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{rel} is no longer valid JSON after the edit ({exc}); "
                         f"to add a rule use op \"json_append\" with the rule object as replace") from None
    if not isinstance(rules, list):
        raise ValueError(f"{rel} must stay a JSON array of rule objects")
    seen: set[str] = set()
    for i, r in enumerate(rules):
        # short on purpose: the reason is shown to the model truncated, so the fix must come early
        where = f"rule {r.get('id', '#' + str(i + 1)) if isinstance(r, dict) else '#' + str(i + 1)}"
        if not isinstance(r, dict):
            raise ValueError(f"{where} must be a JSON object")
        missing = [k for k in ("id", "priority", "pattern", "category", "action") if k not in r]
        if missing:
            raise ValueError(f"{where} is missing {', '.join(missing)}; every rule needs "
                             f"id, priority, pattern, category, action")
        if not isinstance(r["id"], str) or not r["id"]:
            raise ValueError(f"{where}: id must be a non-empty string like \"fil-010\"")
        if r["id"] in seen:
            raise ValueError(f"{where}: id {r['id']} is already used; pick a new id")
        seen.add(r["id"])
        if not isinstance(r["priority"], int) or isinstance(r["priority"], bool):
            raise ValueError(f"{where}: priority must be an integer, e.g. 50")
        if r["action"] not in RULE_ACTIONS:
            raise ValueError(f"{where}: no action \"{r['action']}\"; use {', '.join(RULE_ACTIONS[:-1])} or "
                             f"{RULE_ACTIONS[-1]}. Rules only delete or rewrite text, none can protect a word: "
                             f"to keep a word, narrow or disable (\"enabled\": false) the rule that removes it")
        if r["category"] not in RULE_CATEGORIES:
            raise ValueError(f"{where}: no category \"{r['category']}\"; use one of {', '.join(RULE_CATEGORIES)}")
        if not isinstance(r["pattern"], str) or not r["pattern"]:
            raise ValueError(f"{where}: pattern must be a non-empty regex string")
        try:
            re.compile(r["pattern"])
        except re.error as exc:
            raise ValueError(f"{where}: pattern is not a valid regex ({exc}); "
                             f"in JSON write \\\\b for a word boundary") from None
        if r["action"] == "replace" and not isinstance(r.get("replacement"), str):
            raise ValueError(f"{where}: action \"replace\" needs a \"replacement\" string, e.g. \"and \"")
        if "replacement" in r and r["replacement"] is not None and not isinstance(r["replacement"], str):
            raise ValueError(f"{where}: replacement must be a string")
        if "enabled" in r and not isinstance(r["enabled"], bool):
            raise ValueError(f"{where}: enabled must be true or false")


def _json_append(rel: str, text: str, replace) -> str:
    """Append one JSON object (or a list of objects) to the top-level array in a .json file.

    Small models often send `replace` as a real JSON object instead of a string, so a dict
    or list is accepted as is; a string is parsed. Every error says what to send instead.
    """
    if not rel.endswith(".json"):
        raise ValueError(f"json_append only works on .json files that hold a JSON array; "
                         f"{rel} is not one, use op \"replace\" or \"insert_after\" with search text from {rel}")
    if isinstance(replace, str):
        s = replace.strip()
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s)
        s = s.rstrip().rstrip(",")  # a copied array element often keeps its trailing comma
        if not s:
            raise ValueError(f"json_append: replace is empty; put the new rule object in replace, "
                             f"e.g. {{\"id\": \"x-001\", \"priority\": 50, \"pattern\": \"\\\\bfoo\\\\b\", "
                             f"\"category\": \"filler\", \"action\": \"remove\"}}")
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            hint = " (use double quotes for keys and strings, not single quotes)" if "'" in s[:5] else ""
            raise ValueError(f"json_append: replace is not valid JSON in {rel}: {exc}{hint}") from None
    elif replace is None:
        raise ValueError(f"json_append: replace is missing; put the new JSON object for {rel} in replace")
    else:
        obj = replace
    items = obj if isinstance(obj, list) else [obj]
    if not items or not all(isinstance(i, dict) for i in items):
        raise ValueError(f"json_append: replace must be one JSON object like {{\"id\": ...}} "
                         f"(or a list of objects) to add to the array in {rel}, got {type(obj).__name__}")
    try:
        arr = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"json_append: {rel} is not valid JSON ({exc}); use op \"replace\" instead") from None
    if not isinstance(arr, list):
        raise ValueError(f"json_append: {rel} holds a JSON {type(arr).__name__}, not an array; "
                         f"use op \"replace\" with search text from {rel}")
    norm = normalise_for_match(text)
    lines = norm.split("\n")
    m_indent = re.match(r"[ \t]+", lines[1]) if len(lines) > 1 else None
    indent = m_indent.group(0) if m_indent else "  "
    if arr:
        # Insert as text before the closing "]" so the existing entries keep their formatting
        # and the diff shows only the new rule.
        close = norm.rstrip().rfind("]")
        head = norm[:close].rstrip()
        block = ",\n".join(
            "\n".join(indent + ln for ln in json.dumps(i, indent=len(indent), ensure_ascii=False).split("\n"))
            for i in items)
        out = head + ",\n" + block + "\n" + norm[close:].rstrip() + "\n"
    else:
        out = json.dumps(items, indent=indent, ensure_ascii=False) + "\n"
    if json.loads(out) != arr + items:  # never write a file that doesn't parse back to what was meant
        raise ValueError(f"json_append: could not append to {rel} cleanly; use op \"insert_after\" instead")
    return out.replace("\n", "\r\n") if "\r\n" in text else out


def apply_edits(repo: Path, edits: list[dict], editable: list[str], creatable: list[str],
                seen_files: set[str] | None = None) -> list[str]:
    """Apply search/replace edits with support for append, create, insert_after, json_append.

    A4: new operations
    A8: CRLF-aware read/write
    A5: seen_files guard
    Returns the list of touched paths.
    """
    touched = []
    staged: dict[str, str] = {}
    created_new: list[str] = []
    repo_root = repo.resolve()

    for e in edits:
        if not isinstance(e, dict) or not isinstance(e.get("file"), str) or not e["file"].strip():
            raise ValueError("each edit must be an object with a \"file\" path string, "
                             "e.g. {\"file\": \"python/src/baresexp/builder.py\", \"search\": \"...\", \"replace\": \"...\"}")
        if e.get("search") is not None and not isinstance(e["search"], str):
            raise ValueError(f"search must be a string copied exactly from {e['file']}")
        rel = e["file"].strip().replace("\\", "/")
        while rel.startswith("./"):
            rel = rel[2:]
        rel = rel.lstrip("/")

        # Resolve path with auto-correction first (A3)
        path = None
        path_corrected = False
        try:
            path, path_corrected = resolve_path(repo, rel, editable)
            rel = str(path.relative_to(repo)).replace("\\", "/")
        except ValueError as exc:
            raise ValueError(str(exc)) from None

        if repo_root not in path.parents and path != repo_root:
            raise ValueError(f"path escapes repo: {rel}")

        # A5: only edit files the model has seen (check resolved path)
        if seen_files is not None and rel not in seen_files:
            if e.get("op") == "create" or not e.get("search", "").strip():
                pass  # allow creation of new files
            elif not match_any(rel, editable):
                raise ValueError(f"not allowed to edit {rel} (read {rel} first)")
            else:
                raise ValueError(f"read {rel} first")

        exists = path.exists() or rel in staged
        op = e.get("op", "replace")

        # -- create op --
        if op == "create" or (not exists and not e.get("search", "").strip()):
            if not match_any(rel, creatable):
                raise ValueError(f"not allowed to create {rel}")
            content = e.get("replace", "")
            if not isinstance(content, str):
                if not rel.endswith(".json"):
                    raise ValueError(f"replace must be a string with the full text of new file {rel}, "
                                     f"got {type(content).__name__}")
                content = json.dumps(content, indent=2, ensure_ascii=False)
            if rel.endswith(".json"):
                content = content.rstrip("\n") + "\n"
            staged[rel] = content
            created_new.append(rel)
            continue

        if not exists:
            raise ValueError(f"{rel} does not exist")

        # -- editability check --
        if not match_any(rel, editable):
            raise ValueError(f"not allowed to edit {rel}")

        # Read with CRLF preservation (A8)
        text = staged.get(rel, read_keep_eol(path) if path.exists() else "")
        search = str(e.get("search", ""))

        if op == "json_append":
            text = _json_append(rel, text, e.get("replace"))
            staged[rel] = text
            if rel not in touched:
                touched.append(rel)
            continue

        raw_replace = e.get("replace", "")
        if not isinstance(raw_replace, str):
            raise ValueError(f"replace must be a string of file text for op \"{op}\" in {rel}, "
                             f"got {type(raw_replace).__name__}; to add a JSON object to a .json array use op \"json_append\"")
        replacement = raw_replace

        if op == "append":
            # A4: append to end of file
            text = text.rstrip("\n") + "\n" + replacement.lstrip("\n")
            if not text.endswith("\n"):
                text += "\n"
            staged[rel] = text
            if rel not in touched:
                touched.append(rel)
            continue

        if op == "insert_after":
            # A4: insert after the unique search anchor
            if not search:
                raise ValueError("insert_after requires a search anchor")
            norm_text = normalise_for_match(text)
            norm_search = normalise_for_match(search)
            n = norm_text.count(norm_search)
            if n == 0:
                parts = norm_search.split()
                if parts:
                    loose = r"\s+".join(re.escape(p) for p in parts)
                    ms = list(re.finditer(loose, norm_text))
                    if len(ms) != 1:
                        raise ValueError(f"search text not found in {rel}")
                    pos = ms[0].end()
                else:
                    raise ValueError(f"search text not found in {rel}")
            elif n > 1:
                raise ValueError(f"search text matches {n} places in {rel}; include more context")
            else:
                pos = norm_text.index(norm_search) + len(norm_search)
            # Map back to original text position for CRLF files
            insert_text = "\n" + str(replacement)
            text = text[:pos] + insert_text + text[pos:]
            staged[rel] = text
            if rel not in touched:
                touched.append(rel)
            continue

        # -- replace (default) --
        norm_text = normalise_for_match(text)
        norm_search = normalise_for_match(search)
        if not norm_search:
            raise ValueError(f"empty search on existing file {rel}")
        n = norm_text.count(norm_search)
        if n == 0:
            # tolerate trailing-whitespace differences
            parts = norm_search.split()
            if not parts:
                raise ValueError(f"search text not found in {rel}")
            loose = r"\s+".join(re.escape(p) for p in parts)
            ms = list(re.finditer(loose, norm_text))
            if len(ms) != 1:
                raise ValueError(f"search text not found in {rel}")
            # Map positions back to original text for CRLF
            start = ms[0].start()
            end = ms[0].end()
            text = text[:start] + replacement.strip("\n") + text[end:]
        elif n > 1:
            raise ValueError(f"search text matches {n} places in {rel}; include more context")
        else:
            # Replace in original text, mapping from normalised positions
            pos = norm_text.index(norm_search)
            text = text[:pos] + replacement + text[pos + len(norm_search):]
        staged[rel] = text
        if rel not in touched:
            touched.append(rel)

    # Reject invalid grammar rules before anything is written
    for rel, text in staged.items():
        if rel.endswith("/" + GRAMMAR_RULES_NAME) or rel == GRAMMAR_RULES_NAME:
            validate_grammar_rules(rel, text)

    # Write files with CRLF preservation (A8)
    for rel, text in staged.items():
        p = repo / rel
        write_keep_eol(p, text)

    # keep mirrored files identical (TS and Python share the rules JSON)
    for a, b in CFG.get("mirror_files", []):
        for src, dst in ((a, b), (b, a)):
            if src in touched and dst not in touched and (repo / dst).exists():
                shutil.copyfile(repo / src, repo / dst)
                touched.append(dst)

    return touched


def rollback(repo: Path, created: list[str]) -> None:
    git(repo, "reset", "--hard", "HEAD")
    for rel in created:
        p = repo / rel
        if p.exists() and git(repo, "ls-files", rel) == "":
            p.unlink()


# ----------------------------------------------------------------------------- action loop (B) + tools (C) + skills (D) + packages (E)

def truncate_obs(text: str) -> str:
    """Truncate observation output to max_observation_chars."""
    limit = CFG.get("max_observation_chars", 3000)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [truncated] ..."


def action_read_file(repo: Path, args: dict, seen_files: set) -> str:
    """B: read_file {path, start_line?, end_line?} — max 200 lines."""
    rel = args.get("path", "").strip().replace("\\", "/")
    try:
        path, corrected = resolve_path(repo, rel, CFG["editable_globs"])
        rel = str(path.relative_to(repo)).replace("\\", "/")
    except ValueError as e:
        return f"Error: {e}"
    start = args.get("start_line") or 1
    end = args.get("end_line")
    lines = read_keep_eol(path).split("\n")
    if end is None:
        end = min(start + 199, len(lines))
    chunk = lines[start - 1:end]
    seen_files.add(rel)
    result = "\n".join(f"{i + start} | {line}" for i, line in enumerate(chunk))
    return truncate_obs(result)


def action_list_files(repo: Path, args: dict) -> str:
    """B: list_files {glob} — max 100 results."""
    glob_pat = args.get("glob", "*")
    matches = sorted(str(p.relative_to(repo)).replace("\\", "/")
                     for p in repo.glob(glob_pat) if p.is_file())
    return truncate_obs("\n".join(matches[:100]))


def action_grep(repo: Path, args: dict) -> str:
    """B: grep {pattern, glob?} — max 40 hits with line numbers."""
    pattern = args.get("pattern", "")
    glob_pat = args.get("glob", "**/*")
    try:
        re.compile(pattern)
    except re.error as e:
        return f"Invalid regex: {e}"
    results = []
    for p in sorted(repo.glob(glob_pat)):
        if not p.is_file():
            continue
        try:
            text = read_keep_eol(p)
        except Exception:
            continue
        for i, line in enumerate(text.split("\n"), 1):
            if re.search(pattern, line):
                results.append(f"{p.relative_to(repo)}:{i}: {line[:120]}")
                if len(results) >= 40:
                    return truncate_obs("\n".join(results))
    return truncate_obs("\n".join(results)) or "(no matches)"


def action_try_reduce(target: Path, args: dict) -> str:
    """B: try_reduce {text} — runs reduce_natural_language and minimal compile."""
    text = args.get("text", "")
    if not text:
        return "Error: text required"
    # Run against the working tree on rsi/work. (It used to pass PYTHONPATH, which -I ignores,
    # so it silently imported an installed copy of baresexp and showed stale results.)
    timeout = CFG.get("tool_timeout_s", 20)
    try:
        r1 = run_target_python(target, "from baresexp import reduce_natural_language\n"
                               "print(reduce_natural_language(sys.argv[1]).simplified)", text, timeout=timeout)
        reduce_out = r1.stdout.strip() or f"Error: {r1.stderr.strip()[-300:]}"
    except Exception as e:
        reduce_out = f"Error: {e}"
    try:
        r2 = run_target_python(target, "from baresexp import builder\n"
                               "print(builder.minimal().task('t', description=sys.argv[1]).compile(mode='minimal').baresexp)",
                               text, timeout=timeout)
        compile_out = r2.stdout.strip() or f"Error: {r2.stderr.strip()[-300:]}"
    except Exception as e:
        compile_out = f"Error: {e}"
    return truncate_obs(f"reduce:\n{reduce_out}\n\ncompile:\n{compile_out}")


def action_run_tool(repo: Path, target: Path, args: dict) -> str:
    """B: run_tool {name, args_json} — runs an agent-written tool."""
    name = args.get("name", "")
    tool_path = AGENT_DIR / "tools" / f"{name}.py"
    if not tool_path.exists():
        return f"Error: tool {name} not found"
    tool_args = args.get("args", {})
    try:
        r = run([sys.executable, "-I", str(tool_path), json.dumps(tool_args)],
                cwd=target, timeout=CFG.get("tool_timeout_s", 20),
                env={"RSI_TARGET": str(target)})
        return truncate_obs(r.stdout.strip() or r.stderr.strip())
    except Exception as e:
        return f"Error: {e}"


def check_tool_code(code: str) -> str | None:
    """C: Static check on tool code. Returns error message or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"Syntax error: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in TOOL_FORBIDDEN_IMPORTS:
                    return f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in TOOL_FORBIDDEN_IMPORTS:
                return f"Forbidden import: {node.module}"
        elif isinstance(node, ast.Call):
            func = node.func
            name = ""
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name in TOOL_FORBIDDEN_CALLS:
                return f"Forbidden call: {name}"
    return None


def action_write_tool(args: dict, target: Path) -> str:
    """C: write_tool {name, code} — create/update an agent tool."""
    name = args.get("name", "")
    code = args.get("code", "")
    if not TOOL_NAME_RE.match(name):
        return f"Error: invalid tool name '{name}' (must match ^[a-z][a-z0-9_]{{2,40}}$)"
    tools_dir = AGENT_DIR / "tools"
    tools_dir.mkdir(exist_ok=True)
    # Check max tools
    existing = list(tools_dir.glob("*.py"))
    if len(existing) >= CFG.get("max_tools", 12) and not (tools_dir / f"{name}.py").exists():
        return f"Error: max {CFG.get('max_tools', 12)} tools reached"
    # Check max lines
    lines = code.split("\n")
    if len(lines) > 200:
        return f"Error: tool too long ({len(lines)} lines, max 200)"
    # Static check
    err = check_tool_code(code)
    if err:
        return f"Error: {err}"
    # Write and compile check
    tool_path = tools_dir / f"{name}.py"
    tool_path.write_text(code, encoding="utf-8")
    try:
        py_compile.compile(str(tool_path), doraise=True)
    except py_compile.PyCompileError as e:
        tool_path.unlink(missing_ok=True)
        return f"Error: compile failed: {e}"
    # Run selftest
    try:
        tool_env = os.environ.copy()
        tool_env["RSI_TARGET"] = str(target)
        r = run([sys.executable, "-I", str(tool_path), "--selftest"],
                cwd=target, timeout=CFG.get("tool_timeout_s", 20), env=tool_env)
        if r.returncode != 0:
            tool_path.unlink(missing_ok=True)
            return f"Error: selftest failed: {r.stderr.strip()[:200]}"
    except Exception as e:
        tool_path.unlink(missing_ok=True)
        return f"Error: selftest error: {e}"
    # Verify no target changes
    try:
        status = run(["git", "status", "--porcelain"], cwd=target, timeout=10).stdout.strip()
        if status:
            run(["git", "reset", "--hard"], cwd=target, timeout=10)
            run(["git", "clean", "-fd"], cwd=target, timeout=10)
            tool_path.unlink(missing_ok=True)
            return "Error: tool modified target files, reverted and deleted"
    except Exception:
        pass
    # Record tool stats
    stats_path = MEM_DIR / "tool_stats.json"
    stats = load_json(stats_path, {})
    stats[name] = stats.get(name, {"calls": 0, "errors": 0, "accepted_iters": 0})
    stats_path.parent.mkdir(exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    # Commit in rsi-agent repo
    git(SELF_DIR, "add", str(tool_path))
    git(SELF_DIR, "commit", "-q", "-m", f"agent: create tool {name}")
    return f"Tool {name} created successfully"


def action_delete_tool(args: dict) -> str:
    """C: delete_tool {name}."""
    name = args.get("name", "")
    tool_path = AGENT_DIR / "tools" / f"{name}.py"
    if not tool_path.exists():
        return f"Error: tool {name} not found"
    tool_path.unlink()
    # Update stats
    stats_path = MEM_DIR / "tool_stats.json"
    stats = load_json(stats_path, {})
    stats.pop(name, None)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    git(SELF_DIR, "add", str(tool_path))
    git(SELF_DIR, "commit", "-q", "-m", f"agent: delete tool {name}", check=False)
    return f"Tool {name} deleted"


def list_tools() -> list[dict]:
    """C: List available tools with name, description, args."""
    tools_dir = AGENT_DIR / "tools"
    result = []
    for p in sorted(tools_dir.glob("*.py")):
        text = p.read_text(encoding="utf-8")
        m = re.match(r'^"""(.*?)"""', text, re.S)
        header = m.group(1) if m else ""
        nm = p.stem
        desc = ""
        arg_info = ""
        for line in header.split("\n"):
            line = line.strip()
            if line.startswith("name:"):
                nm = line.split(":", 1)[1].strip()
            elif line.startswith("description:"):
                desc = line.split(":", 1)[1].strip()
            elif line.startswith("args:"):
                arg_info = line.split(":", 1)[1].strip()
        result.append({"name": nm, "description": desc, "args": arg_info})
    return result


def action_write_skill(args: dict) -> str:
    """D: write_skill {name, when, body}."""
    name = args.get("name", "")
    when = args.get("when", [])
    body = args.get("body", "")
    if not name or len(body) > 40 * 80:  # ~40 lines
        return "Error: name required, body must be <= 40 lines"
    skills_dir = AGENT_DIR / "skills"
    skills_dir.mkdir(exist_ok=True)
    skill_path = skills_dir / f"{name}.md"
    when_yaml = "\n".join(f"- {w}" for w in when) if isinstance(when, list) else when
    content = f"---\nname: {name}\nwhen:\n{when_yaml}\n---\n\n{body}\n"
    skill_path.write_text(content, encoding="utf-8")
    git(SELF_DIR, "add", str(skill_path))
    git(SELF_DIR, "commit", "-q", "-m", f"agent: {'update' if skill_path.exists() else 'create'} skill {name}")
    return f"Skill {name} written"


def action_delete_skill(args: dict) -> str:
    """D: delete_skill {name}."""
    name = args.get("name", "")
    skill_path = AGENT_DIR / "skills" / f"{name}.md"
    if not skill_path.exists():
        return f"Error: skill {name} not found"
    skill_path.unlink()
    git(SELF_DIR, "add", str(skill_path))
    git(SELF_DIR, "commit", "-q", "-m", f"agent: delete skill {name}", check=False)
    return f"Skill {name} deleted"


def get_matching_skills(focus: str, worst_text: str) -> list[str]:
    """D: Get skills whose 'when' matches the focus file or worst benchmark text."""
    skills_dir = AGENT_DIR / "skills"
    if not skills_dir.exists():
        return []
    matches = []
    search_text = f"{focus} {worst_text}".lower()
    for p in sorted(skills_dir.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        m = re.match(r"---\n(.*?)\n---", text, re.S)
        if not m:
            continue
        front = m.group(1)
        when_m = re.search(r"when:\n((?:- .+\n)*)", front)
        if not when_m:
            continue
        when_lines = when_m.group(1).strip()
        for line in when_lines.split("\n"):
            pat = line.strip().lstrip("- ").lower()
            if pat in search_text:
                body = text.split("---", 2)[-1].strip()
                matches.append(f"### {p.stem}\n{body}")
                break
    return matches[:2]  # max 2 skills


def action_request_package(args: dict) -> str:
    """E: request_package {name, version?, why}."""
    name = args.get("name", "")
    version = args.get("version")
    why = args.get("why", "")
    if not name:
        return "Error: name required"
    allowlist = CFG.get("package_allowlist", [])
    policy = CFG.get("package_policy", "allowlist")
    if name in allowlist:
        # Install with pinning
        if not version:
            try:
                r = run([sys.executable, "-m", "pip", "index", "versions", name],
                        cwd=SELF_DIR, timeout=300)
                versions = re.findall(r"([\d.]+)", r.stdout)
                version = versions[0] if versions else "latest"
            except Exception:
                version = "latest"
        spec = f"{name}=={version}" if version != "latest" else name
        try:
            run([sys.executable, "-m", "pip", "install", spec], cwd=SELF_DIR, timeout=300)
            req_path = AGENT_DIR / "requirements.txt"
            lines = []
            if req_path.exists():
                lines = req_path.read_text(encoding="utf-8").splitlines()
            pinned = f"{name}=={version}" if version != "latest" else name
            if not any(pinned in l for l in lines):
                lines.append(pinned)
            req_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return f"Package {pinned} installed"
        except Exception as e:
            return f"Error installing {name}: {e}"
    elif policy == "ask":
        return f"Requested {name} ({why}). Awaiting human approval (y/N)."
    else:
        # Write to package_requests.md
        req_file = MEM_DIR / "package_requests.md"
        MEM_DIR.mkdir(exist_ok=True)
        entry = f"- {name}{'==' + version if version else ''}: {why}\n"
        if req_file.exists():
            content = req_file.read_text(encoding="utf-8")
            if name not in content:
                content += entry
        else:
            content = "# Package requests\n" + entry
        req_file.write_text(content, encoding="utf-8")
        return f"Requested {name}; a human must approve."


# Placeholders agent/prompts/propose.md must keep; the reflector's prompt edits are refused
# without them, and the action loop falls back to its built-in context if one is missing.
PROMPT_PLACEHOLDERS = ("WORLD", "LESSONS", "BENCH", "FOCUS", "FILE")


def proposer_context(world_block: str, goals: str, lessons: str, recent: str, bench: str,
                     focus: str, file_content: str, editable: str) -> str:
    """The context half of the proposer's prompt, from the agent's own agent/prompts/propose.md.

    This is what the reflector edits with prompt_edit, so its edits must reach the proposer.
    The action protocol after it stays in the harness, where the agent can't break it.
    """
    values = {"WORLD": world_block, "GOALS": goals, "LESSONS": lessons, "RECENT": recent,
              "BENCH": bench, "FOCUS": focus, "FILE": file_content, "EDITABLE": editable}
    try:
        template = (AGENT_DIR / "prompts" / "propose.md").read_text(encoding="utf-8")
    except OSError:
        template = ""
    if template and all("{{" + k + "}}" in template for k in PROMPT_PLACEHOLDERS):
        # one pass, so text inside a value (e.g. a file containing "{{FILE}}") is never re-filled
        return re.sub(r"\{\{([A-Z_]+)\}\}", lambda m: str(values.get(m.group(1), m.group(0))), template)
    return (f"{world_block}\n\nGOALS\n{goals}\n\nLESSONS YOU LEARNED\n{lessons}\n\n"
            f"YOUR RECENT ATTEMPTS\n{recent}\n\nCURRENT BENCHMARK\n{bench}\n\n"
            f"FOCUS FILE: {focus}\n```\n{file_content}\n```\n\nEDITABLE: {editable}")


def build_action_prompt(world_block: str, goals: str, lessons: str, recent: str,
                        bench: str, focus: str, file_content: str, editable: str,
                        actions_log: list[str], seen_files: set, tools: list[dict],
                        skills_list: list[str], pending_packages: str, max_actions: int = 6) -> str:
    """B: Build the prompt for each action turn."""
    tools_block = ""
    if tools:
        tools_block = "\n\nAVAILABLE TOOLS:\n" + "\n".join(
            f"- {t['name']}: {t['description']} (args: {t['args']})" for t in tools
        )
    skills_block = ""
    if skills_list:
        skills_block = "\n\nSKILLS:\n" + "\n---\n".join(skills_list)
    actions_log_str = "\n".join(actions_log[-CFG.get("max_actions_per_iteration", 6):]) if actions_log else "(none yet)"
    context = proposer_context(world_block=world_block, goals=goals, lessons=lessons, recent=recent,
                               bench=bench, focus=focus, file_content=file_content, editable=editable)
    return f"""{context}

HOW TO ANSWER
Work in steps: each reply is ONE action. When you are ready, put the edits and commit_message
described above into a propose_edit action.

FILES YOU'VE SEEN: {", ".join(sorted(seen_files))}{tools_block}{skills_block}

ACTION LOG THIS ITERATION:
{actions_log_str}

PENDING PACKAGE REQUESTS:
{pending_packages or "(none)"}

Return ONE action as JSON ("thought" is one short sentence, at most 30 words):
{{"thought": "...", "action": "read_file|list_files|grep|try_reduce|run_tool|write_tool|delete_tool|write_skill|delete_skill|request_package|propose_edit|give_up", "args": {{...}}}}

CRITICAL: You have at most {max_actions} actions total. Use at most 2 for investigation (read_file, grep, etc.), then you MUST call propose_edit or give_up.
Do NOT call the same action twice with the same args — it wastes turns.
If you already understand the problem, propose an edit immediately.

Actions:
- read_file {{path, start_line?, end_line?}} — read up to 200 lines, adds to seen files
- list_files {{glob}} — list files matching glob
- grep {{pattern, glob?}} — search for regex pattern
- try_reduce {{text}} — run reduce_natural_language and minimal compile on text
- run_tool {{name, args}} — run an agent tool
- write_tool {{name, code}} — create/update a tool
- delete_tool {{name}} — delete a tool
- write_skill {{name, when, body}} — create/update a skill
- delete_skill {{name}} — delete a skill
- request_package {{name, version?, why}} — request a pip package
- propose_edit {{edits, commit_message}} — end loop and propose edits. edits is a list of {{file, replace, search?, op?}}. op is one of "replace" (default), "append", "create", "insert_after", "json_append". replace is file text (a string), except for json_append, which only works on .json array files like default-rules.json: there replace is the new rule object, e.g. {{"file": "python/src/baresexp/grammar/default-rules.json", "op": "json_append", "replace": {{"id": "fil-010", "priority": 50, "pattern": "\\\\bbasically\\\\b", "category": "filler", "action": "remove"}}}}. To change a .py file use "replace" or "insert_after".
- give_up {{reason}} — end iteration without proposing edits
"""


def execute_action(action: str, args: dict, target: Path, seen_files: set) -> str:
    """B: Execute an action and return the observation."""
    if action == "read_file":
        return action_read_file(target, args, seen_files)
    elif action == "list_files":
        return action_list_files(target, args)
    elif action == "grep":
        return action_grep(target, args)
    elif action == "try_reduce":
        return action_try_reduce(target, args)
    elif action == "run_tool":
        return action_run_tool(SELF_DIR, target, args)
    elif action == "write_tool":
        return action_write_tool(args, target)
    elif action == "delete_tool":
        return action_delete_tool(args)
    elif action == "write_skill":
        return action_write_skill(args)
    elif action == "delete_skill":
        return action_delete_skill(args)
    elif action == "request_package":
        return action_request_package(args)
    elif action in ("propose_edit", "give_up"):
        return "TERMINAL"  # Signal to break the action loop
    else:
        return f"Error: unknown action '{action}'"


# ----------------------------------------------------------------------------- prompts

def fill(template: str, **kw) -> str:
    for k, v in kw.items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


def pick_focus(strategy: dict, target: Path) -> str:
    weights = {f: w for f, w in strategy.get("focus_weights", {}).items() if (target / f).exists() and w > 0}
    if not weights:
        return "python/src/baresexp/grammar/default-rules.json"
    # avoid hammering a file that keeps failing: decay by recent failures
    recent = journal_entries(30)
    for f in weights:
        fails = sum(1 for e in recent if e.get("focus") == f and not e.get("accepted"))
        weights[f] = weights[f] / (1 + 0.5 * fails)
    files, ws = zip(*weights.items())
    return random.choices(files, weights=ws, k=1)[0]


def file_view(path: Path, limit: int, keywords: list[str] | None = None, window_lines: int = 40) -> str:
    """View a file, using outline + window for large files (A7)."""
    text = read_keep_eol(path)
    if len(text) <= limit:
        return text

    lines = text.split("\n")
    # Build an outline: line numbers of def/class/top-level keys
    outline = []
    for i, line in enumerate(lines, 1):
        stripped = line.lstrip()
        if stripped.startswith(("def ", "class ", "async def ")) or re.match(r'^\s*"[^"]+"\s*:', stripped):
            outline.append(f"  L{i}: {stripped[:80]}")

    # Find relevant lines matching keywords
    keywords = keywords or []
    relevant = set()
    for i, line in enumerate(lines):
        if any(kw.lower() in line.lower() for kw in keywords):
            relevant.add(i)

    # Build windows around relevant lines
    if relevant:
        windows = []
        for line_idx in sorted(relevant):
            start = max(0, line_idx - window_lines // 2)
            end = min(len(lines), line_idx + window_lines // 2)
            windows.append((start, end))
        # Merge overlapping windows
        merged = [windows[0]]
        for s, e in windows[1:]:
            if s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        result = [f"--- outline ({len(outline)} entries) ---"]
        result.extend(outline[:30])
        for start, end in merged:
            result.append(f"\n--- lines {start + 1}-{end} ---")
            for i in range(start, end):
                result.append(f"{i + 1:5d} | {lines[i]}")
        return "\n".join(result)

    # Fallback: show outline + first/last portion
    result = [f"--- outline ({len(outline)} entries) ---"]
    result.extend(outline[:50])
    result.append(f"\n... file too large ({len(text)} chars > {limit}), showing first/last ...")
    half = limit // 4
    result.append(text[:half])
    result.append("...")
    result.append(text[-half:])
    return "\n".join(result)


# Focus files that apply default-rules.json, so the rules are shown next to them.
RULES_USERS = ("reducer.py",)

# Where each benchmark stage loses words, so the model edits the stage that lost them.
BENCH_STAGES = {
    "reduce": "reduce_natural_language: grammar rules in default-rules.json, applied by grammar/reducer.py",
    "compile": "minimal-mode compile: minimize_description in minimizer.py (mirror src/core/minimizer.ts); "
               "grammar rules are NOT used here",
}


def bench_summary(b: dict) -> str:
    lines = [f"score={b.get('score')} meaning_losses={b.get('meaning_losses')} crashes={b.get('crashes')}",
             "Stages: " + "; ".join(f"{k} = {v}" for k, v in BENCH_STAGES.items())]
    for w in b.get("worst", [])[:3]:
        lines.append(f"- input: {w['text']}")
        for k in ("reduce", "compile"):
            r = w.get(k, {})
            lines.append(f"  {k}: {r.get('out', r.get('error'))!r} missing={r.get('missing', [])}")
    return "\n".join(lines)


def recent_summary(n: int = 6) -> str:
    out = []
    for e in journal_entries(50):
        if e.get("kind") == "target":
            out.append(f"- [{'OK' if e.get('accepted') else 'FAIL'}] {e.get('focus')}: "
                       f"{e.get('commit_message', '')[:80]} -> {e.get('reason', '')[:REASON_CHARS]}")
    text = "\n".join(out[-n:]) or "(none yet)"
    warning = repeat_warning()
    return f"{text}\n{warning}" if warning else text


def rejection_signature(reason: str) -> str:
    """Group rejections that are the same mistake with different details: quoted values
    (an invented action vs an invented category of the same rule) are blanked, and only the
    start is kept, which names the rule or the kind of error."""
    return re.sub(r'"[^"]*"', '""', reason)[:30]


def repeat_warning(window: int = 8, threshold: int = 3) -> str:
    """A loud line when the model keeps getting rejected the same way (it proposed the same
    invalid rule 25+ times in a row once). Empty when there is no streak."""
    es = [e for e in journal_entries(80) if e.get("kind") == "target" and e.get("failure_class") != "infra"]
    rejected = [e for e in es[-window:] if not e.get("accepted") and e.get("reason")]
    if not rejected:
        return ""
    # the most common mistake in the window, not just the latest: one odd failure in between
    # (a cut-off reply) must not hide a streak
    groups: dict[str, list[dict]] = {}
    for e in rejected:
        groups.setdefault(rejection_signature(e["reason"]), []).append(e)
    same = max(groups.values(), key=len)
    if len(same) < threshold:
        return ""
    return (f"WARNING: {len(same)} of your last {min(window, len(es))} attempts were rejected the same way "
            f"(latest: {same[-1]['reason'][:REASON_CHARS]}). Do NOT propose that again. "
            f"Choose a different change, preferably in a different file.")


# ----------------------------------------------------------------------------- iteration

def iterate(target: Path, dry: bool = False, repair_turn: bool = False,
            repair_output: str = "") -> dict:
    """B: Action loop iteration. Each turn the model returns one action."""
    strategy = load_json(AGENT_DIR / "strategy.json", {})
    world = discover_world()
    focus = pick_focus(strategy, target)
    base = bench(target)

    # A5: track seen files for this iteration
    seen_files = {focus}
    for a, b in CFG.get("mirror_files", []):
        if a == focus:
            seen_files.add(b)
        elif b == focus:
            seen_files.add(a)

    # Include grammar rules only when the focus file actually applies them. minimizer.py,
    # builder.py and compiler.py never read the rules; showing the rules there steered the
    # model into editing default-rules.json for losses that happen in minimal-mode compile.
    focus_base = Path(focus).name
    grammar_files = [
        "python/src/baresexp/grammar/default-rules.json",
        "src/core/grammar/default-rules.json",
    ]
    if focus_base in RULES_USERS:
        for gf in grammar_files:
            if (target / gf).exists():
                seen_files.add(gf)

    # A7: file view with keywords
    focus_keywords = focus.replace("/", " ").replace("_", " ").replace("-", " ").split()
    file_content = file_view(target / focus, CFG["max_file_chars"], keywords=focus_keywords)

    if focus_base in RULES_USERS:
        gf = grammar_files[0]
        if (target / gf).exists():
            rules_text = read_keep_eol(target / gf)
            max_rules = CFG["max_file_chars"] // 3
            if len(rules_text) > max_rules:
                rules_text = rules_text[:max_rules] + "\n... [truncated] ..."
            file_content += f"\n\n--- GRAMMAR RULES ({gf}) ---\n{rules_text}"
            if len(file_content) > CFG["max_file_chars"]:
                file_content = file_content[:CFG["max_file_chars"]]

    # D: Get matching skills
    worst_text = " ".join(w.get("text", "") for w in base.get("worst", [])[:3])
    skills_list = get_matching_skills(focus, worst_text)

    # C: List tools
    tools = list_tools()

    # E: Pending package requests
    pkg_file = MEM_DIR / "package_requests.md"
    pending_packages = pkg_file.read_text(encoding="utf-8") if pkg_file.exists() else ""

    max_tokens = CFG.get("max_output_tokens", 1500)
    max_actions = CFG.get("max_actions_per_iteration", 6)

    # Build action prompt
    action_prompt = build_action_prompt(
        world_block=world_block(world),
        goals="\n".join(f"- {g}" for g in strategy.get("goals", [])),
        lessons=(AGENT_DIR / "lessons.md").read_text(encoding="utf-8"),
        recent=recent_summary(),
        bench=bench_summary(base),
        focus=focus,
        file_content=file_content,
        editable=", ".join(CFG["editable_globs"]),
        actions_log=[],
        seen_files=seen_files,
        tools=tools,
        skills_list=skills_list,
        pending_packages=pending_packages,
        max_actions=max_actions,
    )

    # B: Add repair context if this is a repair turn
    if repair_turn and repair_output:
        action_prompt += f"\n\nPREVIOUS EDIT WAS REJECTED. Fix this error and propose a new edit:\n{repair_output[:1500]}\n\nReturn a propose_edit action."

    entry = {"kind": "target", "ts": now_iso(), "gen": strategy.get("generation", 0),
             "focus": focus, "score_before": base.get("score"), "accepted": False}
    if dry:
        entry["dry"] = True  # journal_entries() skips these

    actions_log = []
    action_times = []

    # B: Action loop
    prop = None
    give_up_reason = None
    t0 = time.time()

    for action_num in range(max_actions):
        try:
            resp = ollama_chat(CFG["proposer_model"], "You output only JSON.", action_prompt,
                               ACTION_SCHEMA, strategy.get("temperature", 0.4), max_tokens=max_tokens)
        except (ValueError, json.JSONDecodeError) as e:
            entry.update(reason=f"model error: {e}"[:400], failure_class="model_format")
            append_journal(entry)
            return entry
        except Exception as e:
            entry.update(reason=f"model error: {e}"[:400], failure_class=classify_failure(str(e)))
            append_journal(entry)
            return entry

        action = resp.get("action", "")
        args = resp.get("args", {})
        thought = resp.get("thought", "")[:200]
        action_times.append(round(time.time() - t0, 1))

        # Execute action
        observation = execute_action(action, args, target, seen_files)

        if observation == "TERMINAL":
            if action == "propose_edit":
                prop = resp
                break
            elif action == "give_up":
                give_up_reason = args.get("reason", "gave up")
                break

        # Append to action log
        actions_log.append(f"[{action_num + 1}] {action}: {thought[:80]} -> {observation[:120]}")

        # Rebuild prompt with latest observation
        action_prompt = build_action_prompt(
            world_block=world_block(world),
            goals="\n".join(f"- {g}" for g in strategy.get("goals", [])),
            lessons=(AGENT_DIR / "lessons.md").read_text(encoding="utf-8"),
            recent=recent_summary(),
            bench=bench_summary(base),
            focus=focus,
            file_content=file_content,
            editable=", ".join(CFG["editable_globs"]),
            actions_log=actions_log,
            seen_files=seen_files,
            tools=tools,
            skills_list=skills_list,
            pending_packages=pending_packages,
            max_actions=max_actions,
        )
        action_prompt += f"\n\nLAST OBSERVATION:\n{observation[:CFG.get('max_observation_chars', 3000)]}"

    # Record action log
    entry["actions"] = actions_log
    entry["model_s"] = round(time.time() - t0, 1)

    if give_up_reason:
        entry.update(reason=f"gave up: {give_up_reason}"[:400], failure_class="model_format")
        append_journal(entry)
        return entry

    if not prop:
        entry.update(reason="no propose_edit received", failure_class="model_format")
        append_journal(entry)
        return entry

    # Extract edits from propose_edit action
    edits = prop.get("args", {}).get("edits", [])
    commit_message = prop.get("args", {}).get("commit_message", "")
    entry.update(commit_message=commit_message[:200], thought=prop.get("thought", "")[:400])

    if isinstance(edits, dict):
        edits = [edits]
    if not edits:
        entry.update(reason="no edits proposed", failure_class="model_format")
        append_journal(entry)
        return entry

    # Apply edits
    created = [e["file"] for e in edits if isinstance(e, dict) and isinstance(e.get("file"), str)
               and e["file"].strip() and not (target / e["file"]).exists()]
    try:
        if not isinstance(edits, list):
            raise ValueError("edits must be a list of {file, replace, search?, op?} objects")
        touched = apply_edits(target, edits, CFG["editable_globs"], CFG["new_file_globs"],
                              seen_files=seen_files)
    except (ValueError, OSError, UnicodeDecodeError) as e:
        rollback(target, created)
        reason = f"edit rejected: {e}"
        # keep what the model sent, so a rejection can be diagnosed from the journal
        entry.update(reason=reason, failure_class=classify_failure(reason),
                     rejected_edits=json.dumps(edits, ensure_ascii=False)[:2000])
        append_journal(entry)
        return entry

    entry["files"] = touched
    diff = git(target, "diff") + "".join(f"\n+++ new file {c}" for c in created)

    if dry:
        print(diff or "(no diff)")
        rollback(target, created)
        entry.update(reason="dry run")
        return entry

    ok, gate_msg = run_gates(target)
    after = bench(target) if ok else {"score": None}
    entry["score_after"] = after.get("score")
    if not ok:
        ok, reason = False, gate_msg
        entry["failure_class"] = classify_failure(reason)
        if entry["failure_class"] == "infra":
            log(f"INFRA FAILURE — stopping: {reason[:200]}")
    else:
        delta = (after["score"] or 0) - (base.get("score") or 0)
        scored = any(match_any(f, CFG["scored_globs"]) for f in touched)
        if delta < -CFG["score_tolerance"]:
            ok, reason = False, f"benchmark dropped by {delta:.4f}"
        elif scored and delta < CFG["min_score_gain"]:
            ok, reason = False, f"scored file changed but gain {delta:.4f} < {CFG['min_score_gain']}"
        elif not scored and CFG.get("use_reviewer_for_unscored"):
            ok, reason = review(diff, prop)
        else:
            reason = f"tests pass, score {delta:+.4f}"
        if not ok:
            entry["failure_class"] = classify_failure(reason)

    if ok:
        git(target, "add", "-A")
        git(target, "commit", "-q", "-m",
            f"rsi(gen{entry['gen']}): {entry['commit_message'] or 'improvement'}\n\n{entry['thought']}")
        entry.update(accepted=True, commit=git(target, "rev-parse", "--short", "HEAD"))
    else:
        rollback(target, created)
    entry["reason"] = reason[:800]
    append_journal(entry)
    return entry


REVIEW_SCHEMA = {"type": "object", "properties": {"approve": {"type": "boolean"}, "why": {"type": "string"}},
                 "required": ["approve", "why"]}


def review(diff: str, prop: dict) -> tuple[bool, str]:
    """Second model judges changes the benchmark can't measure (docs, examples, new tests)."""
    prompt = textwrap.dedent(f"""\
        You review a small code change to BareSexp, a minimal-token S-expression prompt language.
        All tests already pass. Approve only if the change is correct, useful, and not cosmetic noise.
        Intent: {prop.get('thought', '')}
        Diff:
        {diff[:6000]}
        Answer JSON {{"approve": bool, "why": short reason}}.""")
    try:
        r = ollama_chat(CFG["reviewer_model"], "You output only JSON.", prompt, REVIEW_SCHEMA, 0.1)
        return bool(r.get("approve")), f"reviewer: {r.get('why', '')}"
    except Exception as e:
        return False, f"reviewer error: {e}"


# ----------------------------------------------------------------------------- self-improvement

REFLECT_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "lessons": {"type": "array", "items": {"type": "string"}},
        "focus_weights": {"type": "object", "additionalProperties": {"type": "number"}},
        "temperature": {"type": "number"},
        "goals": {"type": "array", "items": {"type": "string"}},
        "prompt_edit": {"type": "object", "properties": {"search": {"type": "string"}, "replace": {"type": "string"}}},
        "self_code_idea": {"type": "string"},
        # B/C/D/E: new outputs
        "tools": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "code": {"type": "string"}}}},
        "delete_tools": {"type": "array", "items": {"type": "string"}},
        "skills": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "when": {"type": "array", "items": {"type": "string"}},
            "body": {"type": "string"}}}},
        "delete_skills": {"type": "array", "items": {"type": "string"}},
        "package_requests": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "version": {"type": "string"}, "why": {"type": "string"}}}},
    },
    "required": ["analysis", "lessons"],
}


def gen_stats(gen: int) -> dict:
    """Stats for a generation, excluding infra failures (A2)."""
    es = [e for e in journal_entries() if e.get("kind") == "target" and e.get("gen") == gen
          and e.get("reason") != "dry run" and e.get("failure_class") != "infra"]
    acc = [e for e in es if e.get("accepted")]
    gain = sum((e.get("score_after") or 0) - (e.get("score_before") or 0) for e in acc)
    return {"gen": gen, "n": len(es), "accepted": len(acc),
            "rate": round(len(acc) / len(es), 3) if es else 0.0, "score_gain": round(gain, 5)}


def collect_self_files() -> list[str]:
    """Collect all editable self files matching SELF_EDITABLE_GLOBs that actually exist."""
    result = set()
    for g in SELF_EDITABLE_GLOBS:
        # Convert agent/... glob to relative to SELF_DIR
        if g.startswith("agent/"):
            pattern = g[len("agent/"):]
            base = AGENT_DIR
        else:
            pattern = g
            base = SELF_DIR
        for p in base.glob(pattern):
            if p.is_file():
                result.add(str(p.relative_to(SELF_DIR)).replace("\\", "/"))
    # Also add any from SELF_EDITABLE that exist
    for f in SELF_EDITABLE:
        if (SELF_DIR / f).exists():
            result.add(f.replace("\\", "/"))
    return sorted(result)


def snapshot_self(msg: str) -> str:
    files = collect_self_files()
    git(SELF_DIR, "add", *files, "memory/generations.json")
    if git(SELF_DIR, "diff", "--cached", "--name-only"):
        git(SELF_DIR, "commit", "-q", "-m", msg)
    return git(SELF_DIR, "rev-parse", "--short", "HEAD")


def record_generation(gens: list[dict], entry: dict, msg: str) -> None:
    """Append a generation entry and snapshot it, so every saved entry carries a commit.

    The entry must be on disk before the snapshot (generations.json is part of the commit).
    If the snapshot fails, the entry is removed again so no generation is left without a
    commit, which would break a later rollback to it.
    """
    gens.append(entry)
    GENS.write_text(json.dumps(gens, indent=2), encoding="utf-8")
    try:
        entry["commit"] = snapshot_self(msg)
    except BaseException:
        gens.pop()
        GENS.write_text(json.dumps(gens, indent=2), encoding="utf-8")
        raise
    GENS.write_text(json.dumps(gens, indent=2), encoding="utf-8")


def maybe_rollback_generation() -> bool:
    """If the current generation did worse than the one before it, restore the previous agent/ files."""
    gens = load_json(GENS, [])
    if len(gens) < 2:
        return False
    cur, prev = gens[-1], gens[-2]
    s_cur, s_prev = gen_stats(cur["gen"]), gen_stats(prev["gen"])
    if s_cur["n"] < CFG["reflect_every"]:
        return False
    worse = (s_cur["rate"] + CFG["rollback_margin"] < s_prev["rate"]) and s_cur["score_gain"] <= s_prev["score_gain"]
    if not worse:
        return False
    if not prev.get("commit"):
        # An earlier reflect crashed mid-snapshot, so prev's exact state was never committed.
        # Restoring a different generation instead would silently pick the wrong state.
        log(f"generation {cur['gen']} underperformed gen {prev['gen']}, but gen {prev['gen']} has no "
            f"snapshot commit in generations.json (an earlier reflect crashed mid-snapshot); "
            f"cannot roll back, continuing with a normal reflect")
        return False
    log(f"generation {cur['gen']} underperformed gen {prev['gen']} ({s_cur} vs {s_prev}); rolling back self")
    files = collect_self_files()
    git(SELF_DIR, "checkout", prev["commit"], "--", *files)
    strategy = load_json(AGENT_DIR / "strategy.json", {})
    new_gen = max(g["gen"] for g in gens) + 1
    strategy["generation"] = new_gen
    (AGENT_DIR / "strategy.json").write_text(json.dumps(strategy, indent=2), encoding="utf-8")
    record_generation(gens, {"gen": new_gen, "parent": prev["gen"], "ts": now_iso(),
                             "note": f"rollback of gen {cur['gen']}"},
                      f"self: gen {new_gen} = rollback to gen {prev['gen']}")
    return True


def reflect() -> None:
    if maybe_rollback_generation():
        return
    strategy = load_json(AGENT_DIR / "strategy.json", {})
    gen = strategy.get("generation", 0)
    gens = load_json(GENS, [])
    history = [gen_stats(g["gen"]) for g in gens[-4:]] or [gen_stats(gen)]
    recent = journal_entries(40)

    # A2: failure counts by class (excluding infra)
    fail_counts: dict[str, int] = {}
    fail_reasons: list[str] = []
    infra_count = 0
    for e in recent:
        if e.get("kind") == "target" and not e.get("accepted"):
            fc = e.get("failure_class", "gate")
            if fc == "infra":
                infra_count += 1
                continue
            fail_counts[fc] = fail_counts.get(fc, 0) + 1
            fail_reasons.append(f"[{fc}] {e.get('focus')}: {e.get('reason', '')[:REASON_CHARS]}")
    fail_reasons = fail_reasons[-12:]

    wins = [f"{e.get('focus')}: {e.get('commit_message', '')}" for e in recent if e.get("accepted")][-8:]
    prompt_now = (AGENT_DIR / "prompts" / "propose.md").read_text(encoding="utf-8")

    # Build failure class summary
    class_lines = []
    for cls in FAILURE_CLASSES:
        if cls == "infra":
            if infra_count:
                class_lines.append(f"  infra: {infra_count} (environment failures, ignored for scoring)")
        else:
            c = fail_counts.get(cls, 0)
            if c:
                class_lines.append(f"  {cls}: {c}")
    class_summary = "\n".join(class_lines) or "  (no failures)"

    # C: Tool stats
    tool_stats = load_json(MEM_DIR / "tool_stats.json", {})
    tool_stats_str = ""
    if tool_stats:
        tool_lines = []
        for name, stats in sorted(tool_stats.items()):
            tool_lines.append(f"  {name}: calls={stats.get('calls', 0)} errors={stats.get('errors', 0)} "
                              f"accepted={stats.get('accepted_iters', 0)}")
        tool_stats_str = "\nTOOL STATS:\n" + "\n".join(tool_lines)

    # D: Current skills
    skills_dir = AGENT_DIR / "skills"
    skills_info = ""
    if skills_dir.exists():
        skill_names = [p.stem for p in skills_dir.glob("*.md")]
        if skill_names:
            skills_info = f"\nSKILLS: {', '.join(skill_names)}"

    # E: Pending package requests
    pkg_file = MEM_DIR / "package_requests.md"
    pending_pkgs = ""
    if pkg_file.exists():
        pending_pkgs = f"\nPACKAGE REQUESTS:\n{pkg_file.read_text(encoding='utf-8')}"

    # Get last accepted diffs for the reflector
    accepted_diffs = []
    for e in recent:
        if e.get("kind") == "target" and e.get("accepted") and e.get("files"):
            accepted_diffs.append(f"- {e.get('focus')}: {e.get('commit_message', '')[:100]}")
    accepted_diffs_str = "\n".join(accepted_diffs[-3:]) or "(none)"

    prompt = textwrap.dedent(f"""\
        You are the self-improvement step of an RSI coding agent (you are improving YOURSELF).
        The agent proposes small edits to the sibling repo {CFG['target_repo']}; a harness tests and scores them.
        You may change only your own lessons, focus weights, temperature, goals, and make ONE small
        search/replace edit to your own proposer prompt (shown below). Your change is a new generation;
        if it performs worse than the last generation it will be rolled back automatically.

        Performance by generation (rate = accepted/attempted, infra excluded):
        {json.dumps(history)}

        Failures by class:
        {class_summary}

        Recent failures:
        {chr(10).join(fail_reasons) or '(none)'}

        Recent successes:
        {chr(10).join(wins) or '(none)'}

        Last accepted edits:
        {accepted_diffs_str}{tool_stats_str}{skills_info}{pending_pkgs}

        Current lessons:
        {(AGENT_DIR / 'lessons.md').read_text(encoding='utf-8')}

        Current strategy:
        {json.dumps(strategy, indent=1)}

        Current proposer prompt:
        <<<
        {prompt_now}
        >>>

        Return JSON: analysis (what is going wrong and why), lessons (<= {CFG['max_lessons']} short,
        concrete rules — keep the useful old ones), optionally focus_weights (file -> 0..10),
        temperature (0.1..1.0), goals, prompt_edit {{search, replace}} copied exactly from the prompt,
        self_code_idea (an idea for improving rsi.py itself, for the human to review),
        tools (write_tool payloads to create/update tools), delete_tools (names),
        skills (write_skill payloads), delete_skills (names),
        package_requests (request_package payloads).""")
    try:
        r = ollama_chat(CFG["reflector_model"], "You output only JSON.", prompt, REFLECT_SCHEMA, 0.3)
    except Exception as e:
        log(f"reflection failed: {e}")
        return

    lessons = [l.strip().lstrip("-• ").strip() for l in r.get("lessons", []) if l.strip()][: CFG["max_lessons"]]
    if lessons:
        (AGENT_DIR / "lessons.md").write_text("".join(f"- {l}\n" for l in lessons), encoding="utf-8")
    if isinstance(r.get("focus_weights"), dict):
        fw = {k: max(0.0, min(10.0, float(v))) for k, v in r["focus_weights"].items()
              if isinstance(v, (int, float)) and match_any(k, CFG["editable_globs"])}
        if fw:
            strategy["focus_weights"] = {**strategy.get("focus_weights", {}), **fw}
    if isinstance(r.get("temperature"), (int, float)):
        strategy["temperature"] = max(0.1, min(1.0, float(r["temperature"])))
    if isinstance(r.get("goals"), list) and r["goals"]:
        strategy["goals"] = [str(g)[:200] for g in r["goals"][:6]]
    pe = r.get("prompt_edit") or {}
    if pe.get("search") and pe["search"] in prompt_now and pe.get("replace") is not None:
        new_prompt = prompt_now.replace(pe["search"], pe["replace"], 1)
        # the prompt must keep every placeholder or the agent breaks itself
        if all("{{" + k + "}}" in new_prompt for k in PROMPT_PLACEHOLDERS):
            (AGENT_DIR / "prompts" / "propose.md").write_text(new_prompt, encoding="utf-8")
        else:
            log("prompt edit rejected: it removed a required placeholder")
    if r.get("self_code_idea"):
        MEM_DIR.mkdir(exist_ok=True)
        with (MEM_DIR / "self_code_ideas.md").open("a", encoding="utf-8") as f:
            f.write(f"\n## gen {gen} — {now_iso()}\n{r['self_code_idea']}\n")

    # C: Process tools
    for tool in r.get("tools", []) or []:
        if isinstance(tool, dict) and tool.get("name") and tool.get("code"):
            result = action_write_tool(tool, target)
            log(f"Tool: {result[:120]}")
    for name in r.get("delete_tools", []) or []:
        result = action_delete_tool({"name": name})
        log(f"Tool deleted: {result}")

    # D: Process skills
    for skill in r.get("skills", []) or []:
        if isinstance(skill, dict) and skill.get("name"):
            result = action_write_skill(skill)
            log(f"Skill: {result[:120]}")
    for name in r.get("delete_skills", []) or []:
        result = action_delete_skill({"name": name})
        log(f"Skill deleted: {result}")

    # E: Process package requests
    for pkg in r.get("package_requests", []) or []:
        if isinstance(pkg, dict) and pkg.get("name"):
            result = action_request_package(pkg)
            log(f"Package: {result[:120]}")

    new_gen = (max([g["gen"] for g in gens], default=gen)) + 1
    strategy["generation"] = new_gen
    (AGENT_DIR / "strategy.json").write_text(json.dumps(strategy, indent=2), encoding="utf-8")
    record_generation(gens, {"gen": new_gen, "parent": gen, "ts": now_iso(), "note": r.get("analysis", "")[:300]},
                      f"self: generation {new_gen}\n\n{r.get('analysis', '')[:500]}")
    append_journal({"kind": "reflect", "ts": now_iso(), "gen": new_gen, "analysis": r.get("analysis", "")[:600]})
    log(f"self-improved -> generation {new_gen}")


def reset_self(to_gen: int = 0) -> None:
    """A9: Reset poisoned self-state. Restore agent/ from the gen-N commit."""
    gens = load_json(GENS, [])
    target_gen = None
    for g in gens:
        if g["gen"] == to_gen:
            target_gen = g
            break
    if not target_gen or not target_gen.get("commit"):
        sys.exit(f"Generation {to_gen} not found in generations.json. Available: {[g['gen'] for g in gens]}")

    # Archive current journal
    MEM_DIR.mkdir(exist_ok=True)
    if JOURNAL.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archived = MEM_DIR / f"journal.{ts}.jsonl"
        shutil.copyfile(JOURNAL, archived)
        JOURNAL.unlink()
        log(f"Archived journal -> {archived.name}")

    # Restore agent/ files from the target generation commit
    commit = target_gen["commit"]
    # Collect all editable self files for checkout
    checkout_files = []
    for g in SELF_EDITABLE_GLOBS:
        for p in AGENT_DIR.glob(g.replace("agent/", "*").replace("**/", "")):
            if p.is_file():
                checkout_files.append(str(p.relative_to(SELF_DIR)))
    # Fallback: use the static list
    if not checkout_files:
        checkout_files = list(SELF_EDITABLE)

    git(SELF_DIR, "checkout", commit, "--", *checkout_files, check=False)
    log(f"Restored agent/ files from gen {to_gen} (commit {commit})")

    # Reset strategy generation
    strategy = load_json(AGENT_DIR / "strategy.json", {})
    strategy["generation"] = to_gen
    (AGENT_DIR / "strategy.json").write_text(json.dumps(strategy, indent=2), encoding="utf-8")

    # Create a new generation entry
    gens = [g for g in gens if g["gen"] <= to_gen]
    new_gen = to_gen + 1
    record_generation(gens, {"gen": new_gen, "parent": to_gen, "ts": now_iso(),
                             "note": f"reset-self from gen {to_gen}"},
                      f"self: gen {new_gen} = reset from gen {to_gen}")
    log(f"New generation {new_gen} ready. Run the agent again.")


# ----------------------------------------------------------------------------- setup + main

def prepare_target() -> Path:
    target = ROOT / CFG["target_repo"]
    if not (target / ".git").exists():
        sys.exit(f"target repo not found at {target}. Clone it next to {SELF_DIR.name}/")
    if git(target, "status", "--porcelain"):
        sys.exit(f"{target} has uncommitted changes. Commit or stash them first.")
    branch = CFG["work_branch"]
    if git(target, "rev-parse", "--abbrev-ref", "HEAD") != branch:
        exists = git(target, "branch", "--list", branch)
        git(target, "checkout", "-q", branch) if exists else git(target, "checkout", "-q", "-b", branch)
    return target


def prepare_self() -> None:
    MEM_DIR.mkdir(exist_ok=True)
    if not (SELF_DIR / ".git").exists():
        git(SELF_DIR, "init", "-q")
    if not git(SELF_DIR, "config", "user.email", check=False):
        git(SELF_DIR, "config", "user.email", "rsi-agent@localhost")
        git(SELF_DIR, "config", "user.name", "rsi-agent")
    if not GENS.exists():
        GENS.write_text("[]", encoding="utf-8")
        git(SELF_DIR, "add", "-A")
        git(SELF_DIR, "commit", "-q", "-m", "self: generation 0", check=False)
        gens = [{"gen": 0, "parent": None, "ts": now_iso(), "note": "initial",
                 "commit": git(SELF_DIR, "rev-parse", "--short", "HEAD")}]
        GENS.write_text(json.dumps(gens, indent=2), encoding="utf-8")


def check_ollama() -> list[str]:
    try:
        with urllib.request.urlopen(CFG["ollama_url"].rstrip("/") + "/api/tags", timeout=5) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception as e:
        sys.exit(f"cannot reach Ollama at {CFG['ollama_url']}: {e}\nStart it with: ollama serve")


def main() -> None:
    global CFG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--iterations", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true", help="propose and print the diff, change nothing")
    ap.add_argument("--check", action="store_true", help="show world map, models and baseline score")
    ap.add_argument("--reflect", action="store_true", help="run one self-improvement step now")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--model", help="override proposer model")
    ap.add_argument("--config", default=str(SELF_DIR / "config.json"))
    ap.add_argument("--fix-env", action="store_true", help="auto-install missing harness_packages (e.g. pytest)")
    ap.add_argument("--reset-self", action="store_true", help="restore agent/ from a generation commit")
    ap.add_argument("--to-gen", type=int, default=0, help="generation to reset to (with --reset-self)")
    args = ap.parse_args()

    CFG = load_json(Path(args.config), None) or sys.exit("config.json missing")
    if args.model:
        CFG["proposer_model"] = args.model
    os.environ.setdefault("GIT_AUTHOR_NAME", "rsi-agent")
    os.environ.setdefault("GIT_AUTHOR_EMAIL", "rsi-agent@localhost")
    os.environ.setdefault("GIT_COMMITTER_NAME", "rsi-agent")
    os.environ.setdefault("GIT_COMMITTER_EMAIL", "rsi-agent@localhost")

    print(f"Python: {sys.executable}", flush=True)

    # Reconfigure stdout/stderr to UTF-8 (Windows console defaults to cp1252)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    # A9: reset-self before anything else
    if args.reset_self:
        reset_self(args.to_gen)
        return

    prepare_self()
    if args.status:
        gens = load_json(GENS, [])
        for g in gens:
            print({**gen_stats(g["gen"]), "note": g.get("note", "")[:80]})
        return

    models = check_ollama()
    for k in ("proposer_model", "reviewer_model", "reflector_model"):
        if CFG[k] not in models and f"{CFG[k]}:latest" not in models:
            sys.exit(f"{k} '{CFG[k]}' not pulled. Run: ollama pull {CFG[k]}   (have: {models})")
    target = prepare_target()

    if args.check:
        world = discover_world()
        print(json.dumps(world, indent=2))
        print("\nworld block the model sees:\n" + world_block(world))
        ok, msg = run_gates(target)
        print(f"\ngates: {msg}")
        print("\nbenchmark:\n" + bench_summary(bench(target)))
        return
    if args.reflect:
        reflect()
        return

    # A1: Preflight — run all gates on clean repo before starting the loop
    log("Running preflight gates on clean repo...")
    ok, msg = run_gates(target)
    if not ok:
        # Check if it's a missing module that's in harness_packages
        harness_packages = CFG.get("harness_packages", ["pytest"])
        pkg_match = re.search(r"No module named '(\w+)'", msg)
        if pkg_match:
            pkg = pkg_match.group(1)
            if pkg in harness_packages:
                if args.fix_env:
                    log(f"Installing missing harness package: {pkg}")
                    run([sys.executable, "-m", "pip", "install", pkg], cwd=SELF_DIR, timeout=300)
                    # Retry gates after install
                    ok, msg = run_gates(target)
                else:
                    sys.exit(f"Baseline gates fail: {msg}\n"
                             f"Missing package '{pkg}' is in harness_packages. "
                             f"Run with --fix-env to auto-install, or install it manually.")
            else:
                sys.exit(f"Baseline gates fail — fix your environment before running the agent:\n{msg}")
        else:
            sys.exit(f"Baseline gates fail — fix your environment before running the agent:\n{msg}")

    if not ok:
        sys.exit(f"Baseline gates fail — fix your environment before running the agent:\n{msg}")
    log("Preflight passed. Starting loop.")

    for i in range(1, args.iterations + 1):
        log(f"iteration {i}/{args.iterations}")
        e = iterate(target, dry=args.dry_run)
        mark = "ACCEPTED" if e.get("accepted") else "rejected"
        log(f"{mark} [{e.get('focus')}] {e.get('commit_message', '')[:70]} | {e.get('reason', '')[:REASON_CHARS]}")

        # A2: stop on infra failure
        if e.get("failure_class") == "infra":
            log("Stopping due to infrastructure failure.")
            break

        # B: After gate failure, allow ONE repair turn
        if not e.get("accepted") and not e.get("reason", "").startswith("no "):
            gate_output = e.get("reason", "")
            if "pytest" in gate_output or "gate" in gate_output.lower() or "benchmark dropped" in gate_output:
                log(f"Gate failure — allowing one repair turn...")
                e2 = iterate(target, dry=args.dry_run, repair_turn=True, repair_output=gate_output)
                mark2 = "ACCEPTED" if e2.get("accepted") else "rejected"
                log(f"Repair {mark2} [{e2.get('focus')}] {e2.get('commit_message', '')[:70]} | {e2.get('reason', '')[:REASON_CHARS]}")

        if not args.dry_run:
            n_done = sum(1 for x in journal_entries() if x.get("kind") == "target"
                         and x.get("failure_class") != "infra")
            if n_done > 0 and n_done % CFG["reflect_every"] == 0:
                log("reflecting on own performance...")
                reflect()
    log(f"done. Review with: cd {target} && git log --oneline {CFG['work_branch']}")


if __name__ == "__main__":
    main()
