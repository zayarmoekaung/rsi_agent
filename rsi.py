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
import fnmatch
import json
import os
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
from pathlib import Path

SELF_DIR = Path(__file__).resolve().parent
ROOT = SELF_DIR.parent
AGENT_DIR = SELF_DIR / "agent"
MEM_DIR = SELF_DIR / "memory"
JOURNAL = MEM_DIR / "journal.jsonl"
GENS = MEM_DIR / "generations.json"
SELF_EDITABLE = ["agent/lessons.md", "agent/strategy.json", "agent/prompts/propose.md"]

CFG: dict = {}


# ----------------------------------------------------------------------------- utils

def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run(cmd: list[str], cwd: Path, env: dict | None = None, timeout: int = 120, check: bool = False):
    e = os.environ.copy()
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed in {cwd}:\n{p.stdout}\n{p.stderr}")
    return p


def git(repo: Path, *args: str, check: bool = True) -> str:
    return run(["git", *args], cwd=repo, check=check).stdout.strip()


def match_any(path: str, globs: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, g) or fnmatch.fnmatch(path, g.replace("**/", "")) for g in globs)


def load_json(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def journal_entries(last: int | None = None) -> list[dict]:
    if not JOURNAL.exists():
        return []
    lines = [json.loads(l) for l in JOURNAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines[-last:] if last else lines


def append_journal(entry: dict) -> None:
    MEM_DIR.mkdir(exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- ollama

def ollama_chat(model: str, system: str, user: str, schema: dict, temperature: float) -> dict:
    """Call Ollama /api/chat with a JSON schema (structured output). Returns parsed JSON."""
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "format": schema,
        "options": {"temperature": temperature, "num_ctx": CFG["num_ctx"]},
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


def world_block(world: dict) -> str:
    """Render the world map. Dogfoods BareSexp itself if possible (the target's own
    current code builds the agent's context — improvements to it flow back here)."""
    s = world["self"]
    sib = "; ".join(f"{x['name']}({x['role']},{x['branch']})" for x in world["siblings"])
    if CFG.get("dogfood_baresexp"):
        try:
            sys.path.insert(0, str(ROOT / CFG["target_repo"] / "python" / "src"))
            from baresexp import BareSexpDocument  # type: ignore
            doc = (BareSexpDocument()
                   .context(name="self", role=f"RSI agent {s['name']} generation {s['generation']}",
                            domain=f"iterations {s['iterations_so_far']} accepted {s['accepted_so_far']}")
                   .context(name="world", role=f"root {world['root']}", domain=f"siblings {sib}"))
            return doc.compile().baresexp
        except Exception:
            pass
        finally:
            for k in [k for k in sys.modules if k == "baresexp" or k.startswith("baresexp.")]:
                del sys.modules[k]
            if sys.path and sys.path[0].endswith(os.path.join("python", "src")):
                sys.path.pop(0)
    return (f"self: {s['name']} gen={s['generation']} iterations={s['iterations_so_far']} "
            f"accepted={s['accepted_so_far']}\nroot: {world['root']}\nsiblings: {sib}")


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
            "file": {"type": "string"}, "search": {"type": "string"}, "replace": {"type": "string"}},
            "required": ["file", "search", "replace"]}},
        "commit_message": {"type": "string"},
    },
    "required": ["thought", "edits", "commit_message"],
}


def apply_edits(repo: Path, edits: list[dict], editable: list[str], creatable: list[str]) -> list[str]:
    """Apply search/replace edits. Raises ValueError with a clear reason on any problem.
    Returns the list of touched paths."""
    touched = []
    staged: dict[str, str] = {}
    for e in edits:
        rel = e["file"].strip().replace("\\", "/")
        while rel.startswith("./"):
            rel = rel[2:]
        rel = rel.lstrip("/")
        path = (repo / rel).resolve()
        if repo.resolve() not in path.parents:
            raise ValueError(f"path escapes repo: {rel}")
        exists = path.exists() or rel in staged
        if not exists:
            if e["search"].strip():
                raise ValueError(f"{rel} does not exist (to create a file, use empty search)")
            if not match_any(rel, creatable):
                raise ValueError(f"not allowed to create {rel}")
            staged[rel] = e["replace"]
        else:
            if not match_any(rel, editable):
                raise ValueError(f"not allowed to edit {rel}")
            text = staged.get(rel, path.read_text(encoding="utf-8") if path.exists() else "")
            if not e["search"]:
                raise ValueError(f"empty search on existing file {rel}")
            n = text.count(e["search"])
            if n == 0:
                # tolerate trailing-whitespace differences, a common small-model slip
                parts = e["search"].split()
                if not parts:
                    raise ValueError(f"search text not found in {rel}")
                loose = r"\s+".join(re.escape(p) for p in parts)
                ms = list(re.finditer(loose, text))
                if len(ms) != 1:
                    raise ValueError(f"search text not found in {rel}")
                text = text[:ms[0].start()] + e["replace"].strip("\n") + text[ms[0].end():]
            elif n > 1:
                raise ValueError(f"search text matches {n} places in {rel}; include more context")
            else:
                text = text.replace(e["search"], e["replace"], 1)
            staged[rel] = text
        if rel not in touched:
            touched.append(rel)
    for rel, text in staged.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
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


def file_view(path: Path, limit: int) -> str:
    text = path.read_text(encoding="utf-8")
    if len(text) <= limit:
        return text
    return text[: limit // 2] + "\n... [middle truncated] ...\n" + text[-limit // 2:]


def bench_summary(b: dict) -> str:
    lines = [f"score={b.get('score')} meaning_losses={b.get('meaning_losses')} crashes={b.get('crashes')}"]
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
                       f"{e.get('commit_message', '')[:80]} -> {e.get('reason', '')[:120]}")
    return "\n".join(out[-n:]) or "(none yet)"


# ----------------------------------------------------------------------------- iteration

def iterate(target: Path, dry: bool = False) -> dict:
    strategy = load_json(AGENT_DIR / "strategy.json", {})
    world = discover_world()
    focus = pick_focus(strategy, target)
    base = bench(target)
    tmpl = (AGENT_DIR / "prompts" / "propose.md").read_text(encoding="utf-8")
    prompt = fill(
        tmpl,
        WORLD=world_block(world),
        GOALS="\n".join(f"- {g}" for g in strategy.get("goals", [])),
        LESSONS=(AGENT_DIR / "lessons.md").read_text(encoding="utf-8"),
        RECENT=recent_summary(),
        BENCH=bench_summary(base),
        FOCUS=focus,
        FILE=file_view(target / focus, CFG["max_file_chars"]),
        EDITABLE=", ".join(CFG["editable_globs"]),
    )
    entry = {"kind": "target", "ts": now_iso(), "gen": strategy.get("generation", 0),
             "focus": focus, "score_before": base.get("score"), "accepted": False}
    t0 = time.time()
    try:
        prop = ollama_chat(CFG["proposer_model"], "You output only JSON.", prompt, EDIT_SCHEMA,
                           strategy.get("temperature", 0.4))
    except Exception as e:
        entry.update(reason=f"model error: {e}"[:400])
        append_journal(entry)
        return entry
    entry.update(commit_message=prop.get("commit_message", "")[:200], thought=prop.get("thought", "")[:400],
                 model_s=round(time.time() - t0, 1))
    if not prop.get("edits"):
        entry.update(reason="no edits proposed")
        append_journal(entry)
        return entry

    created = [e["file"] for e in prop["edits"] if not (target / e["file"]).exists()]
    try:
        touched = apply_edits(target, prop["edits"], CFG["editable_globs"], CFG["new_file_globs"])
    except (ValueError, OSError, UnicodeDecodeError) as e:
        rollback(target, created)
        entry.update(reason=f"edit rejected: {e}")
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
        reason = gate_msg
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
    },
    "required": ["analysis", "lessons"],
}


def gen_stats(gen: int) -> dict:
    es = [e for e in journal_entries() if e.get("kind") == "target" and e.get("gen") == gen
          and e.get("reason") != "dry run"]
    acc = [e for e in es if e.get("accepted")]
    gain = sum((e.get("score_after") or 0) - (e.get("score_before") or 0) for e in acc)
    return {"gen": gen, "n": len(es), "accepted": len(acc),
            "rate": round(len(acc) / len(es), 3) if es else 0.0, "score_gain": round(gain, 5)}


def snapshot_self(msg: str) -> str:
    git(SELF_DIR, "add", *SELF_EDITABLE, "memory/generations.json")
    if git(SELF_DIR, "diff", "--cached", "--name-only"):
        git(SELF_DIR, "commit", "-q", "-m", msg)
    return git(SELF_DIR, "rev-parse", "--short", "HEAD")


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
    log(f"generation {cur['gen']} underperformed gen {prev['gen']} ({s_cur} vs {s_prev}); rolling back self")
    git(SELF_DIR, "checkout", prev["commit"], "--", *SELF_EDITABLE)
    strategy = load_json(AGENT_DIR / "strategy.json", {})
    new_gen = max(g["gen"] for g in gens) + 1
    strategy["generation"] = new_gen
    (AGENT_DIR / "strategy.json").write_text(json.dumps(strategy, indent=2), encoding="utf-8")
    gens.append({"gen": new_gen, "parent": prev["gen"], "ts": now_iso(), "note": f"rollback of gen {cur['gen']}"})
    GENS.write_text(json.dumps(gens, indent=2), encoding="utf-8")
    gens[-1]["commit"] = snapshot_self(f"self: gen {new_gen} = rollback to gen {prev['gen']}")
    GENS.write_text(json.dumps(gens, indent=2), encoding="utf-8")
    return True


def reflect() -> None:
    if maybe_rollback_generation():
        return
    strategy = load_json(AGENT_DIR / "strategy.json", {})
    gen = strategy.get("generation", 0)
    gens = load_json(GENS, [])
    history = [gen_stats(g["gen"]) for g in gens[-4:]] or [gen_stats(gen)]
    recent = journal_entries(40)
    fail_reasons = [f"{e.get('focus')}: {e.get('reason', '')[:160]}" for e in recent
                    if e.get("kind") == "target" and not e.get("accepted")][-12:]
    wins = [f"{e.get('focus')}: {e.get('commit_message', '')}" for e in recent if e.get("accepted")][-8:]
    prompt_now = (AGENT_DIR / "prompts" / "propose.md").read_text(encoding="utf-8")
    prompt = textwrap.dedent(f"""\
        You are the self-improvement step of an RSI coding agent (you are improving YOURSELF).
        The agent proposes small edits to the sibling repo {CFG['target_repo']}; a harness tests and scores them.
        You may change only your own lessons, focus weights, temperature, goals, and make ONE small
        search/replace edit to your own proposer prompt (shown below). Your change is a new generation;
        if it performs worse than the last generation it will be rolled back automatically.

        Performance by generation (rate = accepted/attempted):
        {json.dumps(history)}

        Recent failures:
        {chr(10).join(fail_reasons) or '(none)'}

        Recent successes:
        {chr(10).join(wins) or '(none)'}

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
        and self_code_idea (an idea for improving rsi.py itself, for the human to review).""")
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
        if all("{{" + k + "}}" in new_prompt for k in ("WORLD", "LESSONS", "BENCH", "FOCUS", "FILE")):
            (AGENT_DIR / "prompts" / "propose.md").write_text(new_prompt, encoding="utf-8")
        else:
            log("prompt edit rejected: it removed a required placeholder")
    if r.get("self_code_idea"):
        MEM_DIR.mkdir(exist_ok=True)
        with (MEM_DIR / "self_code_ideas.md").open("a", encoding="utf-8") as f:
            f.write(f"\n## gen {gen} — {now_iso()}\n{r['self_code_idea']}\n")

    new_gen = (max([g["gen"] for g in gens], default=gen)) + 1
    strategy["generation"] = new_gen
    (AGENT_DIR / "strategy.json").write_text(json.dumps(strategy, indent=2), encoding="utf-8")
    gens.append({"gen": new_gen, "parent": gen, "ts": now_iso(), "note": r.get("analysis", "")[:300]})
    GENS.write_text(json.dumps(gens, indent=2), encoding="utf-8")
    gens[-1]["commit"] = snapshot_self(f"self: generation {new_gen}\n\n{r.get('analysis', '')[:500]}")
    GENS.write_text(json.dumps(gens, indent=2), encoding="utf-8")
    append_journal({"kind": "reflect", "ts": now_iso(), "gen": new_gen, "analysis": r.get("analysis", "")[:600]})
    log(f"self-improved -> generation {new_gen}")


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
    args = ap.parse_args()

    CFG = load_json(Path(args.config), None) or sys.exit("config.json missing")
    if args.model:
        CFG["proposer_model"] = args.model
    os.environ.setdefault("GIT_AUTHOR_NAME", "rsi-agent")
    os.environ.setdefault("GIT_AUTHOR_EMAIL", "rsi-agent@localhost")
    os.environ.setdefault("GIT_COMMITTER_NAME", "rsi-agent")
    os.environ.setdefault("GIT_COMMITTER_EMAIL", "rsi-agent@localhost")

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

    for i in range(1, args.iterations + 1):
        log(f"iteration {i}/{args.iterations}")
        e = iterate(target, dry=args.dry_run)
        mark = "ACCEPTED" if e.get("accepted") else "rejected"
        log(f"{mark} [{e.get('focus')}] {e.get('commit_message', '')[:70]} | {e.get('reason', '')[:160]}")
        if not args.dry_run:
            n_done = sum(1 for x in journal_entries() if x.get("kind") == "target")
            if n_done % CFG["reflect_every"] == 0:
                log("reflecting on own performance...")
                reflect()
    log(f"done. Review with: cd {target} && git log --oneline {CFG['work_branch']}")


if __name__ == "__main__":
    main()
