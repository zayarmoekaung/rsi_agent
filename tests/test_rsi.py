"""Harness tests. Each test works in a temp copy of the self repo layout, never the real one."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

RSI_PATH = Path(__file__).resolve().parent.parent / "rsi.py"


def _load_rsi():
    spec = importlib.util.spec_from_file_location("rsi_under_test", RSI_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout.strip()


@pytest.fixture
def rsi(tmp_path, monkeypatch):
    """rsi module pointed at a fresh temp self repo with one committed generation (gen 0)."""
    mod = _load_rsi()
    self_dir = tmp_path / "rsi-agent"
    agent = self_dir / "agent"
    mem = self_dir / "memory"
    (agent / "prompts").mkdir(parents=True)
    mem.mkdir()
    (agent / "lessons.md").write_text("- gen0 lesson\n", encoding="utf-8")
    (agent / "strategy.json").write_text(json.dumps({"generation": 0}), encoding="utf-8")
    (agent / "prompts" / "propose.md").write_text("prompt\n", encoding="utf-8")
    _git(self_dir, "init", "-q")
    _git(self_dir, "config", "user.email", "t@localhost")
    _git(self_dir, "config", "user.name", "t")

    monkeypatch.setattr(mod, "SELF_DIR", self_dir)
    monkeypatch.setattr(mod, "AGENT_DIR", agent)
    monkeypatch.setattr(mod, "MEM_DIR", mem)
    monkeypatch.setattr(mod, "JOURNAL", mem / "journal.jsonl")
    monkeypatch.setattr(mod, "GENS", mem / "generations.json")
    monkeypatch.setattr(mod, "CFG", {"reflect_every": 2, "rollback_margin": 0.05})

    mod.GENS.write_text("[]", encoding="utf-8")
    _git(self_dir, "add", "-A")
    _git(self_dir, "commit", "-q", "-m", "gen 0")
    gens = [{"gen": 0, "parent": None, "ts": "t", "note": "initial",
             "commit": _git(self_dir, "rev-parse", "--short", "HEAD")}]
    mod.GENS.write_text(json.dumps(gens), encoding="utf-8")
    return mod


def _journal(mod, gen: int, accepted: list[bool]) -> None:
    for a in accepted:
        mod.append_journal({"kind": "target", "gen": gen, "accepted": a,
                            "score_before": 0.0, "score_after": 0.01 if a else 0.0})


def _gens(mod) -> list[dict]:
    return json.loads(mod.GENS.read_text(encoding="utf-8"))


def test_rollback_skips_parent_without_commit(rsi, capsys):
    """A parent generation without a snapshot commit must not crash the rollback (was KeyError)."""
    gens = _gens(rsi)
    gens.append({"gen": 1, "parent": 0, "ts": "t", "note": "crashed mid-snapshot"})  # no "commit"
    gens.append({"gen": 2, "parent": 1, "ts": "t", "note": "worse",
                 "commit": _git(rsi.SELF_DIR, "rev-parse", "--short", "HEAD")})
    rsi.GENS.write_text(json.dumps(gens), encoding="utf-8")
    _journal(rsi, 1, [True, False])
    _journal(rsi, 2, [False, False])
    before = rsi.GENS.read_text(encoding="utf-8")

    assert rsi.maybe_rollback_generation() is False
    assert "has no snapshot commit" in capsys.readouterr().out
    assert rsi.GENS.read_text(encoding="utf-8") == before  # nothing recorded, nothing restored


def test_rollback_restores_parent_with_commit(rsi):
    """The normal rollback still works and records a new generation with a commit."""
    gen0_commit = _gens(rsi)[0]["commit"]
    (rsi.AGENT_DIR / "lessons.md").write_text("- gen1 worse lesson\n", encoding="utf-8")
    rsi.record_generation(_gens(rsi), {"gen": 1, "parent": 0, "ts": "t", "note": "gen1"}, "self: generation 1")
    _journal(rsi, 0, [True, False])
    _journal(rsi, 1, [False, False])

    assert rsi.maybe_rollback_generation() is True
    gens = _gens(rsi)
    assert gens[-1]["gen"] == 2 and gens[-1]["parent"] == 0 and gens[-1]["commit"]
    assert (rsi.AGENT_DIR / "lessons.md").read_text(encoding="utf-8") == "- gen0 lesson\n"
    assert gens[0]["commit"] == gen0_commit


RULES = "python/src/baresexp/grammar/default-rules.json"
EDITABLE = ["python/src/baresexp/**/*.py", "python/src/baresexp/**/*.json"]
NEW_RULE = {"id": "fil-099", "priority": 50, "pattern": "\\bbasically\\b", "category": "filler", "action": "remove"}


@pytest.fixture(scope="module")
def baresexp_clone(tmp_path_factory):
    src = RSI_PATH.parent.parent / "BareSexp"
    if not (src / ".git").exists():
        pytest.skip("BareSexp sibling repo not found")
    dst = tmp_path_factory.mktemp("target") / "BareSexp"
    subprocess.run(["git", "clone", "-q", str(src), str(dst)], check=True)
    return dst


@pytest.fixture
def target(baresexp_clone):
    yield baresexp_clone
    _git(baresexp_clone, "checkout", "-q", "--", ".")
    _git(baresexp_clone, "clean", "-qfd")


def _rules(repo: Path) -> list:
    return json.loads((repo / RULES).read_text(encoding="utf-8"))


def _numstat(repo: Path, rel: str) -> tuple[int, int]:
    added, removed, _ = _git(repo, "diff", "--numstat", "--", rel).split("\t")
    return int(added), int(removed)


@pytest.mark.parametrize("replace", [
    NEW_RULE,                              # a real JSON object (what the model actually sends)
    [NEW_RULE],                            # a list of objects
    json.dumps(NEW_RULE),                  # a JSON string
    json.dumps(NEW_RULE, indent=2) + ",",  # a copied array element with its trailing comma
    "```json\n" + json.dumps(NEW_RULE) + "\n```",
], ids=["dict", "list", "string", "trailing-comma", "fenced"])
def test_json_append_accepts_object_forms_and_diff_is_additions_only(rsi, target, replace):
    before = _rules(target)
    rsi.apply_edits(target, [{"file": RULES, "op": "json_append", "replace": replace}], EDITABLE, [])
    assert _rules(target) == before + [NEW_RULE]
    added, removed = _numstat(target, RULES)
    assert (added, removed) == (7, 0)  # only the new rule's 7 lines; existing entries untouched


def test_json_append_keeps_crlf(rsi, target):
    path = target / RULES
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    _git(target, "-c", "core.autocrlf=false", "commit", "-qam", "crlf")
    rsi.apply_edits(target, [{"file": RULES, "op": "json_append", "replace": NEW_RULE}], EDITABLE, [])
    raw = path.read_bytes()
    assert raw.count(b"\n") == raw.count(b"\r\n")
    assert _numstat(target, RULES) == (7, 0)
    _git(target, "reset", "-q", "--hard", "HEAD~1")


@pytest.mark.parametrize("edit, expect", [
    ({"file": RULES, "op": "json_append", "replace": str(NEW_RULE)}, "double quotes"),     # python repr
    ({"file": RULES, "op": "json_append", "replace": ""}, "replace is empty"),
    ({"file": RULES, "op": "json_append"}, "replace is missing"),
    ({"file": RULES, "op": "json_append", "replace": "[1, 2]"}, "must be one JSON object"),
    ({"file": "python/src/baresexp/builder.py", "op": "json_append", "replace": NEW_RULE}, "only works on .json"),
    ({"file": "python/src/baresexp/builder.py", "search": "x", "replace": NEW_RULE}, "replace must be a string"),
    ({"replace": "x"}, "\"file\" path string"),
    ({"file": RULES, "search": ["x"], "replace": "y"}, "search must be a string"),
], ids=["repr", "empty", "missing", "not-object", "py-file", "dict-for-replace", "no-file", "search-list"])
def test_bad_edits_get_specific_rejections(rsi, target, edit, expect):
    with pytest.raises(ValueError, match=expect.replace("(", r"\(")):
        rsi.apply_edits(target, [edit], EDITABLE, [])
    assert _git(target, "status", "--porcelain") == ""


def _rule(**kw):
    return {**NEW_RULE, **kw}


@pytest.mark.parametrize("rule, expect", [
    # the exact rule the proposer sent in the 2026-12-05 dry run
    ({"id": "num-001", "priority": 95, "pattern": "\\b\\d+(?:\\.\\d+)?(?:\\s|$)",
      "category": "numbers", "action": "protect"}, "no action \"protect\""),
    (_rule(category="numbers"), "no category \"numbers\""),
    (_rule(id="pol-001"), "already used"),
    (_rule(priority="high"), "priority must be an integer"),
    (_rule(pattern="\\b(unclosed"), "not a valid regex"),
    (_rule(action="replace"), "needs a \"replacement\" string"),
    ({k: v for k, v in NEW_RULE.items() if k != "category"}, "missing category"),
], ids=["protect", "bad-category", "dup-id", "priority", "regex", "replace-no-replacement", "missing-key"])
def test_invalid_grammar_rule_is_rejected_and_nothing_written(rsi, target, rule, expect):
    with pytest.raises(ValueError, match=re.escape(expect)):
        rsi.apply_edits(target, [{"file": RULES, "op": "json_append", "replace": rule}], EDITABLE, [])
    assert _git(target, "status", "--porcelain") == ""  # neither the rules file nor its mirror changed


def test_replace_edit_that_breaks_rules_json_is_rejected(rsi, target):
    anchor = f'"id": "{_rules(target)[-1]["id"]}",'
    edit = {"file": RULES, "search": anchor, "replace": anchor + ","}  # a stray comma
    with pytest.raises(ValueError, match="no longer valid JSON"):
        rsi.apply_edits(target, [edit], EDITABLE, [])


def test_valid_rule_with_replacement_is_accepted_and_mirrored(rsi, target, monkeypatch):
    monkeypatch.setattr(rsi, "CFG", {"mirror_files": [[RULES, "src/core/grammar/default-rules.json"]]})
    rule = _rule(id="prp-099", action="replace", replacement="via ", category="prepositions")
    touched = rsi.apply_edits(target, [{"file": RULES, "op": "json_append", "replace": rule}], EDITABLE, [])
    assert "src/core/grammar/default-rules.json" in touched
    assert _rules(target)[-1] == rule


def test_rule_enums_match_baresexp_types(rsi, target):
    """The harness's allowed actions/categories must match both BareSexp type definitions."""
    py = (target / "python/src/baresexp/grammar/types.py").read_text(encoding="utf-8")
    ts = (target / "src/core/grammar/types.ts").read_text(encoding="utf-8")

    def py_enum(name):
        body = re.search(rf"class {name}\(str, Enum\):(.*?)(?:\n\n|\Z)", py, re.S).group(1)
        return set(re.findall(r'=\s*"([^"]+)"', body))

    def ts_union(name):
        body = re.search(rf"export type {name} =(.*?);", ts, re.S).group(1)
        return set(re.findall(r"'([^']+)'", body))

    assert set(rsi.RULE_ACTIONS) == py_enum("RuleAction") == ts_union("RuleAction")
    assert set(rsi.RULE_CATEGORIES) == py_enum("RuleCategory") == ts_union("RuleCategory")


def test_dry_run_rejection_is_tagged_and_not_counted(rsi, target, monkeypatch):
    """A rejected --dry-run attempt is journaled as dry and left out of stats and the reflect counter."""
    monkeypatch.setattr(rsi, "CFG", {**rsi.CFG, "editable_globs": EDITABLE, "new_file_globs": [],
                                     "max_file_chars": 9000, "proposer_model": "mock", "mirror_files": []})
    monkeypatch.setattr(rsi, "bench", lambda t: {"score": 0.0, "worst": []})
    monkeypatch.setattr(rsi, "discover_world", lambda: {})
    monkeypatch.setattr(rsi, "world_block", lambda w: "")
    monkeypatch.setattr(rsi, "pick_focus", lambda s, t: RULES)
    bad = {"file": RULES, "op": "json_append", "replace": {**NEW_RULE, "action": "protect"}}
    monkeypatch.setattr(rsi, "ollama_chat", lambda *a, **k: {
        "thought": "t", "action": "propose_edit", "args": {"edits": [bad], "commit_message": "m"}})
    _journal(rsi, 0, [True])  # one real attempt

    e = rsi.iterate(target, dry=True)
    assert "no action \"protect\"" in e["reason"]
    raw = [json.loads(l) for l in rsi.JOURNAL.read_text(encoding="utf-8").splitlines()]
    assert raw[-1]["dry"] is True and raw[-1]["reason"] == e["reason"]
    assert len(rsi.journal_entries()) == 1 and len(rsi.journal_entries(include_dry=True)) == 2
    assert rsi.gen_stats(0)["n"] == 1

    e = rsi.iterate(target, dry=False)  # the same rejection in a real run still counts
    assert "dry" not in e and len(rsi.journal_entries()) == 2
    assert _git(target, "status", "--porcelain") == ""


def _stub_iterate(rsi, monkeypatch, focus: str, reply: dict) -> list[str]:
    """Make iterate() run offline on `focus`; returns the list the proposer prompts land in."""
    monkeypatch.setattr(rsi, "CFG", {**rsi.CFG, "editable_globs": EDITABLE, "new_file_globs": [],
                                     "max_file_chars": 9000, "proposer_model": "mock", "mirror_files": []})
    monkeypatch.setattr(rsi, "bench", lambda t: {"score": 0.0, "worst": [
        {"text": "cost 150 dollars", "reduce": {"out": "cost 150 dollars", "missing": []},
         "compile": {"out": "(task t (description cost))", "missing": ["150", "dollars"]}}]})
    monkeypatch.setattr(rsi, "discover_world", lambda: {})
    monkeypatch.setattr(rsi, "world_block", lambda w: "WORLD-BLOCK")
    monkeypatch.setattr(rsi, "pick_focus", lambda s, t: focus)
    prompts: list[str] = []

    def chat(model, system, user, schema, temperature, max_tokens=None):
        prompts.append(user)
        return reply

    monkeypatch.setattr(rsi, "ollama_chat", chat)
    return prompts


GIVE_UP = {"thought": "t", "action": "give_up", "args": {"reason": "test"}}


def test_rule_rejection_shows_the_fix_within_the_shown_length(rsi, target):
    """The model sees reasons cut at REASON_CHARS; the allowed values and the advice must fit."""
    for rule, must in [(_rule(action="protect"), "enabled"), (_rule(category="numbers"), "structure")]:
        with pytest.raises(ValueError) as exc:
            rsi.apply_edits(target, [{"file": RULES, "op": "json_append", "replace": rule}], EDITABLE, [])
        shown = f"edit rejected: {exc.value}"[:rsi.REASON_CHARS]
        assert must in shown, shown
        assert rsi.classify_failure(f"edit rejected: {exc.value}") != "infra"


def test_minimizer_focus_hides_rules_and_labels_compile_stage(rsi, target, monkeypatch):
    """compile losses come from minimizer.py; the rules file must not be pushed at the model there."""
    prompts = _stub_iterate(rsi, monkeypatch, "python/src/baresexp/minimizer.py", GIVE_UP)
    rsi.iterate(target, dry=True)
    p = prompts[0]
    assert "GRAMMAR RULES" not in p and "default-rules.json" not in p.split("FILES YOU'VE SEEN:")[1].split("\n")[0]
    assert "minimal-mode compile: minimize_description in minimizer.py" in p
    assert "grammar rules are NOT used here" in p


def test_reducer_focus_still_shows_rules(rsi, target, monkeypatch):
    prompts = _stub_iterate(rsi, monkeypatch, "python/src/baresexp/grammar/reducer.py", GIVE_UP)
    rsi.iterate(target, dry=True)
    assert "--- GRAMMAR RULES" in prompts[0]


def _reject(rsi, reason: str, n: int = 1) -> None:
    for _ in range(n):
        rsi.append_journal({"kind": "target", "gen": 0, "accepted": False, "reason": reason,
                            "failure_class": rsi.classify_failure(reason)})


def test_repeat_warning_fires_on_same_mistake_with_different_details(rsi):
    _reject(rsi, 'edit rejected: rule num-001: no action "protect"; use remove')
    _reject(rsi, 'edit rejected: rule num-001: no category "numbers"; use one of')
    assert rsi.repeat_warning() == ""
    _reject(rsi, 'edit rejected: rule num-001: no action "keep"; use remove')
    w = rsi.recent_summary()
    assert "WARNING: 3 of your last 3 attempts were rejected the same way" in w
    assert 'no action "keep"' in w


def test_repeat_warning_not_hidden_by_one_different_failure(rsi):
    """The 2026-12-05 run: a streak of num-001 rejections, then one cut-off reply."""
    _reject(rsi, 'edit rejected: rule num-001: no action "protect"; use remove', 4)
    _reject(rsi, "model error: reply was cut off at the 1500-token limit before the JSON ended")
    w = rsi.repeat_warning()
    assert w.startswith("WARNING: 4 of your last 5") and 'no action "protect"' in w


def test_repeat_warning_quiet_for_varied_or_accepted_attempts(rsi):
    _reject(rsi, "edit rejected: search text not found in a.py; read a.py first")
    _reject(rsi, "no propose_edit received")
    _reject(rsi, 'edit rejected: rule num-001: no action "protect"', 2)
    _journal(rsi, 0, [True])
    assert rsi.repeat_warning() == ""
    _reject(rsi, "timeout: gate pytest", 5)  # infra failures are not the model's mistake
    assert rsi.repeat_warning() == ""


def test_proposer_prompt_comes_from_propose_md(rsi, target, monkeypatch):
    """The reflector edits agent/prompts/propose.md, so the action loop must use it."""
    (rsi.AGENT_DIR / "prompts" / "propose.md").write_text(
        "MY-OWN-PROMPT {{WORLD}} | {{GOALS}} | {{LESSONS}} | {{RECENT}} | {{BENCH}} | "
        "focus={{FOCUS}} | {{EDITABLE}}\n```\n{{FILE}}\n```\n", encoding="utf-8")
    prompts = _stub_iterate(rsi, monkeypatch, "python/src/baresexp/minimizer.py", GIVE_UP)
    rsi.iterate(target, dry=True)
    p = prompts[0]
    assert p.startswith("MY-OWN-PROMPT WORLD-BLOCK")
    assert "focus=python/src/baresexp/minimizer.py" in p and "def minimize_description" in p
    assert "{{" not in p.split("HOW TO ANSWER")[0]
    assert "propose_edit" in p.split("HOW TO ANSWER")[1]  # the protocol always comes from the harness


def test_broken_propose_md_falls_back_to_builtin_context(rsi, target, monkeypatch):
    (rsi.AGENT_DIR / "prompts" / "propose.md").write_text("no placeholders here\n", encoding="utf-8")
    prompts = _stub_iterate(rsi, monkeypatch, "python/src/baresexp/minimizer.py", GIVE_UP)
    rsi.iterate(target, dry=True)
    assert prompts[0].startswith("WORLD-BLOCK") and "FOCUS FILE: python/src/baresexp/minimizer.py" in prompts[0]


def test_cut_off_reply_gets_a_clear_reason(rsi, monkeypatch):
    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"message": {"content": '{\n  "thought": "a very long'},
                               "done_reason": "length"}).encode()

    monkeypatch.setattr(rsi, "CFG", {**rsi.CFG, "num_ctx": 1024, "ollama_url": "http://x", "request_timeout_s": 5})
    monkeypatch.setattr(rsi.urllib.request, "urlopen", lambda *a, **k: Resp())
    with pytest.raises(ValueError, match="cut off at the 1500-token limit"):
        rsi.ollama_chat("m", "s", "u", {}, 0.3, max_tokens=1500)


WORLD = {"self": {"name": "rsi-agent", "generation": 7, "iterations_so_far": 64, "accepted_so_far": 1},
         "root": "C:\\root with space", "siblings": [{"name": "BareSexp", "role": "target", "branch": "rsi/work"}]}


def _dogfood(rsi, monkeypatch, target):
    monkeypatch.setattr(rsi, "ROOT", target.parent)
    monkeypatch.setattr(rsi, "CFG", {**rsi.CFG, "dogfood_baresexp": True, "target_repo": target.name})
    monkeypatch.setattr(rsi, "_dogfood_warned", set())


def test_world_block_compiled_by_target_in_a_subprocess(rsi, target, monkeypatch):
    _dogfood(rsi, monkeypatch, target)
    before = {k for k in sys.modules if k.split(".")[0] == "baresexp"}
    out = rsi.world_block(WORLD)
    assert out.startswith("(context self") and "generation 7" in out and "iterations 64 accepted 1" in out
    assert {k for k in sys.modules if k.split(".")[0] == "baresexp"} == before  # never imported here


def test_world_block_falls_back_loudly_once(rsi, target, monkeypatch, capsys):
    _dogfood(rsi, monkeypatch, target)
    (target / "python/src/baresexp/__init__.py").write_text("raise RuntimeError('boom from rsi/work')\n",
                                                             encoding="utf-8")
    out1, out2 = rsi.world_block(WORLD), rsi.world_block(WORLD)
    assert out1 == out2 and out1.startswith("self: rsi-agent gen=7")
    logged = capsys.readouterr().out
    assert logged.count("dogfood: BareSexp could not compile the world block") == 1
    assert "boom from rsi/work" in logged


def test_target_python_uses_worktree_not_installed_copy(rsi, target, monkeypatch):
    """-I ignores PYTHONPATH, so try_reduce used to import an installed baresexp instead of rsi/work."""
    monkeypatch.setattr(rsi, "CFG", {**rsi.CFG, "tool_timeout_s": 20})
    (target / "python/src/baresexp/__init__.py").write_text(
        "class _R:\n    simplified = 'FROM-WORKTREE'\n"
        "def reduce_natural_language(t):\n    return _R()\n", encoding="utf-8")
    out = rsi.action_try_reduce(target, {"text": 'say "hi" & 7 days'})
    assert "reduce:\nFROM-WORKTREE" in out
    assert "compile:\nError:" in out  # builder is gone in this stub, and the error is shown


def test_try_reduce_on_real_worktree(rsi, target, monkeypatch):
    monkeypatch.setattr(rsi, "CFG", {**rsi.CFG, "tool_timeout_s": 20})
    out = rsi.action_try_reduce(target, {"text": "Do not delete files older than 7 days"})
    assert "7 days" in out.split("compile:")[0] and "(task t" in out


def test_run_timeout_kills_the_whole_tree(rsi, tmp_path):
    """A hanging command with a child: run() must raise TimeoutExpired quickly and the child must
    die too. (It used to crash with UnboundLocalError and leave the child running.)"""
    import time
    beat = tmp_path / "beat.txt"
    child = ("import time, sys\n"
             "end = time.time() + 30\n"
             "while time.time() < end:\n"
             "    open(sys.argv[1], 'a').write('x'); time.sleep(0.1)\n")
    parent = ("import subprocess, sys, time\n"
              f"subprocess.Popen([sys.executable, '-c', {child!r}, {str(beat)!r}])\n"
              "time.sleep(60)\n")
    t0 = time.time()
    with pytest.raises(subprocess.TimeoutExpired):
        rsi.run([sys.executable, "-c", parent], cwd=tmp_path, timeout=2)
    assert time.time() - t0 < 15  # did not wait for the child's 30 s
    time.sleep(0.5)
    size = beat.stat().st_size
    assert size > 0  # the child really ran
    time.sleep(1.0)
    assert beat.stat().st_size == size  # and is dead now


def test_run_returns_output_and_decodes_utf8(rsi, tmp_path):
    p = rsi.run([sys.executable, "-c", "print('héllo ✓'); import sys; sys.exit(3)"], cwd=tmp_path)
    assert p.returncode == 3 and p.stdout.strip() == "héllo ✓"
    with pytest.raises(RuntimeError, match="failed"):
        rsi.run([sys.executable, "-c", "import sys; sys.exit(1)"], cwd=tmp_path, check=True)


def test_record_generation_drops_entry_when_snapshot_fails(rsi, monkeypatch):
    """If the snapshot commit fails, no generation without a commit is left in generations.json."""
    before = _gens(rsi)

    def boom(msg):
        raise RuntimeError("git add failed")

    monkeypatch.setattr(rsi, "snapshot_self", boom)
    with pytest.raises(RuntimeError, match="git add failed"):
        rsi.record_generation(_gens(rsi), {"gen": 1, "parent": 0, "ts": "t", "note": "x"}, "self: generation 1")
    after = _gens(rsi)
    assert after == before
    assert all(g.get("commit") for g in after)
