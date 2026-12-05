# rsi-agent

A gated recursive-self-improvement loop that runs on local Ollama models. It improves its
sibling repo **BareSexp** and, every few iterations, improves **itself**.

```
workspace/
├── rsi-agent/          <- this repo ("self")
│   ├── rsi.py          harness (the model never edits this)
│   ├── config.json     models, gates, which files are editable
│   ├── bench/          fitness function + test cases (the model never edits these)
│   ├── agent/          THE PART THAT SELF-IMPROVES
│   │   ├── prompts/propose.md
│   │   ├── lessons.md
│   │   └── strategy.json
│   └── memory/         journal.jsonl, generations.json, self_code_ideas.md
└── BareSexp/           <- sibling ("target"), edited only on branch rsi/work
```

## How it works

**Target loop (every iteration)**
1. Discovers itself and its siblings (paths, branches, generation, track record).
2. Runs the compression benchmark and shows the model the worst cases.
3. The 4B model proposes one small `search/replace` edit (JSON-schema constrained output).
4. The edit is applied on `rsi/work` → pytest, examples, tsc/vitest (if installed) → benchmark.
5. Kept only if tests pass **and** the score went up (or, for docs/tests, the 8B reviewer approves).
   Otherwise `git reset --hard`. Every attempt is written to `memory/journal.jsonl`.

**Self loop (every `reflect_every` iterations)**
1. The 8B model reads its own journal: acceptance rate, failure reasons, wins.
2. It rewrites its own `lessons.md`, focus weights, temperature, goals, and makes one edit to its
   own proposer prompt. That is a new **generation**, committed in this repo.
3. If the new generation's acceptance rate and score gain are worse than the previous
   generation's, the harness reverts `agent/` to the previous generation automatically.
4. Ideas for changing `rsi.py` itself go to `memory/self_code_ideas.md` for you to review.

**Recursion bonus:** the agent's "who am I / where am I" context is compiled with BareSexp
itself (from the sibling's current `rsi/work` code). When it improves BareSexp, its own prompts
get built by the improved version.

## Run

```bash
cd workspace/rsi-agent
bash setup.sh                 # clones BareSexp next to it, pulls models, runs --check
python3 rsi.py --dry-run -n 1 # see one proposal as a diff, nothing applied
python3 rsi.py -n 30          # real run
python3 rsi.py --status       # accepted/attempted per generation
```

Review the work: `cd ../BareSexp && git log -p rsi/work`. Merge what you like into main
yourself. Nothing is ever pushed.

## Tuning

- Slow machine / low VRAM: set all three models to `qwen3.5:4b` in `config.json` (no model swapping).
- Want to compare models: `python3 rsi.py -n 20 --model qwen3:8b`, then compare `--status` rates.
- If a model prints thinking text instead of JSON, keep `"think": false`.
- Add your own benchmark cases to `bench/cases.json` (`keep` = words that must survive).
