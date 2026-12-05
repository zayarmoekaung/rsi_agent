# BareSexp: minimal-mode compile drops numbers and late words

Status: **fixed on BareSexp branch `fix/minimizer-keeps-numbers`, not committed or merged yet.**
Found 2026-12-05 while analysing an `rsi.py -n 30` run in which all 30 proposals were
rejected. This is a BareSexp bug, not a harness bug.

## Fix (2026-12-05)

Branch `fix/minimizer-keeps-numbers`, created from `main` (neither `main` nor `rsi/work` changed):

- `python/src/baresexp/minimizer.py` and `src/core/minimizer.ts` were rewritten to the same rules:
  - no 6-word cap and no 40-character cut on descriptions (field names keep their 40-character cap)
  - numbers are always kept: one digit (`7`), decimals (`2.3`) and percentages (`50%`)
  - negations are always kept (`not`, `no`, `never`, `none`, `nor`, `without`, `cannot`), and
    contractions become them: `don't` gives `do-not`, `can't` gives `not`, `won't` gives `not`
  - pronouns and filler added to the stop words (`you`, `i`, `we`, `it`, `please`, `just`, …)
  - phrases `in order to`, `make sure (that|to)` and `be sure to` are dropped
- Tests: `tests/fixtures/minimizer-cases.json` (15 cases) is shared by
  `python/tests/test_minimizer.py` and `tests/minimizer.test.ts`, so both languages must give the same
  output. Both also check that the minimized description survives compile and parse.

| input | before | after |
|---|---|---|
| Do not delete files older than 7 days | `do-not-delete-files-older-than` | `do-not-delete-files-older-than-7-days` |
| …December 20 that cost less than 150 dollars | `search-flights-yangon-bangkok-december-2` | `search-flights-yangon-bangkok-december-20-cost-less-than-150-dollars` |
| In order to answer … version 2.3 of the API | `order-answer-question-you-need-look` | `answer-question-need-look-at-documentation-version-2.3-api` |

Results:

| | score | meaning_losses |
|---|---|---|
| `main` | -0.17586 | 23 |
| `fix/minimizer-keeps-numbers` | 0.09749 | 4 (3 from `vrb-002` stemming in reduce, 1 from the `2.3` quirk) |
| `rsi/work` + this fix (measured in a temporary worktree) | 0.14035 | 2 (both from the `2.3` quirk below) |

Checks: Python `100 passed`; `tsc --noEmit` clean; vitest `97 passed`; the harness gates
(`run_gates`) all pass on the branch.

Trade-off: minimal descriptions get longer for long inputs, because nothing is cut any more. Only
low-value words are dropped.

Not related, and it was already failing: `tests/roundtrip.test.js` and `tests/minimal-mode.test.js`
are `node:test` files that import `dist/` (untracked build output), so plain `vitest run` reports them
as failed suites. `roundtrip.test.js` fails with `input.trim is not a function` in `dist/core/parser.js`.
The harness's vitest gate lists only specific files, so it isn't affected. The new
`tests/minimizer.test.ts` isn't in that list either. Add it to `config.json` if the gate should
run it.

## Before merging

1. Commit on `fix/minimizer-keeps-numbers`.
2. Merge into `main` (your call), then into `rsi/work`, so the agent's benchmark and dogfooding use it.
3. `rsi.py` needs BareSexp clean: `prepare_target` refuses to start while the branch has uncommitted
   changes, and it switches back to `rsi/work` by itself.

---

The original analysis follows.

## Symptom

In the benchmark (`python -I bench/score.py --repo ../BareSexp`), most `meaning_losses` come
from the **compile** stage, not **reduce**. Reduce keeps the numbers; compile loses them:

| input | `minimize_description` output | lost |
|---|---|---|
| Search for flights from Yangon to Bangkok on December 20 that cost less than 150 dollars | `search-flights-yangon-bangkok-december-2` | `20` (cut to `2`), `less`, `150`, `dollars` |
| In order to answer the question, you will need to look at the documentation for version 2.3 of the API | `order-answer-question-you-need-look` | `documentation`, `2.3`, `api` |
| Make sure to cite at least two sources for every claim that you make in the answer | `make-sure-cite-at-least-two` | `sources`, `claim`, `answer` |
| Do not delete files older than 7 days | `do-not-delete-files-older-than` | `7`, `days`: the instruction now means something else |

## Cause

`python/src/baresexp/minimizer.py` `minimize_description()`, and the same code in
`src/core/minimizer.ts` `minimizeDescription()`:

1. **`core = words[:6]`** (TS: `words.slice(0, 6)`) keeps only the first 6 non-stop words. Everything
   after them is dropped, however important it is. Numbers and objects tend to come late in a sentence.
2. **`_kebab(...)[:40]`** (TS: `normalizeToKebabCase(...).slice(0, 40)`) cuts at 40 characters,
   which can split a token (`december-20` becomes `december-2`).
3. **`re.sub(r"[^a-zA-Z0-9\s-]", " ", text)`** turns `2.3` into `2 3`, and then the
   **`len(w) > 1`** filter throws away both digits. Every one-digit number (`7 days`, `5 bullets`)
   is dropped by that filter too.
4. The stop-word list removes `can`, `will`, `should`, `would`, etc. That's fine in general, but
   check it never removes negations. `not` isn't in the list today, so keep it that way.

Callers: `compiler.py` (lines ~28 and ~154) and `context.py` (lines ~28 and ~52), plus the TS
`compiler.ts` and `context.ts`. Every `minimal`-mode description goes through this function.

## Suggested direction (for whoever fixes it)

- Never drop number tokens: keep digits (including one-digit ones) and keep `2.3`-style decimals,
  either as one token (`2-3` or `2.3`) or at least without losing the digits.
- Replace the fixed 6-word / 40-character limits with a budget that only removes low-value words.
  Prefer dropping stop words and filler; never drop numbers, negations or the words after them.
- If a hard length limit stays, cut at a word boundary, never inside a token.
- Change Python and TS together (same rules, same output). Add tests for each language:
  `python/tests/` and `tests/` (vitest). Cover at least "older than 7 days", "December 20",
  "version 2.3" and "150 dollars".
- Re-run the benchmark. Score is `reduction` only when nothing in `keep` is missing, so keeping
  more words can raise the score even though it shrinks the text less.

## Related benchmark quirk: fixed 2026-12-05, at the human's request

`kept()` in `bench/score.py` now splits each keep term with `words()`, the same way as the output. A
term that becomes several words (`2.3` → `2`, `3`) counts as kept only when they appear together and
in order. `2.3` is the only such term in `cases.json`. Rescored: `ed111d1` (old main) -0.17586
(unchanged), `main` 0.11467 (3 losses, all `vrb-002` stemming), `rsi/work` 0.17655 (0 losses).
Scores recorded before this change aren't comparable for case 6. Say so in the commit message.

The original description:

`bench/score.py` `words()` splits output on `.`, so `2.3` becomes `2`, `3`, but the term in `keep`
stays `2.3`. `kept('... version 2.3 of api', ['2.3'])` returns `['2.3']` (missing) even though the
text contains it. Case 1 (version 2.3) can never pass, whatever the agent does, and that keeps
telling the model that "numbers are lost" in the reduce stage. A fix is to split each `keep` term
with `words()` too and require all of its parts. CLAUDE.md rule 4 says changes to `bench/` need
your go-ahead, and they reset comparability between generations, so say so in the commit message.
