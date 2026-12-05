"""Compression benchmark for BareSexp — the RSI agent's fitness function.

Run:  python -I bench/score.py --repo ../BareSexp
Prints one JSON object on stdout.

The agent may NOT edit this file or cases.json (they live outside its editable set),
so it cannot game its own score.

Score per case = token reduction (0..1) through two pipelines:
  1. reduce_natural_language(text)
  2. builder.minimal().task(description=text).compile(mode="minimal")
A case scores 0 for a pipeline if any `keep` word is lost (meaning loss).
Final score = mean case score - 0.5 * meaning-loss rate - 1.0 * crash rate.
"""

import argparse
import json
import re
import sys
from pathlib import Path


def words(s: str) -> list[str]:
    return [w for w in re.split(r"[\s\-()_,.;:!?\"']+", s.lower()) if w]


def tokens(s: str) -> int:
    # Rough but stable: words + punctuation/paren tokens. Good enough for a relative score.
    return len(re.findall(r"\w+|[^\w\s]", s))


def kept(output: str, keep: list[str]) -> list[str]:
    out = set(words(output))
    joined = " ".join(words(output))
    missing = []
    for k in keep:
        k = k.lower()
        parts = words(k)
        if len(parts) > 1:
            # A term that splits into several words ("2.3" -> "2", "3") is split the same way as
            # the output, so it is kept when those words appear together, in order.
            if f" {' '.join(parts)} " in f" {joined} ":
                continue
            missing.append(k)
            continue
        if k in out or k in joined:
            continue
        # accept simple stems (validates -> validat, flights -> flight)
        if any(w.startswith(k[: max(4, len(k) - 3)]) for w in out):
            continue
        missing.append(k)
    return missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cases", default=str(Path(__file__).with_name("cases.json")))
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo).resolve() / "python" / "src"))
    try:
        from baresexp import builder, reduce_natural_language, parse_baresexp  # noqa
    except Exception as e:  # library import broken = score 0
        print(json.dumps({"score": 0.0, "error": f"import failed: {e!r}", "cases": []}))
        return

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    results = []
    losses = crashes = 0
    for i, c in enumerate(cases):
        text, keep = c["text"], c["keep"]
        base = tokens(text)
        row = {"i": i, "text": text}
        sub = []
        for name in ("reduce", "compile"):
            try:
                if name == "reduce":
                    out = reduce_natural_language(text).simplified
                    base_n = base
                else:
                    out = builder.minimal().task("t", description=text).compile(mode="minimal").baresexp
                    parse_baresexp(out)  # must stay parseable
                    base_n = tokens(f'(task t (description "{text}"))')
                missing = kept(out, keep)
                red = max(0.0, 1 - tokens(out) / max(1, base_n))
                s = 0.0 if missing else red
                losses += bool(missing)
                row[name] = {"out": out, "reduction": round(red, 4), "missing": missing, "score": round(s, 4)}
                sub.append(s)
            except Exception as e:
                crashes += 1
                row[name] = {"error": repr(e)[:200], "score": 0.0}
                sub.append(0.0)
        row["score"] = round(sum(sub) / len(sub), 4)
        results.append(row)

    n = max(1, len(cases) * 2)
    mean = sum(r["score"] for r in results) / max(1, len(results))
    score = mean - 0.5 * losses / n - 1.0 * crashes / n
    worst = sorted(results, key=lambda r: r["score"])[:4]
    print(json.dumps({
        "score": round(score, 5),
        "mean_reduction_score": round(mean, 5),
        "meaning_losses": losses,
        "crashes": crashes,
        "n_cases": len(cases),
        "worst": worst,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
