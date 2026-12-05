"""
name: bench_case
description: Run one benchmark case and show reduce/compile outputs and missing words.
args: {"index": 0}
"""
import json
import sys
import os
from pathlib import Path


def main(args: dict) -> str:
    idx = args.get("index", 0)
    target = os.environ.get("RSI_TARGET", "")
    if not target:
        return json.dumps({"error": "RSI_TARGET not set"})
    sys.path.insert(0, str(Path(target) / "python" / "src"))
    try:
        from baresexp import builder, reduce_natural_language, parse_baresexp
    except Exception as e:
        return json.dumps({"error": f"import failed: {e!r}"})

    cases_path = Path(__file__).resolve().parent.parent.parent / "bench" / "cases.json"
    if not cases_path.exists():
        return json.dumps({"error": f"cases.json not found at {cases_path}"})
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if idx < 0 or idx >= len(cases):
        return json.dumps({"error": f"index {idx} out of range (0-{len(cases)-1})"})

    c = cases[idx]
    text, keep = c["text"], c["keep"]
    try:
        reduced = reduce_natural_language(text)
        reduce_out = reduced.simplified
    except Exception as e:
        reduce_out = f"Error: {e}"

    try:
        compiled = builder.minimal().task("t", description=text).compile(mode="minimal")
        compile_out = compiled.baresexp
        parse_baresexp(compile_out)
    except Exception as e:
        compile_out = f"Error: {e}"

    def check_missing(output: str) -> list[str]:
        out_words = set(re.split(r"[\s\-()_,.;:!?\"']+", output.lower()))
        missing = []
        for k in keep:
            kl = k.lower()
            if kl in out_words:
                continue
            if any(w.startswith(kl[:max(4, len(kl) - 3)]) for w in out_words):
                continue
            missing.append(kl)
        return missing

    return json.dumps({
        "index": idx,
        "text": text,
        "keep": keep,
        "reduce_output": reduce_out,
        "reduce_missing": check_missing(reduce_out),
        "compile_output": compile_out,
        "compile_missing": check_missing(compile_out),
    }, ensure_ascii=False)


def selftest() -> bool:
    result = json.loads(main({"index": 0}))
    return "text" in result and "reduce_output" in result


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(0 if selftest() else 1)
    print(main(json.loads(sys.stdin.read() or "{}")))
