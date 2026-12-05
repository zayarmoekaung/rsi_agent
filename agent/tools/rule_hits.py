"""
name: rule_hits
description: Show which grammar rules fire on a text and what each one removes.
args: {"text": "string"}
"""
import json
import re
import sys
import os
from pathlib import Path


def main(args: dict) -> str:
    text = args.get("text", "")
    if not text:
        return json.dumps({"error": "text required"})
    target = os.environ.get("RSI_TARGET", "")
    if not target:
        return json.dumps({"error": "RSI_TARGET not set"})
    sys.path.insert(0, str(Path(target) / "python" / "src"))
    try:
        from baresexp.grammar.rules import default_grammar_rules
        from baresexp import reduce_natural_language
    except Exception as e:
        return json.dumps({"error": f"import failed: {e!r}"})

    results = []
    current = text
    for rule in default_grammar_rules:
        if not rule.enabled:
            continue
        try:
            matches = list(re.finditer(rule.pattern, current, re.IGNORECASE))
            if matches:
                removed = [m.group() for m in matches]
                if rule.action.value == "remove":
                    current = re.sub(rule.pattern, "", current, flags=re.IGNORECASE)
                elif rule.action.value == "replace" and rule.replacement:
                    current = re.sub(rule.pattern, rule.replacement, current, flags=re.IGNORECASE)
                elif rule.action.value == "normalize" and rule.replacement:
                    current = re.sub(rule.pattern, rule.replacement, current, flags=re.IGNORECASE)
                results.append({"rule": rule.id, "action": rule.action.value, "matches": len(matches), "removed": removed[:5]})
        except re.error:
            pass

    try:
        reduced = reduce_natural_language(text)
        full_output = reduced.simplified
    except Exception:
        full_output = "(reduce failed)"

    return json.dumps({"input": text, "reduce_output": full_output, "rules_fired": results})


def selftest() -> bool:
    result = json.loads(main({"text": "I would like you to summarize this"}))
    return "rules_fired" in result


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(0 if selftest() else 1)
    print(main(json.loads(sys.stdin.read() or "{}")))
