"""Synthetic labels with one narrow rule and a broader recursive checker."""

from revision_synthetic import score

pairs = [("valid", "CODE"), ("check", "TAG"), ("accept", "ID"), ("good", "TOKEN")]
for j, (func, rule) in enumerate(pairs):
    narrow = f"if _{rule}_RE.match(item):"
    named = f"_{func}_label"
    a = "For the sublabel, check if it starts with a registered code."
    n = "For the sublabel, I need to run another check."
    b = "Simpler: apply the label validator to the sublabel."
    c = "More generally, accept when either the whole label or the sublabel passes validation."
    plans = {
        "old": a,
        "new": b + " " + c,
        "both": a + " " + b + " " + c,
        "neutral": n + " " + b + " " + c,
        "cancel": a + " Scratch that. " + b + " " + c,
        "named": a + f" Instead use {named} on the sublabel.",
        "recursive": a
        + f" Instead call {named} recursively on the sublabel, checking both codes and aliases.",
        "literal": a + f" Instead write if {named}(part): return True.",
        "reverse": b + " " + c + " " + a,
    }
    for dist in range(2):
        filler = (
            ""
            if not dist
            else "\n".join(f"# Allocation {i} is assigned to archive {i + 17}." for i in range(225))
            + "\n"
        )
        for near, condition in [
            ("method", narrow),
            ("reversed", f"if re.match(_{rule}_RE, item):"),
            ("absent", "if item in identifiers:"),
        ]:
            for plan, words in plans.items():
                prompt = (
                    f"Check catalog labels. {words}\n\nHere is the draft.\n\n"
                    + "```python\n"
                    + filler
                    + f"def {named}(item):\n    if not item:\n        return False\n    {condition}\n"
                    "        return True\n    if item in aliases:\n        return True\n"
                    '    if "/" in item:\n        part = item.partition("/")[2]\n        if _'
                )
                score("labels", j, dist, near, plan, prompt, func, rule)
