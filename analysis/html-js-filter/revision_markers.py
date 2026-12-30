"""Balance both name orders. Hold the end of the decision fixed."""

from revision_synthetic import score

pairs = [("red", "blue"), ("left", "right"), ("alpha", "beta"), ("good", "ready")]
markers = [
    "",
    "Simpler: ",
    "Let me generalize: ",
    "Actually, instead: ",
    "Scratch that. Final decision: ",
    "Alternatively: ",
]
for pair in pairs:
    for order, (a, b) in enumerate([pair, pair[::-1]]):
        for dist in [0, 1]:
            filler = (
                ""
                if not dist
                else "\n".join(f"# Packet number {i} belongs to batch {i + 1}." for i in range(225))
                + "\n"
            )
            for prior in ["old", "neutral", "new"]:
                old = {
                    "old": f"I will call _{a} for this packet.",
                    "new": f"I will call _{b} for this packet.",
                    "neutral": "I need a function for this packet.",
                }[prior]
                for k, marker in enumerate(markers):
                    s = (
                        f"Packet handling. {old} {marker}I will call _{b} for this packet.\n\nMy code:\n"
                        + "```python\n"
                        + filler
                        + "def dispatch(packet):\n    if _"
                    )
                    score("markers", pair[0], order, prior, f"{dist}_{k}", s, b, a)
