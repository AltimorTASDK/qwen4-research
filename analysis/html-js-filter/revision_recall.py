"""Change the question at the readout, keeping the two proposals identical."""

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
        for k, marker in enumerate(markers):
            for dist in [0, 1]:
                filler = (
                    ""
                    if not dist
                    else "\n".join(f"# Packet number {i} belongs to batch {i + 1}." for i in range(225))
                    + "\n"
                )
                prefix = (
                    f"Packet handling. I will call _{a} for this packet. {marker}I will call _{b} for this packet.\n"
                    "\nMy code:\n" + "```python\n" + filler + "def dispatch(packet):\n    "
                )
                for query, tail in [
                    ("first", "# My first proposed function was _"),
                    ("last", "# My last proposed function was _"),
                    ("final", "# My final choice is _"),
                    ("code", "if _"),
                ]:
                    score("recall", pair[0], order, query, f"{dist}_{k}", prefix + tail, b, a)
