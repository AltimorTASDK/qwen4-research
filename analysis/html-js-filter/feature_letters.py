"""Profile value coordinates by initial, averaging repeated occurrences within token type."""

import re
import string
from collections import defaultdict

import torch

from readouts import TRACE, WORDS, save


def run():
    y = torch.load(".cache/feature-reads.pt", weights_only=True)
    # Exclude the selected names and their case variants, plus single letters.
    pos = defaultdict(list)
    for i in range(28000, len(TRACE.ids)):
        w = WORDS[TRACE.ids[i]]
        if w.strip().lower() in ("url", "sc"):
            continue
        if re.fullmatch(" ?[a-zA-Z]{2,}", w):
            pos[w].append(i)
    records = []
    means = {w: y[t].mean(0) for w, t in pos.items()}
    for prefix in ("", " "):
        for kind, patt in [("lower", "[a-z]{2,}"), ("upper", "[A-Z]{2,}"), ("title", "[A-Z][a-z]+")]:
            words = [w for w in means if re.fullmatch(prefix + patt, w)]
            for c in string.ascii_lowercase:
                terms = [w for w in words if w.strip().lower()[0] == c]
                if not terms:
                    continue
                features = torch.stack([means[w] for w in terms])
                for k, channel in [(3, 186), (4, 45)]:
                    x = features[:, k]
                    records.append(
                        dict(
                            space=int(bool(prefix)),
                            form=kind,
                            channel=channel,
                            initial=c,
                            n=len(terms),
                            mean=float(x.mean()),
                            median=float(x.median()),
                            std=float(x.std(unbiased=False)),
                            low=" ".join(terms[i].strip() for i in x.argsort()[:6].tolist()),
                        )
                    )
    save("feature-letters-in.csv", records)


if __name__ == "__main__":
    run()
