"""Reverse the donor names while preserving call order, code roles and query suffix."""

from role_live import QSA, sample, stream, swap
from role_trace import pair


def bridge():
    for f in (2, 3):
        for m in sample(f):
            _, flip, order, role = m
            for tag in ["semantic", "binding"]:
                i, _ = pair(tag, m)
                for change, other in [
                    ("aligned", m),
                    ("rename", (f, 1 - flip, order, role)),
                    ("fresh", (5 - f, flip, order, role)),
                    ("reorder", (f, flip, 1 - order, role)),
                ]:
                    donors = pair(tag, other)
                    # Paired control keeps donor names/definition order fixed within each contrast.
                    for d, j in enumerate(donors):
                        for mode, ls, heads in [
                            ("q", QSA, None),
                            ("q", [27], [9]),
                            ("q", [39], [3]),
                            ("att", [27], [9]),
                            ("att", [39], [3]),
                            ("att", [23], [0]),
                            ("att", [23], [8]),
                        ]:
                            yield dict(
                                change=change,
                                side=d,
                                **swap(i, j, tag + "_bridge", mode, ls, heads=heads),
                            )


if __name__ == "__main__":
    stream("role-bridge.csv", bridge())
