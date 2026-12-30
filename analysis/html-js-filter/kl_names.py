"""Audit the original ambiguous syntax even for token changes below the KL cutoff."""

import sys

import numpy as np

from kl_read import INPUT, INVENTORY, JOBS, STEP, windows
from kl_report import HERE, ROLES, roles, save
from transfer_prepare import BASE, encoding


def run():
    enc = encoding()
    sizes = np.array([len(enc.decode_single_token_bytes(i)) for i in range(248320)])
    rows = []
    current = None
    for group in range(0, len(JOBS), STEP):
        for j, m, x in windows(group):
            i = m["i"]
            if i != current:
                ids = np.load(INPUT / f"{i}.npy")
                tag = roles(ids)
                starts = np.cumsum(sizes[ids])
                task = INVENTORY[i]["task"]
                lines = np.flatnonzero(
                    np.frombuffer((BASE / task / "trajectory.txt").read_bytes(), dtype=np.uint8) == 10
                )
                shared = (ids == 696) & (np.r_[-1, ids[:-1]] == 413)
                current = i
            u = shared[m["first"] : m["stop"]]
            edit = (x[4] != x[5]) & ((x[4] == 1050) | (x[5] == 1050))
            for k in np.flatnonzero(edit | u | (np.abs(x[10]) >= 0.5)):
                t = int(m["first"] + k)

                def tok(z):
                    return repr(enc.decode([int(z)]))

                a = x[:, k]
                rows.append(
                    dict(
                        id=i,
                        task=task,
                        window=j,
                        t=t,
                        line=int(np.searchsorted(lines, starts[t]) + 1),
                        role=ROLES[tag[t]],
                        if_under=int(u[k]),
                        url_switch=int(edit[k]),
                        flip=int(a[4] != a[5]),
                        current=tok(ids[t]),
                        base=tok(a[4]),
                        edit=tok(a[5]),
                        recorded=tok(ids[t + 1]) if t + 1 < len(ids) else "",
                        forward=float(a[0]),
                        reverse=float(a[1]),
                        p_base=float(np.exp(a[6])),
                        p_edit=float(np.exp(a[7])),
                        gain=float(a[10]),
                        pre_base=tok(a[13]),
                        pre_edit=tok(a[14]),
                    )
                )
    rows.sort(key=lambda r: (r["id"], r["t"]))
    save(HERE, "names", rows)
    for r in rows:
        if r["if_under"] and r["flip"]:
            print(
                r["task"],
                r["line"],
                r["role"],
                r["base"],
                r["edit"],
                r["recorded"],
                round(max(r["forward"], r["reverse"]), 4),
            )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run()
