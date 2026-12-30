"""Compare independent full prefills of windows containing the requested repeat cases."""

import zipfile
from collections import Counter

import numpy as np

from kl_checks import read
from kl_read import DATA, HERE, INVENTORY, windows
from kl_report import save


def run():
    ctrl = read("repeats")
    control = {(int(r["window"]), int(r["t"])): r for r in ctrl}
    flags = {(int(r["window"]), int(r["t"])): r for r in read("flags")}
    checks = []
    events = []
    with zipfile.ZipFile(DATA / "matched.npz") as archive:

        def load(key):
            with archive.open(key + ".npy") as f:
                return np.lib.format.read_array(f, allow_pickle=False)

        null = load("null-0")
        assert null.shape == (16, 196352) and not null[[0, 1, 11, 12]].any()
        assert (null[4] == null[5]).all()
        expected = sorted({c[0] for c in control})
        assert len(expected) == 21
        for j in expected:
            b = load(f"pair-{j}")
            _, job, a = next(windows(j, j + 1))
            assert a.shape == b.shape and np.isfinite(b[[0, 1, 11, 12]]).all()
            i = job["i"]
            x = a[:2].max(0)
            y = b[:2].max(0)
            u = x >= 0.1
            v = y >= 0.1
            switched = a[4] != a[5]
            same = (a[4] == b[4]) & (a[5] == b[5])
            checks.append(
                dict(
                    window=j,
                    id=i,
                    task=INVENTORY[i]["task"],
                    n=len(x),
                    mean_fwd=float(a[0].mean()),
                    rerun_fwd=float(b[0].mean()),
                    flags=int(u.sum()),
                    rerun_flags=int(v.sum()),
                    both=int((u & v).sum()),
                    flag_flip=int((u & switched).sum()),
                    both_same_flip=int((u & v & switched & same).sum()),
                    both_same_top=int((u & v & same).sum()),
                    base_changed=int((a[4] != b[4]).sum()),
                    edit_changed=int((a[5] != b[5]).sum()),
                    severe=int((x >= 1).sum()),
                    rerun_severe=int((y >= 1).sum()),
                    both_severe=int(((x >= 1) & (y >= 1)).sum()),
                )
            )
            for k in np.flatnonzero(u):
                t = int(job["first"] + k)
                r = flags[j, t]
                events.append(
                    dict(
                        id=i,
                        task=r["task"],
                        window=j,
                        t=t,
                        line=r["line"],
                        role=r["role"],
                        max_kl=float(x[k]),
                        rerun_max=float(y[k]),
                        rerun_fwd=float(b[0, k]),
                        rerun_rev=float(b[1, k]),
                        base_id=int(a[4, k]),
                        edit_id=int(a[5, k]),
                        new_base=int(b[4, k]),
                        new_edit=int(b[5, k]),
                        same_top=int(same[k]),
                        both=int(v[k]),
                        flip=int(switched[k]),
                    )
                )
            for (win, t), c in control.items():
                if win != j:
                    continue
                k = t - job["first"]
                c.update(
                    matched_max=float(y[k]),
                    matched_base=int(b[4, k]),
                    matched_edit=int(b[5, k]),
                    matched_p_base=float(np.exp(b[6, k])),
                    matched_p_edit=float(np.exp(b[7, k])),
                    matched_fwd=float(b[0, k]),
                    matched_rev=float(b[1, k]),
                )
    assert all("matched_max" in v for v in ctrl)
    save(HERE, "repeats", ctrl)
    save(HERE, "matched", checks)
    save(HERE, "stability", sorted(events, key=lambda v: -v["max_kl"]))
    sums = Counter()
    for r in checks:
        sums.update(
            {k: x for k, x in r.items() if k not in ("window", "task", "id", "mean_fwd", "rerun_fwd")}
        )
    print(sums)
    for r in ctrl:
        print(r["id"], r["t"], *[round(float(r[k]), 4) for k in ["max_kl", "retest_max", "matched_max"]])


if __name__ == "__main__":
    run()
