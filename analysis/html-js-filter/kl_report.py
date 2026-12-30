"""Summarize all windows, assigning each score to the role of its predicted token."""

import csv
import json
import math
import sys
import zipfile
from collections import defaultdict

import numpy as np

from kl_read import DATA, HERE, INPUT, INVENTORY, JOBS, STEP, packed, windows
from transfer_prepare import BASE, encoding

ROLES = ["template", "system", "user", "reasoning", "answer", "end"]
THRESHOLD = 0.1
SEVERE = 1.0
QUANTILES = [0.5, 0.9, 0.99, 0.999, 0.9999]


def save(dest, name, rows):
    if not rows:
        return
    with (dest / ("kl-" + name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def roles(ids):
    # Target classification for a chat transcript. Exclude wrappers and role names.
    tags = np.zeros(len(ids), dtype=np.uint8)
    starts = np.flatnonzero(ids == 248045)
    ends = np.flatnonzero(ids == 248046)
    assert len(starts) == len(ends) and (starts < ends).all() and (ends[:-1] < starts[1:]).all()
    for s, e in zip(starts, ends):
        assert ids[s + 2] == 198
        code = {8678: 1, 846: 2, 74455: 4}[ids[s + 1]]
        a = s + 3
        if code == 4:
            assert ids[a] == 248068
            close = np.flatnonzero(ids[a + 1 : e] == 248069)
            boundary = int(a + 1 + close[0]) if len(close) else e
            tags[a + 1 : boundary] = 3
            a = boundary + 1
        tags[a:e] = code
    return np.r_[tags[1:], np.uint8(5)]


def avg(x):
    return float(np.mean(x, dtype=np.float64)) if len(x) else 0.0


def counts(a, actual):
    f, r, bl, el, bt, et, bm, em, bother, eother, g, ff, fr, fb, fe, fd = a
    s = np.maximum(f, r)
    stable = np.maximum(ff, fr) >= THRESHOLD
    flag = s >= THRESHOLD
    severe = s >= SEVERE
    flip = bt != et
    valid = actual >= 0
    win = flip & (et == actual)
    loss = flip & (bt == actual)
    # bp and ep are the probabilities of the same recorded token in each distribution.
    return dict(
        n=len(s),
        sum_fwd=f.sum(dtype=np.float64),
        sum_rev=r.sum(dtype=np.float64),
        fp32_fwd=ff.sum(dtype=np.float64),
        fp32_rev=fr.sum(dtype=np.float64),
        gt01=int((s >= 0.01).sum()),
        forward_only=int((flag & (r < THRESHOLD)).sum()),
        reverse_only=int((flag & (f < THRESHOLD)).sum()),
        both=int(((f >= THRESHOLD) & (r >= THRESHOLD)).sum()),
        flags=int(flag.sum()),
        severe=int(severe.sum()),
        fp32_flags=int(stable.sum()),
        stable=int((flag & stable).sum()),
        stable_severe=int((severe & (np.maximum(ff, fr) >= SEVERE)).sum()),
        flips=int(flip.sum()),
        fp32_flips=int((fb != fe).sum()),
        flag_flips=int((flag & flip).sum()),
        severe_flips=int((severe & flip).sum()),
        same_flip=int((flip & (fb == bt) & (fe == et)).sum()),
        small_flip=int((flip & (bm - bother <= 0.12501) & (em - eother <= 0.12501)).sum()),
        ties=int((flip & ((bm == bother) | (em == eother))).sum()),
        valid=int(valid.sum()),
        base_hits=int((bt == actual).sum()),
        edit_hits=int((et == actual).sum()),
        gains=int(win.sum()),
        losses=int(loss.sum()),
        flag_gains=int((flag & win).sum()),
        flag_losses=int((flag & loss).sum()),
        base_nll=-np.nansum(bl, dtype=np.float64),
        edit_nll=-np.nansum(el, dtype=np.float64),
        fp32_delta=np.nansum(fd, dtype=np.float64),
        flag_delta=np.nansum((bl - el)[flag], dtype=np.float64),
        high_base=int((flip & (bm > math.log(0.9))).sum()),
        high_edit=int((flip & (em > math.log(0.9))).sum()),
        url_in=int((flip & (et == 1050)).sum()),
        url_out=int((flip & (bt == 1050)).sum()),
        url_flag=int((flag & flip & (et == 1050)).sum()),
        url_change=int((flag & ((bt == 1050) | (et == 1050))).sum()),
        eot_flag=int((flag & ((bt == 248044) | (et == 248044))).sum()),
    )


def summary(label, sums):
    n = sums["n"]
    m = max(1, sums["valid"])

    def rate(key):
        return sums[key] / n

    return dict(
        group=label,
        positions=n,
        mean_fwd=rate("sum_fwd"),
        mean_rev=rate("sum_rev"),
        flags=sums["flags"],
        per_million=rate("flags") * 1e6,
        severe=sums["severe"],
        flips=sums["flips"],
        flip_pct=100 * rate("flips"),
        flag_flips=sums["flag_flips"],
        avg_base_nll=sums["base_nll"] / m,
        avg_edit_nll=sums["edit_nll"] / m,
        delta_nll=(sums["edit_nll"] - sums["base_nll"]) / m,
        base_agreement=sums["base_hits"] / m,
        edit_agreement=sums["edit_hits"] / m,
        avg_fp32_delta=sums["fp32_delta"] / m,
        mean_fp32_fwd=rate("fp32_fwd"),
        mean_fp32_rev=rate("fp32_rev"),
        **{k: v for k, v in sums.items() if k not in ("n", "flags", "severe", "flips", "flag_flips")},
    )


def combine(totals, key, row):
    for k, v in row.items():
        totals[key][k] += v


def quantiles(a):
    vs = np.quantile(a, QUANTILES)
    return dict(zip(("median", "p90", "p99", "p999", "p9999", "max"), [*vs, float(a.max())]))


def run(partial=False):
    dest = DATA / "preview" if partial else HERE
    dest.mkdir(exist_ok=True)
    enc = encoding()
    vocab = [enc.decode([j]) for j in range(248320)]
    sizes = np.array([len(enc.decode_single_token_bytes(j)) for j in range(248320)], dtype=np.int32)
    total = defaultdict(lambda: defaultdict(int))
    quant = defaultdict(list)
    events = []
    windows_out = []
    files = []
    chunks = defaultdict(list)
    fitted = 23

    def analyze(i):
        info = INVENTORY[i]
        ids = np.load(INPUT / f"{i}.npy")
        task = info["task"]
        assert len(ids) == int(info["tokens"])
        raw = (BASE / task / "trajectory.txt").read_bytes()
        assert enc.decode_bytes(ids.tolist()) == raw
        lines = np.flatnonzero(np.frombuffer(raw, dtype="u1") == 10)
        starts = np.r_[0, np.cumsum(sizes[ids], dtype=np.int64)]
        role = roles(ids)
        name = "fitted" if i == fitted else "other"
        actual = np.r_[ids[1:], np.int32(-1)]
        blocks = sorted(chunks.pop(i), key=lambda x: x[1]["first"])
        assert all(v[1]["stop"] == w[1]["first"] for v, w in zip(blocks, blocks[1:]))
        assert blocks[0][1]["first"] == 0
        end = blocks[-1][1]["stop"]
        assert end == len(ids) or partial
        a = np.concatenate([b[2] for b in blocks], axis=1)
        actual, role = actual[:end], role[:end]
        assert len(actual) == a.shape[1]
        s = np.maximum(a[0], a[1])
        flagged = s >= THRESHOLD
        flip = a[4] != a[5]
        mask = (role == 3) | (role == 4)
        all_stats = counts(a, actual)
        for j, meta, _ in blocks:
            windows_out.append(meta)
        for k in ("all", name):
            combine(total, k, all_stats)
            quant[k].append(s)
        for label, m in [
            ("assistant", mask),
            ("reasoning", role == 3),
            ("answer", role == 4),
            ("user", role == 2),
            ("system", role == 1),
            ("template", role == 0),
            ("end", role == 5),
            ("underscore", ids[:end] == 696),
            ("if_underscore", (ids[:end] == 696) & (np.r_[-1, ids[: end - 1]] == 413)),
            ("flags", flagged),
            ("severe", s >= SEVERE),
            ("flips", flip),
        ]:
            if not m.any():
                continue
            c = counts(a[:, m], actual[m])
            combine(total, label, c)
            combine(total, name + "_" + label, c)
            if label == "assistant":
                quant["assistant"].append(s[m])
                quant[name + "_assistant"].append(s[m])
        for lo, hi in zip(
            [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, np.inf]
        ):
            use = (np.abs(a[10]) >= lo) & (np.abs(a[10]) < hi)
            if use.any():
                combine(total, "abs_gain_" + str(lo), counts(a[:, use], actual[use]))
        best = int(s.argmax())
        pos = int(starts[best + 1])
        files.append(
            dict(
                id=i,
                task=task,
                **summary(name, all_stats),
                **quantiles(s),
                max_t=best,
                max_line=int(np.searchsorted(lines, pos) + 1),
                assistant=int(mask.sum()),
                assistant_flags=int((flagged & mask).sum()),
                assistant_severe=int(((s >= SEVERE) & mask).sum()),
                assistant_delta=avg((a[2] - a[3])[mask]),
            )
        )
        for j, meta, z in blocks:
            for tt in np.flatnonzero(np.maximum(z[0], z[1]) >= THRESHOLD):
                t = int(tt + meta["first"])
                target = int(actual[t])
                fwd, rev, bl, el, b, e, bm, em, balt, ealt, g, ff, fr, fb, fe, fd = map(float, a[:, t])

                def word(n):
                    return repr(vocab[int(n)]) if n >= 0 else ""

                x = int(starts[t + 1])
                line = int(np.searchsorted(lines, x) + 1)
                events.append(
                    dict(
                        id=i,
                        task=task,
                        window=j,
                        t=t,
                        line=line,
                        role=ROLES[role[t]],
                        max_kl=max(fwd, rev),
                        forward=fwd,
                        reverse=rev,
                        flip=int(b != e),
                        current=word(ids[t]),
                        recorded=word(target),
                        base=word(b),
                        edit=word(e),
                        p_base=math.exp(bm),
                        p_edit=math.exp(em),
                        base_p_edit=math.exp(balt),
                        edit_p_base=math.exp(ealt),
                        base_p_recorded=math.exp(bl) if target >= 0 else "",
                        edit_p_recorded=math.exp(el) if target >= 0 else "",
                        delta_nll=bl - el if target >= 0 else "",
                        gain=g,
                        fp32_fwd=ff,
                        fp32_rev=fr,
                        fp32_base=word(fb),
                        fp32_edit=word(fe),
                        context=t - meta["start"] + 1,
                        current_id=int(ids[t]),
                        base_id=int(b),
                        edit_id=int(e),
                        recorded_id=target,
                    )
                )

    n = 0
    for group in range(0, len(JOBS), STEP):
        if partial and not packed(group).exists():
            break
        for j, meta, a in windows(group):
            i = meta["i"]
            chunks[i].append((j, meta, a))
            n += len(a.T)
            if meta["stop"] == int(INVENTORY[i]["tokens"]):
                analyze(i)
    if partial:
        for i in list(chunks):
            analyze(i)
    else:
        assert not chunks and len(files) == len(INVENTORY) == 67 and len(windows_out) == len(JOBS)
        assert n == sum(int(r["tokens"]) for r in INVENTORY)
    assert total["all"]["n"] == n and total["all"]["flags"] == len(events)
    for k in ("n", "flips", "flags", "valid", "severe"):
        assert sum(total[t][k] for t in ROLES) == total["all"][k]
    with zipfile.ZipFile(packed(0)) as z:
        ctrl = json.loads(z.read("verify.json"))
        assert ctrl["null"]["max"] == 0
        (dest / "kl-controls.json").write_text(json.dumps(ctrl, indent=2) + "\n", encoding="utf8")
    files.sort(key=lambda r: r["id"])
    events.sort(key=lambda r: -r["max_kl"])
    save(dest, "windows", sorted(windows_out, key=lambda r: r["window"]))
    save(dest, "transcripts", files)
    save(dest, "summary", [summary(k, s) for k, s in total.items() if s["n"]])
    save(dest, "quantiles", [dict(group=k, **quantiles(np.concatenate(d))) for k, d in quant.items()])
    save(dest, "flags", events)
    print(dest, len(files), n, len(events), "flags")
    for r in events[:8]:
        print(
            r["task"],
            r["line"],
            r["t"],
            round(r["max_kl"], 4),
            r["current"],
            r["base"],
            r["edit"],
            r["recorded"],
        )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run("--partial" in sys.argv)
