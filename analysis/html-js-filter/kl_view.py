"""Build an offline browser for flagged distributions without embedding transcript text."""

import csv
import json
import sys

from kl_read import DATA, HERE


def generate(partial):
    src = DATA / "preview" if partial else HERE

    def read(name):
        with (src / ("kl-" + name + ".csv")).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    def pick(r, cols):
        return [float(r[k]) if r[k] else None for k in cols.split()]

    names = {r["id"]: r["task"] for r in read("transcripts")}
    reruns = {}
    if (src / "kl-stability.csv").exists():
        for r in read("stability"):
            reruns[r["id"] + "/" + r["t"]] = pick(r, "rerun_fwd rerun_rev same_top")
        for r in read("repeats"):
            key = r["id"] + "/" + r["t"]
            if key in reruns:
                reruns[key].extend(pick(r, "retest_fwd retest_rev"))
    flags = []
    for r in read("flags"):
        fields = [int(r[k]) for k in ("id", "line", "t")]
        fields.extend([r[k] for k in "role current recorded base edit".split()])
        fields.extend(
            [
                round(v, 7) if v is not None else None
                for v in pick(
                    r,
                    "forward reverse p_base p_edit base_p_edit edit_p_base delta_nll fp32_fwd fp32_rev gain",
                )
            ]
        )
        fields.extend([r["fp32_base"], r["fp32_edit"], int(r["flip"])])
        flags.append(fields)
    raw = json.dumps(
        dict(names=names, reruns=reruns, flags=flags), ensure_ascii=False, separators=(",", ":")
    )
    html = (HERE / "kl_view.template").read_text(encoding="utf8")
    (src / "kl.html").write_text(html.replace("__DATA__", raw.replace("<", "\\u003c")), encoding="utf8")


if __name__ == "__main__":
    generate("--partial" in sys.argv)
