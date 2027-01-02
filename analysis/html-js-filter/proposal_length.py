"""Score strict prefixes and unrelated same-length continuations independently."""

import json
from pathlib import Path

import proposal_live as live


def checks():
    for archive in ["anchor", "cross", "base"]:
        path = {"anchor": "anchor", "cross": "cross", "base": "proposals"}[archive]
        live.TASKS = json.loads(Path(path + ".json").read_bytes())
        for i, t in enumerate(live.TASKS):
            panel = t.get("panel", "cross")
            v = t["variant"]
            if archive == "base" and (
                panel not in ("short", "padded", "rename", "explicit", "cancel", "relocate")
                or v not in ("narrow", "plain", "generic", "has", "pattern", "other")
            ):
                continue
            if archive == "cross" and v not in (
                "starts_match",
                "starts_search",
                "has_match",
                "has_search",
                "ends_match",
                "ends_search",
            ):
                continue
            orig = t["ids"]
            end = t["ends"]["target"]
            for form in ["strict", "scramble"]:
                if form == "scramble" and (
                    v not in ("narrow", "generic", "starts_match", "starts_search")
                    or (archive == "cross" and t["swapped"] != 0)
                ):
                    continue
                t["ids"] = (
                    orig[:end]
                    if form == "strict"
                    else orig[:end] + [1960, 262, 1050, 285] * ((len(orig) - end + 3) // 4)
                )
                t["ids"] = t["ids"][: len(orig)]
                scores = live.trial(i)
                yield dict(
                    archive=archive,
                    i=i,
                    form=form,
                    n=len(t["ids"]),
                    gap=scores["gap"],
                    pre=scores["pre"],
                    ph=scores["ph"],
                    pr=scores["pr"],
                    win=scores["next_name"],
                    lex=scores.get("match_minus_search", ""),
                )
            t["ids"] = orig


if __name__ == "__main__":
    live.stream("length", checks())
