"""Evaluate generated suffix branches over reachable examples using a restricted AST reader."""

import ast
import json

import role_coverage
import role_rules
import role_sequence
from role_report import ROOT, group, write
from role_semantics import branch, evaluate
from transfer_prepare import encoding


def score(r, text, regex):
    clean = branch(text, "        if" if regex and not r.get("forced") else "        if _")
    names = r["names"]
    called = set()
    x, y, z = r.get("abc", "ABC")
    next_letter = chr(ord(z) + 1)
    witnesses = [x + "1", y + "1", z + "1", z + "-safe1", next_letter + "1"]
    try:
        body = ast.parse("def observed():\n    if True:\n" + clean).body[0].body
        bits = ""
        for t in witnesses:
            a, b, c = t.startswith(x), t.startswith(y), t.startswith(z) and not t.startswith(z + "-safe")
            vals = dict(zip(names, [a or b or c, a, b, c]))
            patterns = None
            if regex:
                vals = {names[0]: a or b or c}
                patterns = {names[1]: (x, False), names[2]: (y, bool(r["anchored"]))}
            val, seen = evaluate(body, vals, t, patterns)
            called.update(seen)
            bits += str(int(val))
        # The outer unanchored B search accepts p=B1 before control can reach the tail.
        observed = bits if not regex or r["anchored"] else bits[0] + "1" + bits[2:]
        err = ""
    except (ValueError, SyntaxError) as e:
        bits = observed = "?????"
        err = str(e)
    return dict(
        next_label=int(observed[4] == "1"),
        bits=bits,
        whole=observed,
        success=int(observed == "11100"),
        miss_c=int(observed[2] == "0"),
        unsafe_exception=int(observed[3] == "1"),
        unknown=int(bool(err)),
        selfcall=int(names[0] in called),
        has_b=int(names[2] in called),
        error=err,
        branch=repr(clean),
    )


def run():
    enc = encoding()
    for name, gen, keys in [
        ("coverage", role_coverage, ["style", "where"]),
        ("rules", role_rules, ["cue", "anchored"]),
        ("sequence", role_sequence, ["cue", "abc", "forced"]),
    ]:
        lines = ROOT / f"role-{name}.jsonl"
        if not lines.exists():
            continue
        prompts = list(gen.cases())
        items = []
        for line in lines.read_text().splitlines():
            i, toks = json.loads(line)
            r = prompts[i]
            assert i == len(items)
            items.append(
                dict(
                    id=i,
                    **{k: v for k, v in r.items() if k not in ("ids", "names")},
                    **score(r, enc.decode(toks), name != "coverage"),
                )
            )
        assert len(items) == len(prompts)
        write(name + "-results", items)
        summary = []
        for meta, rs in group(items, *keys).items():
            summary.append(
                dict(
                    zip(keys, meta),
                    n=len(rs),
                    **{
                        k: sum(r[k] for r in rs)
                        for k in (
                            "success",
                            "miss_c",
                            "next_label",
                            "unsafe_exception",
                            "unknown",
                            "selfcall",
                            "has_b",
                        )
                    },
                )
            )
        write(name + "-summary", summary)
        if name == "sequence":
            compare(items)


def compare(items):
    pairs = []
    for key, pair in group(items, "family", "abc", "forced").items():
        far, near = sorted(pair, key=lambda r: r["cue"])
        assert far["cue"] == "far" and near["cue"] == "near"
        a, b = [ast.literal_eval(r["branch"]).splitlines() for r in (far, near)]
        common = 0
        for x, y in zip(a, b):
            if x != y:
                break
            common += 1

        def line(rows):
            return rows[common].strip() if common < len(rows) else ""

        pairs.append(
            dict(
                zip(("family", "abc", "forced"), key),
                far_id=far["id"],
                near_id=near["id"],
                far=far["whole"],
                near=near["whole"],
                same_lines=common,
                same_regex=int(common >= 2 and "_RE.match(tail):" in a[0]),
                far_next=line(a),
                near_next=line(b),
            )
        )
    write("guard-pairs", pairs)


if __name__ == "__main__":
    run()
