"""Score saved token prefixes and edits on a private SGLang /generate server.

Run on a machine with access to the supplied replay and private server.
A local tokenizer-compat/tokenizer.json (pinned NVIDIA revision) is needed.
"""

import json
import sys
from pathlib import Path


def prepare(group):
    from tokenizers import Tokenizer

    root = Path(__file__).resolve().parent
    trace = root.parents[1] / "transcripts/base/terminal-bench-4.1/html-js-filter"
    ids = json.loads((trace / "activations/input_ids.json").read_text())
    tok = Tokenizer.from_file(str(root / ".cache/tokenizer.json"))

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    def dec(a, b):
        return tok.decode(ids[a:b])

    A, B, C = dec(24743, 24760), dec(24760, 24785), dec(24785, 24810)
    assert enc(A + B + C) == ids[24743:24810]
    assert ids[27760:27768] == enc(" _SCHEME_RE.match(tail):")
    cases = []

    def add(name, edits=(), queries=None, generate=1):
        queries = queries or [
            (27738, 328, 35036),
            (27750, 1050, 20713),
            (27759, 696, 9495),
            (27760, 1050, 3423),
        ]
        edits = [[a, b, enc(s) if isinstance(s, str) else s] for a, b, s in edits]
        assert all(b <= queries[0][0] for a, b, _ in edits)
        cases.append([name, edits, queries, generate])

    def main(name, s):
        add(name, [(24743, 24810, s)])

    if group == "main":
        add("original")
        for name, s in [
            ("BC", B + C),
            ("AC", A + C),
            ("AB", A + B),
            ("A", A),
            ("B", B),
            ("C", C),
            ("none", ""),
        ]:
            main(name, s)
        add("no_L1290", [(24645, 24813, "")])
        add("replicate")
        main("explicit_cancel", A + B.replace(" Simpler:", " Discard that first approach. Instead:") + C)
        main("explicit_names", A + (B + C).replace("url_is_dangerous", "_url_dangerous"))
        main(
            "literal_call",
            A + B + " Let me generalize: check the tail with if _url_dangerous(tail): return True.",
        )
        main(
            "recursive",
            A
            + B
            + " Let me generalize: call _url_dangerous recursively on the tail, including the data: check.",
        )
        add(
            "local_reminder",
            [
                (
                    27758,
                    27758,
                    "        # Apply the full URL predicate to the tail, including the data: check.\n",
                )
            ],
            [(27759, 696, 9495), (27760, 1050, 3423)],
        )
    elif group == "matched":
        neutral = " I should also think through this particular issue more carefully before I make the next change."
        generic = ' Let me add: if "url=" in flat, handle the rest as well.'
        same = ' Let me add: if "url=" in flat, check rest with same function.'
        emptyB = " Simpler: keep this part of the code close to the other tests. I'll come back to this later if needed."
        emptyC = " Let me generalize: this should work with the rest of the file and handle all of these cases properly in the final implementation."
        specific = ' Let me generalize: test the part after "url=" with the full _url_dangerous function including data: check.'
        for i, end in enumerate([" Good.", " OK.", " That works.", " That sounds fine."]):
            for name, s in [
                ("original", A + B + C),
                ("neutral_A", neutral + B + C),
                ("generic_A", generic + B + C),
                ("same_A", same + B + C),
                ("no_B", A + emptyB + C),
                ("no_C", A + B + emptyC),
                ("no_BC", A + emptyB + emptyC),
                ("none", neutral + emptyB + emptyC),
                (
                    "cancel",
                    A
                    + B.replace(" Simpler:", " Ignore that:")
                    + C.replace(" Let me generalize:", " My final decision:"),
                ),
                (
                    "elaborate",
                    A
                    + B.replace(" Simpler:", " For example:")
                    + C.replace(" Let me generalize:", " In other words:"),
                ),
                ("order_BCA", B + C + A),
                ("specific", A + B + specific),
                ("exact_names", A + (B + C).replace("url_is_dangerous", "_url_dangerous")),
            ]:
                assert len(enc(s)) == 67, (name, len(enc(s)), s)
                add(f"{name}_{i}", [(24743, 24812, s + end)])
    elif group == "controls":
        for q, y, n, old, new in [
            (26940, 1497, enc("l")[0], (26205, 26219), (26359, 26378)),
            (27129, 3642, 44850, (26976, 27010), (27035, 27103)),
            (34030, 460, 413, (33434, 33478), (33769, 33805)),
        ]:
            for label, spans in [("both", []), ("new", [old]), ("old", [new]), ("neither", [old, new])]:
                add(str(q) + "_" + label, [(a, b, "") for a, b in spans], [(q, y, n)])
        add("34030_no_prior_branch", [(33176, 33191, "")], [(34030, 460, 413)])
    else:
        raise ValueError(group)
    return dict(tokens=ids[: 1 + max(c[2][-1][0] for c in cases)], cases=cases)


def score(data):
    import math

    import requests

    for name, edits, queries, generate in data["cases"]:
        tokens = data["tokens"][: queries[-1][0] + 1]
        for a, b, value in sorted(edits, reverse=True):
            tokens[a:b] = value
        offset = len(tokens) - queries[-1][0] - 1
        start = queries[0][0] + offset
        request = dict(
            input_ids=tokens,
            sampling_params=dict(temperature=0, max_new_tokens=generate),
            return_logprob=True,
            logprob_start_len=start,
            top_logprobs_num=3,
            token_ids_logprob=sorted({i for _, a, b in queries for i in (a, b)}),
        )
        r = requests.post("http://127.0.0.1:18243/generate", json=request, timeout=180)
        if not r.ok:
            raise RuntimeError(r.status_code, r.text[:400])
        answer = r.json()
        m = answer["meta_info"]
        actual = m["input_token_logprobs"]
        assert [x[1] for x in actual] == tokens[start:]
        for q, a, b in queries:
            j = q + offset + 1 - start
            last = j == len(actual)
            choices = m["output_token_ids_logprobs"][0] if last else m["input_token_ids_logprobs"][j]
            best = m["output_top_logprobs"][0] if last else m["input_top_logprobs"][j]
            p = {i: s for s, i, _ in choices}
            result = dict(
                name=name,
                q=q,
                plus=a,
                minus=b,
                gap=p[a] - p[b],
                p_plus=math.exp(p[a]),
                p_minus=math.exp(p[b]),
                best=best[0][1],
                offset=offset,
                cached=m["cached_tokens"],
                length=len(tokens),
                output=answer["output_ids"] if last else [],
            )
            print(json.dumps(result, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    score(prepare(sys.argv[1]))
