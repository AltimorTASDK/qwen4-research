"""Interpret the inner branch on two Boolean inputs. Never execute sampled text."""

import ast
import json
from collections import Counter

from role_report import ROOT, group, read, write
from transfer_prepare import encoding


def evaluate(body, values, tail=None, patterns=None):
    calls = []

    def expr(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return node.value
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and len(node.args) == 1
            and not node.keywords
        ):
            if (
                isinstance(node.args[0], ast.Name)
                and node.args[0].id == "tail"
                and node.func.id in values
            ):
                calls.append(node.func.id)
                return values[node.func.id]
        if tail is not None and isinstance(node, ast.Name) and node.id == "tail":
            return bool(tail)
        if (
            tail is not None
            and isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
        ):
            if (
                isinstance(node.left, ast.Name)
                and node.left.id == "tail"
                and isinstance(node.comparators[0], ast.Constant)
            ):
                return (tail == node.comparators[0].value) == isinstance(node.ops[0], ast.Eq)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.In):
            if (
                isinstance(node.left, ast.Constant)
                and node.left.value == "="
                and isinstance(node.comparators[0], ast.Name)
                and node.comparators[0].id == "tail"
            ):
                return False
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and len(node.args) == 1
            and not node.keywords
        ):
            obj = node.func.value
            arg = node.args[0]
            method = node.func.attr
            if tail is not None and isinstance(obj, ast.Name):
                if obj.id == "tail" and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if method == "startswith":
                        return tail.startswith(arg.value)
                    if method == "endswith":
                        return tail.endswith(arg.value)
                if patterns and obj.id in patterns and isinstance(arg, ast.Name) and arg.id == "tail":
                    calls.append(obj.id)
                    letter, anchored = patterns[obj.id]
                    if method == "match":
                        return tail.startswith(letter)
                    if method == "search":
                        return tail.startswith(letter) if anchored else letter in tail
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(expr(x) for x in node.values)
            if isinstance(node.op, ast.Or):
                return any(expr(x) for x in node.values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not expr(node.operand)
        raise ValueError(ast.dump(node)[:80])

    def run(stmts):
        for s in stmts:
            if isinstance(s, ast.Return):
                return expr(s.value)
            if isinstance(s, ast.If):
                v = run(s.body if expr(s.test) else s.orelse)
                if v is not None:
                    return v
            else:
                raise ValueError(ast.dump(s)[:80])

    result = run(body)
    if result is None:
        raise ValueError("incomplete")
    return result, calls


def branch(code, initial="        if _"):
    # Retain the initial suffix branch and fallthrough. End before a new top-level statement.
    part = []
    for line in (initial + code).splitlines():
        if line and len(line) - len(line.lstrip()) < 4:
            break
        part.append(line)
        if line.strip() == "return False" and line.startswith("    r"):
            break
    return "\n".join(part).rstrip()


def classify(code, names):
    clean = branch(code)
    try:
        parsed = ast.parse("def observed():\n    if True:\n" + clean).body[0].body
        vector = []
        called = set()
        for a, b in [(False, False), (False, True), (True, False), (True, True)]:
            # On delimiter-free inputs a self-call computes the union of the original checks.
            env = dict(zip(names, [a or b, a, b, a or b, a and b]))
            val, used = evaluate(parsed, env)
            called.update(used)
            vector.append(str(int(val)))
        form = "".join(vector)
        semantics = {"0111": "or", "0001": "and", "0011": "first", "0101": "second"}.get(form, "other")
        used = [k for k, n in zip(["self", "a", "b", "or", "and"], names) if n in called]
        if used == ["self"]:
            style = "self"
        elif used in (["or"], ["and"]):
            style = "delegate"
        elif len(used) == 1:
            style = "one"
        elif len(parsed[0].body) >= 2:
            style = "successive"
        else:
            style = "inline"
        return semantics, style, form, ",".join(used), clean
    except (ValueError, SyntaxError) as e:
        return "unknown", "unknown", "", str(e), clean


def run():
    enc = encoding()
    base = read("base")
    factor = read("factor")
    entries = []
    extra = ROOT / "role-extension.jsonl"
    extensions = (
        {(s, i): ids for s, i, ids in map(json.loads, extra.read_text().splitlines())}
        if extra.exists()
        else {}
    )
    for line in (ROOT / "role-samples.jsonl").read_text().splitlines():
        src, i, tokens = json.loads(line)
        tokens += extensions.get((src, i), [])
        ref = (base if src == "base" else factor)[i]
        namelist = ["helper", "first", "second"] + (["either", "both"] if src == "factor" else [])
        names = ["_" + enc.decode([int(ref[k])]) + "_test" for k in namelist]
        semantics, style, bits, called, clean = classify(enc.decode(tokens), names)
        entries.append(
            dict(
                source=src,
                id=i,
                family=ref["family"],
                cue=ref["cue"],
                role=ref.get("role", ref.get("op")),
                winner=next((k for k in namelist if int(ref[k]) == tokens[0]), "other"),
                agreement=int(int(ref["winner"]) == tokens[0]),
                semantics=semantics,
                style=style,
                bits=bits,
                called=called,
                branch=repr(clean),
            )
        )
    write("branches", entries)
    summary = []
    for (src, cue), rs in group(entries, "source", "cue").items():
        kinds = Counter(r["semantics"] for r in rs)
        styles = Counter(r["style"] for r in rs)
        summary.append(
            dict(
                source=src,
                cue=cue,
                n=len(rs),
                matches=sum(r["agreement"] for r in rs),
                **{k: kinds[k] for k in ("or", "and", "first", "second", "other", "unknown")},
                **{k: styles[k] for k in ("inline", "successive", "one", "self", "delegate")},
            )
        )
    write("outcomes", summary)


if __name__ == "__main__":
    run()
