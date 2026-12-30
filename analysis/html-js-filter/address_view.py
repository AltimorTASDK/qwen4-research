"""Write a standalone plot from measured rows, without external libraries."""

import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent


def read(filename):
    with (root / filename).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def run():
    keys = [
        "base",
        "swap_pos",
        "swap_name",
        "swap_state",
        "swap_regex_pos",
        "swap_regex_state",
        "equal_pos",
    ]
    data = dict(
        att=[r for r in read("address-edits.csv") if r["edit"] in keys],
        heads=read("address-headwise.csv"),
        group=read("address-group.csv"),
        order=read("address-order.csv"),
        live=[r for r in read("address-live.csv") if r["variant"] == "base"],
        scan=read("transfer-summary.csv"),
    )
    script = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    page = (root / "address_view.template").read_text(encoding="utf8")
    (root / "address.html").write_text(page.replace("__MEASUREMENTS__", script), encoding="utf8")


if __name__ == "__main__":
    run()
