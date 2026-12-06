"""Recompute the published scorecard without questions, media or a GPU."""
import csv
from pathlib import Path

from frame_selection import slots


def main():
    path = Path(__file__).with_name("paired_correctness.csv")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        methods = reader.fieldnames[2:]
        rows = list(reader)
    expected = {
        "SB150": (150, [97, 98, 104, 99, 108, 103, 103, 111, 64, 112, 110, 112]),
        "short60": (60, [47, 50, 50, 51, 55, 57, 58, 58, 27, 51, 52, 53]),
        "current": (12, [9, 9, 8, 8, 10, 10, 10, 10, 5, 9, 11, 11]),
        "old": (6, [5, 5, 4, 3, 4, 3, 2, 2, 3, 6, 5, 5]),
    }
    assert len(rows) == 228 and len(methods) == 12
    for section, (size, totals) in expected.items():
        group = [r for r in rows if r["section"] == section]
        assert sorted(int(r["case"]) for r in group) == list(range(1, size + 1))
        assert all(r[m] in ("0", "1") for r in group for m in methods)
        assert [sum(int(r[m]) for r in group) for m in methods] == totals
        print(section, totals)
        for model in ("2b", "7b"):
            pairs = [(r[model + "_six"], r[model + "_span"]) for r in group]
            print(model, "six to span: gained", pairs.count(("0", "1")), "lost", pairs.count(("1", "0")))
    for count in range(600):
        choices = slots(count)
        assert len(choices["spread12"]) == min(count, 12)
        assert len(choices["spread8"]) == len(choices["recent8"]) == min(count, 8)
        assert set(choices["spread8"]).issubset(choices["spread12"])
        for indices in choices.values():
            assert sorted(set(indices)) == indices and all(0 <= i < count for i in indices)


if __name__ == "__main__":
    main()
