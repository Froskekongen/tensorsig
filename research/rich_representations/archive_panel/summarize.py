"""Audit the saved decisions and reproduce summary comparisons from results.json."""

import json
from itertools import permutations
from math import comb, isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
FAMILIES = ("Position", "Excursion", "Envelope", "Orientation")


def audit(report):
    """Recheck the frozen assignments, counts, exact paired tests and Holm values."""
    records = report["datasets"]
    plan = (HERE / "PLAN.md").read_text()
    assert len(set(r["task"] for r in records)) == len(records) == 8
    assert report["seeds"] == list(range(4319, 4324))
    for r in records:
        methods = r["methods"]
        assert f"Dataset={r['task']}) | {r['pick']} |" in plan
        expected = {"Poly", "Core", "Level", "LevelPoly", *FAMILIES[:3]}
        if r["channels"] > 1:
            expected |= {"Orientation", "Symmetric"}
        expected |= {f"Mini{w}_{s}" for w in (420, 9996) for s in report["seeds"]}
        assert set(methods) == expected
        for name, row in methods.items():
            width = (
                252 if name == "Core" else 9996 if name.startswith("Mini9996") else 420
            )
            assert row["width"] == width
            assert row["accuracy"] == row["correct"] / r["test"]
            for key, ref in [("vs_poly", "Poly"), ("vs_pick", r["pick"])]:
                a, b = row[key]
                assert a - b == row["correct"] - methods[ref]["correct"]
                assert a <= row["correct"] and b <= r["test"] - row["correct"]
        a, b = methods[r["pick"]]["vs_poly"]
        tail = sum(comb(a + b, j) for j in range(min(a, b) + 1))
        assert isclose(r["paired_p"], min(1, 2 * tail / 2 ** (a + b)))
    ordered = sorted(records, key=lambda r: r["paired_p"])
    for i, row in enumerate(ordered):
        upper = max((8 - j) * r["paired_p"] for j, r in enumerate(ordered[: i + 1]))
        assert isclose(row["holm_p"], min(1, upper))


def scores(r):
    methods = r["methods"]
    s = {name: row["accuracy"] * 100 for name, row in methods.items()}
    for width in (420, 9996):
        key = f"Mini{width}"
        s[key] = mean(v for k, v in s.items() if k.startswith(key + "_"))
    s["Pick"] = s[r["pick"]]
    s["Others"] = mean(s[k] for k in FAMILIES if k in s and k != r["pick"])
    s["Best"] = max(s[k] for k in FAMILIES if k in s)
    return s


def summary(records):
    rows = [scores(r) for r in records]
    keys = [
        "Poly",
        "Core",
        "Level",
        "LevelPoly",
        *FAMILIES,
        "Symmetric",
        "Pick",
        "Others",
        "Mini420",
        "Mini9996",
        "Best",
    ]
    print("Task", *keys)
    for r, s in zip(records, rows, strict=True):
        print(r["task"], *(f"{s[k]:.2f}" if k in s else "-" for k in keys))
        print("  pick vs Poly", r["methods"][r["pick"]]["vs_poly"], "Holm", r["holm_p"])
        for base in ("Mini420", "Mini9996"):
            values = [v for k, v in s.items() if k.startswith(base + "_")]
            print(" ", base, round(min(values), 2), round(max(values), 2))
    for archive in ("UCR", "UEA", "All"):
        group = [r for r in records if archive == "All" or r["archive"] == archive]
        subset = [scores(r) for r in group]
        print(
            archive,
            *(
                f"{mean(s[k] for s in subset):.3f}"
                if all(k in s for s in subset)
                else "-"
                for k in keys
            ),
        )
        if archive != "All":
            # Post hoc descriptive control. Preserve allocation counts per archive.
            assignments = set(permutations(r["pick"] for r in group))
            means = [
                mean(s[k] for s, k in zip(subset, a, strict=True)) for a in assignments
            ]
            print(
                "  Reassignments",
                sorted(round(x, 4) for x in means),
                "mean",
                mean(means),
            )
    for k in ("Poly", "Core", "Level", "LevelPoly", "Others", "Mini420", "Mini9996"):
        print(
            "Pick vs",
            k,
            "W/T/L",
            *(
                sum(int(s["Pick"] > s[k]) - int(s["Pick"] < s[k]) == j for s in rows)
                for j in (1, 0, -1)
            ),
        )
    print(
        "Unique wins",
        sum(
            all(s["Pick"] > s[k] for k in FAMILIES if k in s and k != r["pick"])
            for r, s in zip(records, rows, strict=True)
        ),
    )
    by_name = {r["task"]: scores(r) for r in records}
    for k in ("Poly", "Excursion"):
        diffs = [
            by_name[name]["Position"] - by_name[name][k] for name in ("BME", "UMD")
        ]
        print("Position vs", k, "BME minus UMD", diffs[0] - diffs[1])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    report = json.loads((HERE / "results.json").read_text())
    audit(report)
    summary(report["datasets"])
