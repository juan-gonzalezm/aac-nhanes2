"""Rebuild the statin sensitivity analysis from aggregate results (standard library)."""
import csv
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "prognosis"
HTML = HERE.parent / "docs" / "simulador.html"


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scenario(row, uptake=.50, reduction=.12):
    if not (0 <= uptake <= 1 and 0 <= reduction <= 1):
        raise ValueError("Fractions must lie in [0,1]")
    factor = uptake * reduction
    out = dict(row, uptake=uptake, relative_reduction=reduction)
    for name in ("clinical", "image"):
        rate = row[name + "_hits"] / row["alerts"] * factor
        out[name + "_expected_per1000"] = row[name + "_hits"] * 1000 / row["n"] * factor
        out[name + "_p_at_least_one"] = -math.expm1(10 * row["percent"] * math.log1p(-rate)) if rate < 1 else 1.
    for field in ("delta", "lo", "hi"):
        out["expected_" + field + "_per1000"] = row[field] * factor or 0.
    return out


def inputs():
    counts = read(HERE / "selection.csv")
    screening = read(RESULTS / "screening.csv")
    intervals = read(RESULTS / "brr.csv")
    assert len(counts) == 12
    for ep in ("vascular_10y", "circulatory_10y"):
        for pct in range(5, 31, 5):
            def matches(r):
                return (r["cohort"] == "clinical_50_64" and r["endpoint"] == ep
                        and float(r["budget"]) == pct / 100)
            pair, = (r for r in counts if r["endpoint"] == ep and int(r["percent"]) == pct)
            d = {k: int(v) for k, v in pair.items() if k != "endpoint"}
            d["endpoint"] = ep
            assert d["hits_added"] + d["hits_in_both"] == d["image_hits"]
            assert d["hits_displaced"] + d["hits_in_both"] == d["clinical_hits"]
            assert d["hits_in_both"] <= d["shared"] <= d["alerts"]
            for model, arm in (("baseline", "clinical"), ("full_xray", "image")):
                rec, = (r for r in screening if matches(r) and r["model"] == model)
                d.update(n=int(rec["n"]), cases=int(rec["cases"]))
                assert d["n"] == 1911 and d["cases"] == (58 if ep == "vascular_10y" else 78)
                assert int(rec["alerts"]) == d["alerts"] == round(pct * d["n"] / 100)
                assert math.isclose(d[arm + "_hits"], float(rec["hits"]), abs_tol=1e-8)
            ci, = (r for r in intervals if matches(r) and r["model"] == "full_xray"
                   and r["reference"] == "baseline" and r["metric"] == "hits_per_1000")
            d.update({k: float(ci[k]) for k in ("delta", "lo", "hi")})
            assert math.isclose(d["delta"], (d["hits_added"] - d["hits_displaced"]) * 1000 / d["n"], abs_tol=1e-8)
            yield d


def main():
    data = list(inputs())
    rows = [scenario(d, u / 100) for d in data for u in (50, 0, 25, 75, 100)]
    with (HERE / "scenarios.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    html, n = re.subn(r'(<script id="data" type="application/json">).*?(</script>)',
                      lambda m: m[1] + json.dumps(data, ensure_ascii=False) + m[2],
                      HTML.read_text(encoding="utf-8"), flags=re.S)
    assert n == 1
    HTML.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
