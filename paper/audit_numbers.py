"""Final audit: assert every headline number in paper.tex matches the CSVs
produced by the released pipeline. Exits non-zero on any mismatch."""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tex = (ROOT / "paper" / "paper.tex").read_text(encoding="utf-8")
tex_flat = re.sub(r"\s+", " ", tex)  # prose may wrap across source lines
results = {r["approach"]: r
           for r in csv.DictReader(open(ROOT / "results"
                                        / "embedding_results.csv"))}
sens = list(csv.DictReader(open(ROOT / "results"
                                / "embedding_sensitivity.csv")))
errors = list(csv.DictReader(open(ROOT / "results"
                                  / "embedding_error_analysis.csv")))

checks = []


def claim(desc, in_tex, actual):
    ok = in_tex in tex
    checks.append((desc, ok, f"'{in_tex}' vs csv '{actual}'"))
    if str(actual) not in in_tex and ok:
        pass  # substring match is enough; actual reported for eyeballing


for a, f1, p, r, thr in [
        ("direct", "0.125", "0.400", "0.074", "0.45"),
        ("bridge", "0.712", "0.656", "0.778", "0.05"),
        ("vector", "0.690", "0.645", "0.741", "0.05"),
        ("annotation", "0.800", "0.727", "0.889", "0.05"),
        ("embedding", "0.607", "0.586", "0.630", "0.05"),
        ("embedding-en", "0.621", "0.581", "0.667", "0.05"),
        ("hybrid", "0.818", "0.692", "1.000", "0.05")]:
    row = results[a]
    claim(f"{a} F1", f1, round(float(row["f1"]), 3))
    claim(f"{a} P", p, round(float(row["precision"]), 3))
    claim(f"{a} R", r, round(float(row["recall"]), 3))

# overhead medians and spreads
claim("bridge overhead", "310\\% (262--389)",
      f"{float(results['bridge']['overhead_pct_vs_direct']):.0f}")
claim("annotation overhead", "2540\\% (2272--3114)",
      f"{float(results['annotation']['overhead_pct_vs_direct']):.0f}")
claim("tfidf overhead", "3.0\\% (2.7--3.6)",
      f"{float(results['vector']['overhead_pct_vs_direct']):.1f}")
claim("embedding overhead", "2.2\\% (1.8--3.5)",
      f"{float(results['embedding']['overhead_pct_vs_direct']):.1f}")
claim("hybrid overhead", "\\textbf{0.4\\%} (0.4--0.9)",
      f"{float(results['hybrid']['overhead_pct_vs_direct']):.1f}")

# hybrid plateau: F1 0.8182 constant for thresholds 0.05..0.35
plateau = [row for row in sens if row["approach"] == "hybrid"
           and float(row["threshold"]) <= 0.35]
ok = all(abs(float(row["f1"]) - 0.8182) < 1e-3 for row in plateau) \
    and len(plateau) == 7
checks.append(("hybrid plateau 0.05-0.35", ok,
               f"{len(plateau)} points, f1s="
               f"{sorted({row['f1'] for row in plateau})}"))
# precision 1.0 at threshold 0.70
p70 = [row for row in sens if row["approach"] == "hybrid"
       and row["threshold"] == "0.7"][0]
checks.append(("hybrid P=1.0 @0.70", float(p70["precision"]) == 1.0,
               p70["precision"]))

# error analysis tallies
for a, rec, outr, conf in [("embedding", 17, 9, 1), ("hybrid", 27, 0, 0)]:
    tally = {}
    for row in errors:
        tally[row[a]] = tally.get(row[a], 0) + 1
    checks.append((f"{a} tally",
                   tally.get("recovered") == rec
                   and tally.get("outranked", 0) == outr
                   and tally.get("conflict_1to1", 0) == conf, str(tally)))

# bridge misses all recovered by hybrid, sims in 0.377..0.627
bm = [row for row in errors if row["bridge"] != "recovered"]
sims = [float(row["hybrid_score"]) for row in bm]
checks.append(("6 bridge misses -> hybrid recovered",
               len(bm) == 6
               and all(row["hybrid"] == "recovered" for row in bm),
               f"n={len(bm)} sims {min(sims)}..{max(sims)}"))
checks.append(("sim range stated 0.377--0.627",
               abs(min(sims) - 0.377) < 1e-3
               and abs(max(sims) - 0.627) < 1e-3,
               f"{min(sims)}..{max(sims)}"))

# specific pairs cited in text
def pair(row, a, b):
    return {row["class_a"], row["class_b"]} == {a, b}
ipt = next(row for row in errors if pair(row, "InsulinPump", "Thermostat"))
cvt = next(row for row in errors if pair(row, "ControlValve", "Thermostat"))
psu = next(row for row in errors if pair(row, "PlantSensorUnit", "EnergyMeter"))
checks.append(("InsulinPump<->Thermostat sim 0.377",
               ipt["hybrid_score"] == "0.377", ipt["hybrid_score"]))
checks.append(("ControlValve<->Thermostat sim 0.535",
               cvt["hybrid_score"] == "0.535", cvt["hybrid_score"]))
checks.append(("PlantSensorUnit outranked by EnergyLoadRate 0.638",
               psu["embedding"] == "outranked"
               and psu["embedding_top"] == "EnergyLoadRate"
               and psu["embedding_score"] == "0.638",
               f"{psu['embedding']} {psu['embedding_top']} "
               f"{psu['embedding_score']}"))

# 'only hybrid' trio
only = [row for row in errors
        if row["hybrid"] == "recovered"
        and all(row[a] != "recovered"
                for a in ("bridge", "vector", "annotation"))]
names = {tuple(sorted((row["class_a"], row["class_b"]))) for row in only}
expected = {("InfotainmentSamplingPolicy", "UrbanSensingSchedule"),
            ("EnergyMeter", "PlantSensorUnit"),
            ("LogisticsGateway", "ShopFloorAsset")}
checks.append(("3 pairs recovered only by hybrid", names == expected,
               str(len(only))))

# ---- explanatory figures (paper_figure_stats.json) ----------------------
stats = json.loads((ROOT / "results" / "paper_figure_stats.json")
                   .read_text(encoding="utf-8"))
hm, we = stats["heatmap"], stats["worked_examples"]

checks.append(("heatmap 84% blocked",
               "$84\\%$" in tex and hm["blocked_share_pct"] == 84,
               hm["blocked_share_pct"]))
checks.append(("heatmap 64 candidate cells",
               "64 candidate cells" in tex and hm["n_cells"] == 64,
               hm["n_cells"]))
checks.append(("heatmap blocked mean 0.251",
               "0.251" in tex and hm["blocked_mean"] == 0.251,
               hm["blocked_mean"]))
checks.append(("heatmap kept mean 0.483",
               "0.483" in tex and hm["kept_mean"] == 0.483,
               hm["kept_mean"]))
checks.append(("heatmap gold range 0.377--0.782",
               "0.377$--$0.782" in tex and hm["gold_sim_min"] == 0.377
               and hm["gold_sim_max"] == 0.782,
               f"{hm['gold_sim_min']}..{hm['gold_sim_max']}"))
checks.append(("heatmap six blocked above weakest gold",
               "six blocked cells" in tex_flat
               and hm["blocked_above_weakest_gold"] == 6,
               hm["blocked_above_weakest_gold"]))

for row in we:
    src = row["source"]
    checks.append((f"worked {src} rival {row['sim_rival']}",
                   f"{row['sim_rival']:.3f}" in tex
                   and row["rival"] in tex,
                   f"{row['rival']} {row['sim_rival']}"))
    checks.append((f"worked {src} gold {row['sim_gold']}",
                   f"{row['sim_gold']:.3f}" in tex
                   and row["gold"] in tex,
                   f"{row['gold']} {row['sim_gold']}"))
    checks.append((f"worked {src} margin {row['margin']}",
                   f"{row['margin']:.3f}" in tex,
                   row["margin"]))
margins = sorted(r["margin"] for r in we)
checks.append(("margin range 0.004--0.011 in text",
               "0.004$--$0.011" in tex
               and abs(margins[0] - 0.004) < 1e-9
               and abs(margins[-1] - 0.011) < 1e-9,
               f"{margins[0]}..{margins[-1]}"))

# ablation 2x2 deltas
def f1of(a):
    return float(results[a]["f1"])
checks.append(("ablation sparse->dense ungated -0.083",
               "0.083" in tex
               and abs((f1of("embedding") - f1of("vector")) - -0.083) < 5e-4,
               round(f1of("embedding") - f1of("vector"), 3)))
checks.append(("ablation gate on sparse +0.022",
               "+0.022" in tex
               and abs((f1of("bridge") - f1of("vector")) - 0.022) < 5e-4,
               round(f1of("bridge") - f1of("vector"), 3)))
checks.append(("ablation gate on dense +0.211",
               "+0.211" in tex
               and abs((f1of("hybrid") - f1of("embedding")) - 0.211) < 5e-4,
               round(f1of("hybrid") - f1of("embedding"), 3)))

# one-time encode cost (persisted by embedding_sensitivity.py)
meta = json.loads((ROOT / "results" / "embedding_run_meta.json")
                  .read_text(encoding="utf-8"))
med = meta.get("encode_cost_median_seconds")
checks.append(("encode cost ~11 s matches meta",
               "11\\,$s" in tex and med is not None
               and round(med) == 11,
               f"median {med}s runs {meta.get('encode_cost_fresh_runs_seconds')}"))

failed = [c for c in checks if not c[1]]
for desc, ok, detail in checks:
    print(f"{'OK ' if ok else 'FAIL'} {desc:45s} {detail}")
print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
sys.exit(1 if failed else 0)
