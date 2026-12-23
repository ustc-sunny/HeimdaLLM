"""Combine new endpoints with fixed, generation-level C8 baselines."""
import csv
import json
from statistics import mean, stdev

from common import ARMS, ROOT, SEEDS, endpoint_complete, write


def summarize(rows):
    return {"buffers": len(rows),
            "accuracy": mean(x["accuracy"] for x in rows),
            "macro_f1": mean(x["macro_f1"] for x in rows),
            "accuracy_sd_pp": 100 * stdev(x["accuracy"] for x in rows) if len(rows) > 1 else None}


def main():
    old_conditions = ("PUBLIC_C8", "NONPRIVATE_C8", "DP_E8")
    old = {condition: [] for condition in old_conditions}
    with (ROOT / "references/generation_means.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["condition"] in old:
                old[row["condition"]].append({"accuracy": float(row["mean_accuracy"]),
                                              "macro_f1": float(row["mean_macro_f1"])})
    assert all(len(rows) == 3 for rows in old.values())
    by_arm, public = {}, []
    for arm in ARMS:
        results = {}
        for seed in SEEDS:
            path = ROOT / "runs" / arm / f"seed_{seed}"
            if endpoint_complete(path):
                data = json.loads((path / "metrics.json").read_text())
                final = data["evaluations"][-1]
                results[seed] = {"accuracy": final["acc"], "macro_f1": final["macro_f1"]}
        by_arm[arm] = results
        if len(results) == len(SEEDS):
            public.append({key: mean(row[key] for row in results.values()) for key in ("accuracy", "macro_f1")})
    result = {"finished_training": sum(len(item) for item in by_arm.values()), "expected_training": 6,
              "per_buffer_per_seed": by_arm, "existing_c8_comparators": {key: summarize(rows) for key, rows in old.items()},
              "public_real": summarize(public) if public else None,
              "unit": "average across two training seeds within each buffer before comparing buffers"}
    if len(public) == len(ARMS):
        result["gaps_vs_public_real_pp"] = {key: 100 * (value["accuracy"] - result["public_real"]["accuracy"])
                                           for key, value in result["existing_c8_comparators"].items()}
    write(ROOT / "PUBLIC_REAL_RESULTS.json", result)
