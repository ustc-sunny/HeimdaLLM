"""Compare frozen C4 generation-level averages, leaving DP release count unchanged."""
import csv
import json
from statistics import mean, stdev

from common import ARMS, ROOT, SEEDS, endpoint_complete, write


def summary(buffers):
    if not buffers:
        return None
    return {"buffers": len(buffers), "accuracy": mean(row["accuracy"] for row in buffers),
            "macro_f1": mean(row["macro_f1"] for row in buffers),
            "accuracy_sd_pp": 100 * stdev(row["accuracy"] for row in buffers) if len(buffers) >= 2 else None}


def main():
    existing = {"PUBLIC_C4": [], "DP_E4": []}
    with (ROOT / "references/generation_means.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["condition"] in existing:
                existing[row["condition"]].append({"accuracy": float(row["mean_accuracy"]),
                                                    "macro_f1": float(row["mean_macro_f1"])})
    assert all(len(values) == 3 for values in existing.values())
    comparisons = {key: summary(values) for key, values in existing.items()}
    by_buffer, complete = {}, []
    for arm in ARMS:
        results = {}
        for seed in SEEDS:
            run = ROOT / "runs" / arm / f"seed_{seed}"
            if endpoint_complete(run):
                end = json.loads((run / "metrics.json").read_text())["evaluations"][-1]
                results[seed] = {"accuracy": end["acc"], "macro_f1": end["macro_f1"]}
        by_buffer[arm] = results
        if len(results) == len(SEEDS):
            complete.append({key: mean(value[key] for value in results.values())
                             for key in ("accuracy", "macro_f1")})
    outcome = {"completed_training": sum(len(values) for values in by_buffer.values()),
               "expected_training": 6, "per_buffer_per_seed": by_buffer, "new_dp_releases": 0,
               "existing_comparisons": comparisons, "nonprivate_c4": summary(complete),
               "unit": "one generation buffer, averaged over the two training seeds"}
    if len(complete) == len(ARMS):
        no_dp = outcome["nonprivate_c4"]["accuracy"]
        outcome["nonprivate_minus_public_pp"] = 100 * (no_dp - comparisons["PUBLIC_C4"]["accuracy"])
        outcome["dp_minus_nonprivate_pp"] = 100 * (comparisons["DP_E4"]["accuracy"] - no_dp)
    write(ROOT / "NONPRIVATE_C4_RESULTS.json", outcome)
