"""Write aggregate outcomes and account for every started private artifact."""
import json
import math
from statistics import mean

from common import ARMS, DP_ARMS, ROOT, SEEDS, endpoint_complete, write


def record_accounting():
    scope = json.loads((ROOT / "SCOPE.json").read_text())
    prior = json.loads((ROOT / "references/PRIOR_RELEASE_ACCOUNTING.json").read_text())
    attempts = []
    for arm in DP_ARMS:
        path = ROOT / "generation" / arm
        if path.exists():
            meta = path / "manifest.json"
            complete = meta.exists() and json.loads(meta.read_text())["status"] == "complete"
            attempts.append({"arm": arm, "complete": bool(complete),
                             "rho_charged": scope["calibration"][arm]["rho"]})
    rho = prior["rho_total_conservative"] + sum(row["rho_charged"] for row in attempts)
    delta = scope["delta"]
    write(ROOT / "ACTUAL_RELEASE_ACCOUNTING.json", {"attempts": attempts, "rho_total_conservative": rho,
          "delta": delta, "epsilon_total_conservative": rho + 2 * math.sqrt(rho * math.log(1 / delta)),
          "scope": "joint bound for DP synthetic artifacts under the study's ideal accounting assumptions"})


def main():
    record_accounting()
    rows = {}
    for arm in ARMS:
        rows[arm] = {}
        for seed in SEEDS:
            path = ROOT / "runs" / arm / f"seed_{seed}"
            if endpoint_complete(path):
                metrics = json.loads((path / "metrics.json").read_text())
                last = metrics["evaluations"][-1]
                rows[arm][seed] = {"accuracy": last["acc"], "macro_f1": last["macro_f1"],
                                   "last_ten_accuracy": mean(x["acc"] for x in metrics["evaluations"][-10:])}
    complete = all(len(group) == len(SEEDS) for group in rows.values())
    result = {"training_complete": sum(map(len, rows.values())), "expected": len(ARMS)*len(SEEDS),
              "per_arm": rows, "status": "complete" if complete else "partial"}
    if complete:
        paired_pp = {seed: 100 * (rows["DP_T48"][seed]["accuracy"] - rows["PUBLIC_MATCH_T48"][seed]["accuracy"]
                                 - rows["DP_T96"][seed]["accuracy"] + rows["PUBLIC_MATCH_T96"][seed]["accuracy"])
                     for seed in SEEDS}
        result.update(paired_difference_in_differences_pp=paired_pp, mean_difference_in_differences_pp=mean(paired_pp.values()),
                      limitation="one generated artifact per arm; two training seeds reuse it")
    write(ROOT / "LENGTH_RESULTS.json", result)
