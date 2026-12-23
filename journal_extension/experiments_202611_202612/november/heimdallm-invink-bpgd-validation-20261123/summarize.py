"""Validate replay coverage and summarize across common states and artifacts."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys


def main():
    output = Path(sys.argv[1])
    manifest_path = Path(__file__).with_name("inputs.json")
    manifest = json.loads(manifest_path.read_text())
    done = json.loads((output / "DONE.json").read_text())
    assert done == {"states": len(manifest["states"]), "arms": len(manifest["arms"]),
                    "input_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
    metrics = ("bp_cosine", "rank1_energy", "relative_l2_error")
    rows = []
    for state in manifest["states"]:
        replay = json.loads((output / f"{state['id']}.json").read_text())
        assert replay["state"] == state and replay["reference"] == "REAL_MATCHED"
        assert set(replay["measurements"]) == set(manifest["arms"])
        assert math.isclose(replay["measurements"]["REAL_MATCHED"]["bp_cosine"], 1, abs_tol=1e-8)
        for name, reading in replay["measurements"].items():
            assert reading["records"] == 64 and math.isclose(reading["ggd_norm"], 1, abs_tol=1e-6)
            assert all(math.isfinite(reading[key]) for key in metrics)
            assert math.isclose(reading["rank1_energy"], reading["bp_cosine"] ** 2, abs_tol=1e-6)
            rows.append({"state": state["id"], "artifact": name, "condition": reading["condition"],
                         **{key: reading[key] for key in metrics}})

    artifacts, conditions = {}, {}
    for name, item in manifest["arms"].items():
        readings = [row for row in rows if row["artifact"] == name]
        artifacts[name] = {
            "condition": item["condition"], "development_accuracy": item.get("development_accuracy"),
            **{key: mean(row[key] for row in readings) for key in metrics},
        }
    for condition in sorted({artifact["condition"] for artifact in artifacts.values()}):
        selected = [item for item in artifacts.values() if item["condition"] == condition]
        conditions[condition] = {key: mean(artifact[key] for artifact in selected) for key in metrics}
    contrasts = {}
    for left, right in [
        ("NONPRIVATE_C8", "PUBLIC_C8"), ("DP_E4", "PUBLIC_C4"), ("DP_E8", "PUBLIC_C8"),
        ("DP_E8", "NONPRIVATE_C8"),
    ]:
        by_state = []
        for state in manifest["states"]:
            selected = [row for row in rows if row["state"] == state["id"]]
            by_state.append(mean(row["bp_cosine"] for row in selected if row["condition"] == left)
                            - mean(row["bp_cosine"] for row in selected if row["condition"] == right))
        contrasts[f"{left} vs {right}"] = {"mean_cosine": mean(by_state), "positive_states": sum(x > 0 for x in by_state),
                                           "by_state": by_state}
    summary = {"rows": len(rows), "artifacts": artifacts, "conditions": conditions, "contrasts": contrasts}
    with (output / "measurements.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
