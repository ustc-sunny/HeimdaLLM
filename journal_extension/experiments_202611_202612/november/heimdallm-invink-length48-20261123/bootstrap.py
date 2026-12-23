"""Prepare a new experiment from the hash-pinned, completed repeat3 runner."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path("@RUNS@/heimdallm-invink-length48-20261123")
PARENT = ROOT.with_name("heimdallm-invink-repeat3-20261106")
PARENT_MANIFEST = "f5b1876fd0ff43a9a368da254b2a7be755ab6f90dd1dd85bca962f289c6389e0"
ARMS = ("PUBLIC_MATCH_T96", "PUBLIC_MATCH_T48", "DP_T96", "DP_T48")
TOKENS = dict(zip(ARMS, (96, 48, 96, 48)))
DP_ARMS = ARMS[2:]
SEEDS = (57, 58)


def digest(path):
    with path.open("rb") as handle:
        h = hashlib.sha256()
        for data in iter(lambda: handle.read(1048576), b""):
            h.update(data)
    return h.hexdigest()


def substitute(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one matching line for {before!r}")
    return source.replace(before, after)


def prepare():
    parent_manifest = PARENT / "FINAL_BACKUP_MANIFEST.json"
    assert digest(parent_manifest) == PARENT_MANIFEST
    pinned = json.loads(parent_manifest.read_text())["files"]
    paths = [
        "code/common.py", "code/generate.py", "code/mechanism.py", "code/pack.py", "code/pipeline.py",
        "code/run_fl.py", "code/commands.py", "code/runtime_policy.py",
        "code/CPU_TESTS.json", "code/PROCESS_GUARD_TESTS.json", "code/RUNTIME_POLICY_TESTS.json",
        "references/guided_seed57.command.txt", "references/DOWNSTREAM_SOURCE_GATE.json",
        "references/MODEL_HASH_REFERENCE.json", "GPU0_MAPPING_GATE.json", "PRIVACY_GATE.json",
        "ACTUAL_RELEASE_ACCOUNTING.json", "UPSTREAM_LICENSE",
    ]
    for name in paths:
        assert digest(PARENT / name) == pinned[name]["sha256"], name
    code = ROOT / "code"
    assert not code.exists()
    code.mkdir()
    (ROOT / "references").mkdir()
    for name in paths:
        if name.startswith(("code/", "references/")) or name in ("GPU0_MAPPING_GATE.json", "UPSTREAM_LICENSE"):
            shutil.copyfile(PARENT / name, ROOT / name)

    common = code / "common.py"
    source = common.read_text().replace(str(PARENT), str(ROOT)).replace("INVINK_REPEAT3", "INVINK_LENGTH48")
    source = source.replace("HEIMDALLM_INVINK_LENGTH48=20261106", "HEIMDALLM_INVINK_LENGTH48=20261123")
    source = source.replace("HEIMDALLM_INVINK_LENGTH48='20261106'", "HEIMDALLM_INVINK_LENGTH48='20261123'")
    config = {arm: {"condition": arm, "mode": "DP_E8" if arm in DP_ARMS else "PUBLIC",
                    "calibration_epsilon": 4.0, "generation_repetition": 1,
                    "sampling_seed": None if arm in DP_ARMS else 5817} for arm in ARMS}
    prior = next(line for line in source.splitlines() if line.startswith("ARTIFACT_CONFIGS="))
    source = substitute(source, prior, f"ARTIFACT_CONFIGS={config!r}\nTOKEN_CAPS={TOKENS!r}")
    common.write_text(source)

    generator = code / "generate.py"
    source = generator.read_text()
    source = substitute(source, "ARTIFACT_CONFIGS, PRIVATE_ARMS, guard", "ARTIFACT_CONFIGS, TOKEN_CAPS, PRIVATE_ARMS, guard")
    source = substitute(source, "calibration(epsilon=CALIBRATION_EPS[a.arm])",
                        "calibration(epsilon=CALIBRATION_EPS[a.arm], tokens=TOKEN_CAPS[a.arm])")
    source = substitute(source, "Only the seven frozen repetition artifacts are authorized", "Only the four frozen length arms are authorized")
    source = substitute(source, "check=guard(); root.mkdir(parents=True)",
                        "check=guard(); root.mkdir(parents=True)\n    if a.arm in DP_ARMS:\n        from report import record_accounting\n        record_accounting()")
    generator.write_text(source)

    pipeline = code / "pipeline.py"
    source = substitute(pipeline.read_text(), "'maximum_new_endpoints':14,'new_generation_artifacts':7,'reused_endpoints':16,",
                        "'maximum_new_endpoints':8,'new_generation_artifacts':4,'reused_endpoints':0,")
    source = substitute(source, "'historical_teardown_unobserved_endpoints':1", "'historical_teardown_unobserved_endpoints':0")
    pipeline.write_text(source)
    run_fl = code / "run_fl.py"
    source = substitute(run_fl.read_text(), "invink_REPEAT3_", "invink_LENGTH48_")
    source = substitute(source, "invisibleink_repeat3_independent_generation", "invisibleink_length48_fixed_epsilon")
    run_fl.write_text(source)
    shutil.copyfile(ROOT / "length_report.py", code / "report.py")

    sys.path.insert(0, str(code))
    import common as c
    assert c.ROOT == ROOT and c.ARMS == ARMS and c.DP_ARMS == DP_ARMS and c.PRIVATE_ARMS == DP_ARMS and c.SEEDS == SEEDS
    assert c.env()["HEIMDALLM_INVINK_LENGTH48"] == "20261123"
    gate = json.loads((ROOT / "references/DOWNSTREAM_SOURCE_GATE.json").read_text())
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=c.REPO, text=True).strip() == gate["base_commit"]
    for relative, expected in gate["sha256"].items():
        assert digest(c.REPO / relative) == expected, relative
    assert digest(c.DATA) == c.EXPECTED_DATA
    assert digest(c.PILOT / "cohort/fixed_partition.h5") == c.EXPECTED_PARTITION
    privacy = json.loads((PARENT / "PRIVACY_GATE.json").read_text())
    for client, expected in privacy["reference_file_hashes"].items():
        assert digest(c.PILOT / f"cohort/restricted/client_{client}.jsonl") == expected
    models = json.loads((ROOT / "references/MODEL_HASH_REFERENCE.json").read_text())
    for item in models["checks"]:
        assert digest(c.OLD / "models" / item["model"] / item["file"]) == item["sha256"], item
    from commands import audit_reference_commands
    c.write(ROOT / "COMMAND_AUDIT.json", audit_reference_commands(ROOT / "references"))
    for file in code.glob("*.py"):
        compile(file.read_text(), str(file), "exec")

    delta, epsilon = 1e-5, 4.0
    rho = (math.sqrt(math.log(1 / delta) + epsilon) - math.sqrt(math.log(1 / delta)))**2
    calibration = {arm: {"max_tokens": cap, "clip": 3 * math.sqrt(rho / (2 * cap)), "rho": rho}
                   for arm, cap in TOKENS.items()}
    previous = json.loads((PARENT / "ACTUAL_RELEASE_ACCOUNTING.json").read_text())
    cumulative = previous["rho_total_conservative"] + len(DP_ARMS) * rho
    c.write(ROOT / "SCOPE.json", {"active_new_arms": ARMS, "seeds": SEEDS, "rounds": 50, "records_per_arm": 64,
                                "epsilon_per_new_dp_artifact": epsilon, "delta": delta, "calibration": calibration,
                                "planned_joint_epsilon": cumulative + 2 * math.sqrt(cumulative * math.log(1 / delta)),
                                "contrast": "(DP_T48 - PUBLIC_MATCH_T48) - (DP_T96 - PUBLIC_MATCH_T96)",
                                "primary_metric": "final dev accuracy", "official_test": False,
                                "reference": "historical same-source REAL_MATCHED, 77.05%, contextual only"})
    shutil.copyfile(PARENT / "ACTUAL_RELEASE_ACCOUNTING.json", ROOT / "references/PRIOR_RELEASE_ACCOUNTING.json")
    privacy.update(new_dp_arms=list(DP_ARMS), changed_parameter="public token cap and re-calibrated clip/support")
    c.write(ROOT / "PRIVACY_GATE.json", privacy)
    c.write(ROOT / "RESOURCE_AUTHORIZATION.json", {"authorized": True, "physical_gpu": 0, "uuid": c.GPU})
    c.write(ROOT / "REVIEW_GATE.json", {"status": "pass", "parent_sha256": PARENT_MANIFEST,
                                       "source": {file.name: digest(file) for file in sorted(code.glob("*.py"))},
                                       "timestamp": time.time()})
    print((ROOT / "SCOPE.json").read_text())


def launch():
    import fcntl
    with (ROOT / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (ROOT / "LAUNCH.json").exists() and not (ROOT / "QUEUE_STATUS.json").exists()
        sys.path.insert(0, str(ROOT / "code"))
        import common as c
        gate = json.loads((ROOT / "REVIEW_GATE.json").read_text())
        assert gate["status"] == "pass"
        for name, expected in gate["source"].items():
            assert digest(ROOT / "code" / name) == expected, name
        with (ROOT / "launcher.log").open("x") as log:
            job = subprocess.Popen(["/usr/bin/python3", "-u", str(ROOT / "code/pipeline.py")], cwd=ROOT,
                                   env=c.env(), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        c.write(ROOT / "LAUNCH.json", {"pid": job.pid, "time": time.time()})
        print(job.pid)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "launch"])
    action = parser.parse_args().action
    assert Path(__file__).resolve().parent == ROOT
    (prepare if action == "prepare" else launch)()
