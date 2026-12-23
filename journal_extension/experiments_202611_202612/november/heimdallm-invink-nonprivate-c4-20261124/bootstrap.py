"""Run matched C4 non-private guidance on a spare A40 or alongside our own final endpoint."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path("@RUNS@/heimdallm-invink-nonprivate-c4-20261124")
PARENT = ROOT.with_name("heimdallm-invink-repeat3-20261106")
PEER = ROOT.with_name("heimdallm-invink-publicreal-gpu3-20261124")
PARENT_MANIFEST = "f5b1876fd0ff43a9a368da254b2a7be755ab6f90dd1dd85bca962f289c6389e0"
ORIGINAL_UUID = "@GPU0@"
UUIDS = {1: "@GPU1@", 3: "@GPU3@"}
ARMS = {f"NONPRIVATE_C4_R{r}": {"condition": "NONPRIVATE_C4", "mode": "NONPRIVATE",
                               "calibration_epsilon": 4.0, "generation_repetition": r,
                               "sampling_seed": 5702 + r} for r in (1, 2, 3)}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def replace_once(source, before, after):
    assert source.count(before) == 1, before
    return source.replace(before, after)


def gpu_selection():
    def rows(kind, fields):
        command = ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"]
        return [tuple(x.strip() for x in line.split(",")) for line in
                subprocess.check_output(command, text=True, timeout=15).splitlines()]
    devices = sorted(rows("gpu", "index,pci.bus_id,uuid,memory.free,utilization.gpu"), key=lambda x: x[1])
    applications = {uuid for uuid, _ in rows("compute-apps", "gpu_uuid,pid")}
    _, _, uuid, free, use = devices[1]
    index = 1 if uuid not in applications and int(free) >= 16000 and int(use) <= 20 else 3
    device = devices[index]
    assert int(device[0]) == index and device[2] == UUIDS[index], device
    return index, device


def copy_source(index):
    manifest = PARENT / "FINAL_BACKUP_MANIFEST.json"
    assert digest(manifest) == PARENT_MANIFEST
    parent = read(manifest)["files"]
    paths = [
        "code/common.py", "code/commands.py", "code/run_fl.py", "code/pipeline.py", "code/runtime_policy.py",
        "code/generate.py", "code/pack.py", "code/mechanism.py",
        "code/PROCESS_GUARD_TESTS.json", "code/RUNTIME_POLICY_TESTS.json", "UPSTREAM_LICENSE",
        "references/DOWNSTREAM_SOURCE_GATE.json", "references/MODEL_HASH_REFERENCE.json",
        "references/guided_seed57.command.txt", "generation_means.csv", "PRIVACY_GATE.json",
    ]
    for name in paths:
        assert digest(PARENT / name) == parent[name]["sha256"], name
    code = ROOT / "code"
    code.mkdir()
    (ROOT / "references").mkdir()
    for name in paths:
        if name != "PRIVACY_GATE.json":
            dest = "references/generation_means.csv" if name == "generation_means.csv" else name
            shutil.copyfile(PARENT / name, ROOT / dest)

    common = code / "common.py"
    source = common.read_text().replace(str(PARENT), str(ROOT)).replace(ORIGINAL_UUID, UUIDS[index])
    source = source.replace("GPU0", f"GPU{index}").replace("INVINK_REPEAT3", "INVINK_NONPRIVATE_C4")
    source = source.replace("INVINK_NONPRIVATE_C4=20261106", "INVINK_NONPRIVATE_C4=20261124")
    source = source.replace("INVINK_NONPRIVATE_C4='20261106'", "INVINK_NONPRIVATE_C4='20261124'")
    line = next(line for line in source.splitlines() if line.startswith("ARTIFACT_CONFIGS="))
    source = replace_once(source, line, f"ARTIFACT_CONFIGS={ARMS!r}")
    if index == 3:
        source = replace_once(source,
            "try:marked=MARKER.encode() in (proc_root/str(pid)/'environ').read_bytes()\n"
            "        except (FileNotFoundError,PermissionError):marked=False",
            "try:\n"
            "            entries=(proc_root/str(pid)/'environ').read_bytes().split(b'\\0')\n"
            "            marked=MARKER.encode() in entries\n"
            "            peer=b'HEIMDALLM_INVINK_PUBLICREAL_GPU3=20261124' in entries\n"
            "        except (FileNotFoundError,PermissionError):marked=peer=False")
        source = replace_once(source, "            return 'owned'\n        return 'foreign'",
            "            return 'owned'\n"
            "        if peer and after['uid']==os.getuid() and before['start_ticks']==after['start_ticks']:\n"
            "            return 'peer'\n"
            "        return 'foreign'")
        source = replace_once(source, "own=[];foreign=[];exited=[];processes=[]", "own=[];foreign=[];exited=[];peers=[];processes=[]")
        source = replace_once(source, "'gone':exited}", "'gone':exited,'peer':peers}")
        source = replace_once(source, "'processes':processes}", "'processes':processes,'peer_pids':peers}")
        source = replace_once(source, "if s['owned_pids'] or s['utilization']<=20:return s",
                              "if s['owned_pids'] or s['peer_pids'] or s['utilization']<=20:return s")
    common.write_text(source)

    runner = code / "run_fl.py"
    source = runner.read_text().replace("GPU0", f"GPU{index}")
    source = replace_once(source, "CUDA_VISIBLE_DEVICES='0'", f"CUDA_VISIBLE_DEVICES='{index}'")
    source = replace_once(source, "invink_REPEAT3_", "invink_NONPRIVATE_C4_")
    source = replace_once(source, "invisibleink_repeat3_independent_generation", "invisibleink_nonprivate_matched_c4")
    runner.write_text(source)

    pipeline = code / "pipeline.py"
    source = pipeline.read_text().replace("GPU0", f"GPU{index}")
    source = replace_once(source, "'maximum_new_endpoints':14,'new_generation_artifacts':7,'reused_endpoints':16,",
                                  "'maximum_new_endpoints':6,'new_generation_artifacts':3,'reused_endpoints':12,")
    source = replace_once(source, "'new_DP_releases':2,'historical_teardown_unobserved_endpoints':1",
                                  "'new_DP_releases':0,'historical_teardown_unobserved_endpoints':1")
    if index == 3:
        replacement = (
            "        try:\n"
            "            if seed is not None:\n"
            f"                peer=json.loads(Path({str(PEER)!r}, 'QUEUE_STATUS.json').read_text())\n"
            "                finished=peer['status'] in ('complete','blocked')\n"
            "                final_running=(peer['status']=='running' and peer.get('stage')=='train' and\n"
            "                               peer.get('arm')=='PUBLIC_REAL_R3' and peer.get('seed')==58 and\n"
            "                               len(peer.get('completed_steps',[]))==5 and\n"
            "                               (Path('/proc')/str(peer.get('child_pid'))).exists())\n"
            "                if not (finished or final_running):\n"
            "                    raise RuntimeError('Waiting for public-real final endpoint to start')\n"
            "            return guard()"
        )
        source = replace_once(source, "        try:return guard()", replacement)
    pipeline.write_text(source)
    policy = code / "runtime_policy.py"
    policy.write_text(policy.read_text().replace("GPU0", f"GPU{index}"))
    generator = code / "generate.py"
    generator.write_text(replace_once(generator.read_text(),
        "Only the seven frozen repetition artifacts are authorized", "Only the three matched non-private C4 artifacts are authorized"))
    shutil.copyfile(ROOT / "report_c4.py", code / "report.py")
    for item in code.glob("*.py"):
        compile(item.read_text(), str(item), "exec")


def prepare():
    index, device = gpu_selection()
    copy_source(index)
    sys.path.insert(0, str(ROOT / "code"))
    import common as c
    from commands import audit_reference_commands
    from report import main as report

    assert c.ROOT == ROOT and c.GPU == UUIDS[index] and c.PRIVATE_ARMS == tuple(ARMS) and not c.DP_ARMS
    gate = read(ROOT / "references/DOWNSTREAM_SOURCE_GATE.json")
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=c.REPO, text=True).strip() == gate["base_commit"]
    for name, expected in gate["sha256"].items():
        assert digest(c.REPO / name) == expected, name
    assert digest(c.DATA) == c.EXPECTED_DATA
    assert digest(c.PILOT / "cohort/fixed_partition.h5") == c.EXPECTED_PARTITION
    for client, expected in read(PARENT / "PRIVACY_GATE.json")["reference_file_hashes"].items():
        assert digest(c.PILOT / f"cohort/restricted/client_{client}.jsonl") == expected
    for row in read(ROOT / "references/MODEL_HASH_REFERENCE.json")["checks"]:
        assert digest(c.OLD / "models" / row["model"] / row["file"]) == row["sha256"], row
    c.write(ROOT / "COMMAND_AUDIT.json", audit_reference_commands(ROOT / "references"))
    c.write(ROOT / f"GPU{index}_MAPPING_GATE.json", {"status": "pass", "uuid": c.GPU, "physical_index": index,
            "numeric_index": index, "logical_index": 0, "ordering": "PCI_BUS_ID", "pci_bus_id": device[1]})
    c.write(ROOT / "SCOPE.json", {"active_new_arms": list(ARMS), "configuration": ARMS,
        "max_tokens": 96, "guide_records_per_arm": 64, "fl_seeds": [57, 58], "rounds": 50,
        "matched_decoding_support_calibration_epsilon": 4.0, "dp_enabled": False, "new_dp_releases": 0,
        "primary_metric": "final AG News development accuracy",
        "parallel_policy": "GPU1 if empty, else GPU3 with only confirmed own public-real job"})
    c.write(ROOT / "RESOURCE_AUTHORIZATION.json", {"authorized": True, "physical_gpu": index, "uuid": c.GPU,
        "allowed_peer": str(PEER) if index == 3 else None, "minimum_free_mib_at_admission": 16000})
    report()
    c.write(ROOT / "REVIEW_GATE.json", {"status": "pass",
        "sha256": {file.name: digest(file) for file in sorted((ROOT / "code").glob("*.py"))}})
    print("PREPARED", index, c.GPU, flush=True)


def launch():
    sys.path.insert(0, str(ROOT / "code"))
    import common as c
    with (ROOT / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gate = read(ROOT / "REVIEW_GATE.json")
        assert gate["status"] == "pass"
        assert all(digest(ROOT / "code" / name) == expected for name, expected in gate["sha256"].items())
        assert not (ROOT / "QUEUE_STATUS.json").exists() and not (ROOT / "LAUNCH.json").exists()
        with (ROOT / "launcher.log").open("x") as log:
            proc = subprocess.Popen(["/usr/bin/python3", "-u", "code/pipeline.py"], cwd=ROOT, env=c.env(),
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        c.write(ROOT / "LAUNCH.json", {"pid": proc.pid, "time": time.time(), "uuid": c.GPU})
        print("LAUNCHED", proc.pid, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "launch"])
    options = parser.parse_args()
    assert Path(__file__).resolve().parent == ROOT
    (prepare if options.action == "prepare" else launch)()
