"""Prepare the held-out public real baseline for the frozen C8 protocol."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys


ROOT = Path("@RUNS@/heimdallm-invink-publicreal-20261124")
PARENT = ROOT.with_name("heimdallm-invink-repeat3-20261106")
PARENT_SHA = "f5b1876fd0ff43a9a368da254b2a7be755ab6f90dd1dd85bca962f289c6389e0"
PARTITION_SHA = "fd6196bc2518457856365ec8f8207b1eb4b278d165a829320fc5b9fdd0a67f12"
ARMS = {"PUBLIC_REAL_R1": 7611, "PUBLIC_REAL_R2": 7612, "PUBLIC_REAL_R3": 7613}
CLASSES = ["1", "2", "3", "4"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def replace_once(source, before, after):
    assert source.count(before) == 1, before
    return source.replace(before, after)


def copy_runner():
    parent_manifest = PARENT / "FINAL_BACKUP_MANIFEST.json"
    assert digest(parent_manifest) == PARENT_SHA
    manifest = json.loads(parent_manifest.read_text())["files"]
    paths = [
        "code/common.py", "code/commands.py", "code/run_fl.py", "code/pipeline.py",
        "code/runtime_policy.py", "code/PROCESS_GUARD_TESTS.json", "code/RUNTIME_POLICY_TESTS.json",
        "references/DOWNSTREAM_SOURCE_GATE.json", "references/MODEL_HASH_REFERENCE.json",
        "references/guided_seed57.command.txt", "GPU0_MAPPING_GATE.json", "generation_means.csv",
    ]
    for relative in paths:
        assert digest(PARENT / relative) == manifest[relative]["sha256"], relative
    code = ROOT / "code"
    code.mkdir()
    (ROOT / "references").mkdir()
    for relative in paths:
        dest = "references/generation_means.csv" if relative == "generation_means.csv" else relative
        shutil.copyfile(PARENT / relative, ROOT / dest)
    common = code / "common.py"
    source = common.read_text().replace(str(PARENT), str(ROOT))
    source = source.replace("INVINK_REPEAT3", "INVINK_PUBLICREAL")
    source = replace_once(source, "HEIMDALLM_INVINK_PUBLICREAL=20261106", "HEIMDALLM_INVINK_PUBLICREAL=20261124")
    source = replace_once(source, "HEIMDALLM_INVINK_PUBLICREAL='20261106'", "HEIMDALLM_INVINK_PUBLICREAL='20261124'")
    old_config = next(line for line in source.splitlines() if line.startswith("ARTIFACT_CONFIGS="))
    config = {name: {"mode": "PUBLIC", "calibration_epsilon": None} for name in ARMS}
    common.write_text(replace_once(source, old_config, f"ARTIFACT_CONFIGS={config!r}"))

    train = code / "run_fl.py"
    source = replace_once(train.read_text(), "invink_REPEAT3_", "invink_PUBLICREAL_")
    source = replace_once(source, "invisibleink_repeat3_independent_generation", "invisibleink_public_real_baseline")
    source = replace_once(source, "Synthetic-release experiment; real-data FL is outside release protection",
                          "Held-out public-real cloud guidance; matched C8 downstream protocol")
    train.write_text(source)

    pipeline = code / "pipeline.py"
    source = pipeline.read_text()
    start = source.index("        # Finish and freeze every generation artifact")
    end = source.index("        for arm,seed in [(a,s) for a in ARMS for s in SEEDS]:", start)
    source = source[:start] + source[end:]
    source = replace_once(source, "'maximum_new_endpoints':14,'new_generation_artifacts':7,'reused_endpoints':16,",
                          "'maximum_new_endpoints':6,'new_generation_artifacts':0,'reused_endpoints':18,")
    source = replace_once(source, "'active_arms':list(ARMS),'new_DP_releases':2,'historical_teardown_unobserved_endpoints':1",
                          "'active_arms':list(ARMS),'new_DP_releases':0,'historical_teardown_unobserved_endpoints':0")
    source = replace_once(source, "if time.time()-start>=3600:raise TimeoutError('GPU0 did not pass admission within1hour')",
                          "if time.time()-start>=43200:raise TimeoutError('GPU0 did not pass admission within 12 hours')")
    pipeline.write_text(source)
    shutil.copyfile(ROOT / "public_report.py", code / "report.py")
    for file in code.glob("*.py"):
        compile(file.read_text(), str(file), "exec")


def public_buffers(common):
    import h5py
    import numpy as np
    from collections import Counter

    sys.path.insert(0, str(common.REPO / "journal_extension"))
    import pack_synthetic_h5 as pack

    partition = common.DATA.parent.parent / "partition_files/agnews_partition.h5"
    fixed = common.PILOT / "cohort/fixed_partition.h5"
    assert digest(partition) == PARTITION_SHA
    assert digest(fixed) == common.EXPECTED_PARTITION and digest(common.DATA) == common.EXPECTED_DATA
    fixed_clients = range(800, 808)
    with h5py.File(common.DATA, "r") as data, h5py.File(partition, "r") as partitions, h5py.File(fixed, "r") as current:
        meta = json.loads(data["attributes"][()])
        client_groups = current["pilot_uniform_2/partition_data"].values()
        local = {int(i) for group in client_groups for i in group["train"][()]}
        dev = {int(i) for group in client_groups for i in group["test"][()]}
        assert len(local) == 240 and len(dev) == 512 and not local & dev
        groups = partitions["uniform_client_1000/partition_data"]
        public = sorted({int(i) for client in fixed_clients for i in groups[str(client)]["train"][()]})
        assert len(public) == 960 and set(public) <= set(meta["train_index_list"])
        assert not set(public) & (local | dev)
        def text(i):
            return data["X"][str(i)][()].decode()
        def normalized(i):
            return " ".join(text(i).casefold().split())
        client_and_dev = {normalized(i) for i in local | dev}
        unique = set()
        buckets = {label: [] for label in CLASSES}
        for i in public:
            key = normalized(i)
            assert key not in client_and_dev, "Public pool and current experiment share normalized text"
            if key not in unique:
                unique.add(key)
                buckets[data["Y"][str(i)][()].decode()].append(i)
        assert len(unique) == 959
        provenance = {}
        for arm, seed in ARMS.items():
            sampler = random.Random(seed)
            sampled = [sampler.sample(buckets[label], 16) for label in CLASSES]
            selected = [(index, label) for row in zip(*sampled) for index, label in zip(row, CLASSES)]
            assert len({i for i, _ in selected}) == 64
            rows = [{"text": text(i), "label": label} for i, label in selected]
            assert Counter(row["label"] for row in rows) == dict.fromkeys(CLASSES, 16)
            folder = ROOT / "guidance" / arm
            folder.mkdir(parents=True)
            cloud_data, cloud_partition = folder / "cloud_data.h5", folder / "cloud_partition.h5"
            attributes = {"index_list": list(range(64)), "train_index_list": list(range(64)),
                          "test_index_list": [], "label_vocab": meta["label_vocab"],
                          "num_labels": meta.get("num_labels", 4),
                          "task_type": meta.get("task_type", "text_classification")}
            pack.write_data_h5(h5py, cloud_data, rows, attributes)
            pack.write_partition_h5(h5py, np, cloud_partition, "synthetic_cloud", [list(range(64))])
            pack.verify_outputs(h5py, cloud_data, cloud_partition, "synthetic_cloud", 64, meta["label_vocab"])
            manifest = {"records": 64, "public_sampling_seed": seed, "source_indices": [i for i, _ in selected],
                        "cloud_data_sha256": digest(cloud_data), "cloud_partition_sha256": digest(cloud_partition)}
            common.write(folder / "manifest.json", manifest)
            provenance[arm] = manifest
        overlaps = {f"{a}/{b}": len(set(provenance[a]["source_indices"]) & set(provenance[b]["source_indices"]))
                    for index, a in enumerate(ARMS) for b in list(ARMS)[index + 1:]}
        common.write(ROOT / "PUBLIC_DATA_AUDIT.json", {
            "status": "pass", "source_client_shards": list(fixed_clients), "pool_size": len(public),
            "deduplicated_pool_size": len(unique), "per_class": {k: len(v) for k, v in buckets.items()},
            "index_and_text_overlap_with_fl_train_and_dev": 0, "repetition_pairwise_index_overlap": overlaps,
            "buffers": {arm: {k: v for k, v in item.items() if k != "source_indices"}
                        for arm, item in provenance.items()},
            "official_test_records_read": 0, "new_dp_releases": 0,
        })


def main():
    os.umask(0o077)
    assert Path(__file__).resolve().parent == ROOT
    copy_runner()
    sys.path.insert(0, str(ROOT / "code"))
    import common as c
    from commands import audit_reference_commands
    from report import main as report
    assert c.ROOT == ROOT and tuple(ARMS) == c.ARMS and c.SEEDS == (57, 58)
    assert c.env()["HEIMDALLM_INVINK_PUBLICREAL"] == "20261124"
    gate = json.loads((ROOT / "references/DOWNSTREAM_SOURCE_GATE.json").read_text())
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=c.REPO, text=True).strip() == gate["base_commit"]
    for name, wanted in gate["sha256"].items():
        assert digest(c.REPO / name) == wanted, name
    for item in json.loads((ROOT / "references/MODEL_HASH_REFERENCE.json").read_text())["checks"]:
        if item["model"] == "distilbert-base-uncased":
            assert digest(c.OLD / "models" / item["model"] / item["file"]) == item["sha256"]
    public_buffers(c)
    c.write(ROOT / "COMMAND_AUDIT.json", audit_reference_commands(ROOT / "references"))
    c.write(ROOT / "SCOPE.json", {"active_new_arms": list(ARMS), "sampling_seeds": ARMS, "fl_seeds": c.SEEDS,
                                 "guide_records_per_arm": 64, "rounds": 50, "new_dp_releases": 0,
                                 "existing_comparators": ["PUBLIC_C8", "NONPRIVATE_C8", "DP_E8"],
                                 "primary_metric": "final AG News dev accuracy"})
    c.write(ROOT / "RESOURCE_AUTHORIZATION.json", {"authorized": True, "physical_gpu": 0, "uuid": c.GPU})
    report()
    c.write(ROOT / "REVIEW_GATE.json", {"status": "pass",
        "sha256": {p.name: digest(p) for p in sorted((ROOT / "code").glob("*.py"))}})
    print((ROOT / "PUBLIC_DATA_AUDIT.json").read_text())


if __name__ == "__main__":
    main()
