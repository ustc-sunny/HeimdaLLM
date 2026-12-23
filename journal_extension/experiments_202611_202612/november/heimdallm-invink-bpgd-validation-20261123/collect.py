"""Collect validated aggregate metrics from completed jobs, excluding caches and logs."""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


ROOT = Path(__file__).resolve().parent


def main():
    manifest_path = ROOT / "inputs.json"
    manifest = json.loads(manifest_path.read_text())
    input_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    states, arms = manifest["states"], manifest["arms"]
    files = []
    for index, state in enumerate(states):
        state_id = state["id"]
        directory = ROOT / "cpu_results" if index < 2 else ROOT / "shards" / state_id
        if index >= 2:
            done = json.loads((directory / "DONE.json").read_text())
            assert done == {"states": 1, "arms": len(arms), "input_sha256": input_hash}
        path = directory / f"{state_id}.json"
        report = json.loads(path.read_text())
        assert report["state"] == state and report["device"] == "cpu"
        assert set(report["measurements"]) == set(arms)
        files.append(path)
    length = ROOT / "public_length_audit.json"
    assert json.loads(length.read_text())["records"] == 384
    dest = ROOT / "aggregate"
    dest.mkdir(mode=0o700, exist_ok=False)
    for path in files + [length]:
        shutil.copy2(path, dest / path.name)
    (dest / "DONE.json").write_text(json.dumps({
        "states": len(states), "arms": len(arms), "input_sha256": input_hash,
    }) + "\n")
    with tarfile.open(ROOT / "aggregate.tar.gz", "x:gz") as archive:
        archive.add(dest, arcname="aggregate")
    print(hashlib.sha256((ROOT / "aggregate.tar.gz").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
