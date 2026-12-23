"""Render the archived study files into a fresh workspace without launching jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


HERE = Path(__file__).resolve().parent


def safe_path(path):
    # The original MPI references are shell command lines and are parsed with shlex.
    value = str(Path(path).expanduser().resolve())
    if not re.fullmatch(r"/[A-Za-z0-9._/+:-]*", value):
        raise ValueError(f"Use an absolute path without spaces or shell characters: {value!r}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="New run directory")
    parser.add_argument("--resources", help="Model, data and training-environment root")
    parser.add_argument("--generator-python", help="Qwen generation interpreter")
    for index in (0, 1, 3):
        parser.add_argument(f"--gpu{index}-uuid", help=f"UUID for physical GPU {index} in the historical protocol")
    args = parser.parse_args()
    workspace = Path(safe_path(args.workspace))
    if workspace.exists():
        parser.error(f"Workspace already exists: {workspace}")
    resources = safe_path(args.resources or workspace / "resources")
    values = {"@RUNS@": str(workspace), "@ASSETS@": resources,
              "@GENPY@": safe_path(args.generator_python or Path(resources) / "envs/vllm/bin/python")}
    for index in (0, 1, 3):
        uuid = getattr(args, f"gpu{index}_uuid")
        if uuid and not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid):
            parser.error(f"Invalid GPU {index} UUID")
        values[f"@GPU{index}@"] = uuid or f"GPU-UNCONFIGURED-{index}"
    workspace.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workspace.parent) as temp:
        staged = Path(temp) / "rendered"
        for dirname in sorted(HERE.glob("heimdallm-invink-*")):
            for file in sorted(dirname.rglob("*")):
                if not file.is_file() or file.suffix not in {".py", ".json", ".txt"}:
                    continue
                text = file.read_text()
                for marker, value in values.items():
                    text = text.replace(marker, value)
                out = staged / file.relative_to(HERE)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text)
        # Only the MPI template's bytes changed with its paths. Model, checkpoint
        # and HDF5 content digests remain pinned to the original observations.
        manifest = staged / "heimdallm-invink-bpgd-validation-20261123/inputs.json"
        inputs = json.loads(manifest.read_text())
        command = staged / Path(inputs["command"]["path"]).relative_to(workspace)
        inputs["command"]["sha256"] = hashlib.sha256(command.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(inputs, indent=2) + "\n")
        os.rename(staged, workspace)
    print(workspace)


if __name__ == "__main__":
    main()
