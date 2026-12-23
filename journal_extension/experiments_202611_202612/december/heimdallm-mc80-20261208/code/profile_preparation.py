"""Summarize the archived 80-client payloads and profile decoding on public inputs."""

import argparse
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_bytes())


def archive_measurement(study, task, arm):
    folder = study / task / "guidance" / f"{arm}_r1"
    generated = read_json(folder / "generated.json")
    progress = read_json(folder / "progress.json")
    packed = read_json(folder / "packed.json")
    payload = (folder / "synthetic.jsonl").read_bytes()
    lines = payload.splitlines(keepends=True)
    digest = hashlib.sha256(payload).hexdigest()
    assert generated["sha256"] == digest and generated["support_budget"] == 4
    assert len(lines) == progress["records"] == progress["total"] == generated["records"] == 160
    assert all(set(json.loads(line)) == {"text", "label"} for line in lines)
    assert packed["data_sha256"] == hashlib.sha256((folder / "cloud_data.h5").read_bytes()).hexdigest()
    return dict(task=task, arm=arm, clients=80, records=160, elapsed_s=progress["elapsed_s"],
                payload_bytes=len(payload), payload_sha256=digest, guidance_sha256=packed["data_sha256"])


def profile_decoder(model_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # This probe uses a public string and a fixed continuation. It needs no client records.
    prompt_length, steps, streams = 128, 96, 4
    assert torch.cuda.device_count() == 1
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 2**30:
        raise RuntimeError("Less than 12 GiB free for the isolated decoder measurement")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    words = tokenizer.encode("The news report describes a public event. ", add_special_tokens=False)
    ids = (words * (prompt_length // len(words) + 1))[:prompt_length]
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to("cuda:0").eval()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(2):
            cache = [None] * streams
            inputs = [torch.tensor([ids], device="cuda:0") for _ in range(streams)]
            for _ in range(steps):
                for i in range(streams):
                    output = model(input_ids=inputs[i], past_key_values=cache[i], use_cache=True)
                    cache[i] = output.past_key_values
                    output.logits[0, -1].float().cpu().numpy().astype("float64")
                    del output
                inputs = [torch.tensor([[words[0]]], device="cuda:0") for _ in range(streams)]
            del cache, inputs
    torch.cuda.synchronize()
    return dict(device=torch.cuda.get_device_name(), dtype="bfloat16", attention="eager",
                prompt_tokens=prompt_length, steps=steps, sequential_streams=streams, records=2,
                max_allocated_bytes=torch.cuda.max_memory_allocated(), torch_version=str(torch.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    measurements = [archive_measurement(args.study, task, arm) for task in ("agnews", "sst_2")
                    for arm in ("DP4", "PUBLIC4")]
    weights = read_json(args.model / "model.safetensors.index.json")["metadata"]["total_size"]
    print(json.dumps(dict(archive=measurements, weight_bytes=weights, public_replay=profile_decoder(args.model)), indent=2))
