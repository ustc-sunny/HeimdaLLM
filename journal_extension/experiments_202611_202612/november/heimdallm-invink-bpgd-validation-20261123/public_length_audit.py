"""Check shorter Qwen token caps on existing public-only AG News guidance."""
import json
import os
from pathlib import Path


ROOT = Path("@RUNS@")
OLD = Path("@ASSETS@")
MODEL = "textattack/distilbert-base-uncased-ag-news"
REVISION = "52ee64de95f38323f136c6f6b05e1af7c433417e"


def main():
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    qwen = AutoTokenizer.from_pretrained(str(OLD / "models/Qwen2.5-3B-Instruct"), local_files_only=True)
    options = {"revision": REVISION, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
    classifier = AutoModelForSequenceClassification.from_pretrained(MODEL, **options).eval()
    sources = {
        "pilot-20261103": ["PUBLIC"],
        "p2-replication-20261105": ["PUBLIC_MATCH_C4_R2", "PUBLIC_MATCH_C8_R2"],
        "repeat3-20261106": ["PUBLIC_MATCH_C4_R3", "PUBLIC_MATCH_C4_R4", "PUBLIC_MATCH_C8_R3"],
    }
    artifacts = {}
    for run, names in sources.items():
        for name in names:
            path = ROOT / f"heimdallm-invink-{run}" / "generation" / name / "synthetic.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            texts = [row["text"] for row in rows]
            labels = [int(row["label"]) - 1 for row in rows]
            assert len(labels) == 64 and all(labels.count(i) == 16 for i in range(4))
            ids = qwen(texts, add_special_tokens=False)["input_ids"]
            caps = {}
            for cap in [None, 64, 48, 32]:
                variants = [qwen.decode(seq[:cap], skip_special_tokens=True) if len(seq) > cap else text
                            for seq, text in zip(ids, texts)] if cap else texts
                predicted = []
                for offset in range(0, len(labels), 16):
                    batch = tokenizer(variants[offset:offset + 16], padding=True, truncation=True,
                                      max_length=64, return_tensors="pt")
                    with torch.inference_mode():
                        predicted.extend(classifier(**batch).logits.argmax(dim=-1).tolist())
                caps[str(cap or "original")] = {
                    "text_truncated": sum(len(seq) > cap for seq in ids) if cap else 0,
                    "correct_by_class": [sum(y == pred == i for y, pred in zip(labels, predicted)) for i in range(4)],
                }
            artifacts[name] = caps
    totals = {cap: {"text_truncated": sum(a[cap]["text_truncated"] for a in artifacts.values()),
                    "label_matches": sum(sum(a[cap]["correct_by_class"]) for a in artifacts.values())}
              for cap in ["original", "64", "48", "32"]}
    result = {"records": 64 * len(artifacts), "audit_model": MODEL, "revision": REVISION,
              "artifacts": artifacts, "totals": totals,
              "scope": "retokenized archived public text only; classifier proxy, not generation or FL evaluation"}
    with Path("public_length_audit.json").open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({"records": result["records"], "totals": totals}), flush=True)


if __name__ == "__main__":
    main()
