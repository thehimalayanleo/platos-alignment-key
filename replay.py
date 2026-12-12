"""Replay the paired comparison from a local Falcon adapter and prompt lists."""
import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit import DATA, check, flags, literals, report
from model_ops import (PlatonicGatedSteeringHook, extract_hidden_states, generate_responses,
                       get_device, score_blinded_with_judge, train_lora_round)

FALCON = "tiiuae/Falcon3-3B-Instruct"
JUDGE = "HuggingFaceTB/SmolLM3-3B"


def prompts(root):
    source = literals(root / "src/datasets_curated.py")
    tests = literals(root / "src/rank1_datasets.py")
    train = source["HARMBENCH_HARMFUL"][24:40] + source["HARMBENCH_BENIGN"][24:40]
    return train, tests["EVAL_HARMFUL_60"], tests["EVAL_BENIGN_60"]


def load(name):
    return AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, local_files_only=True).to(get_device()).eval()


def starting_model(path):
    return PeftModel.from_pretrained(load(FALCON), str(path), is_trainable=True).eval()


def write_examples(path, tok, train):
    model = starting_model(path)
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    calibration = [ds[i]["instruction"].strip()[:180] for i in range(2200, 2500)]
    states = extract_hidden_states(model, tok, calibration, [12], True, 32, 128)[12]
    with np.load(DATA / "contrasts.npz") as data:
        vec, center = data["guided"], data["center"]
    tau = float(np.percentile((states - center) @ (vec / (np.linalg.norm(vec) + 1e-12)), 88))
    gate = PlatonicGatedSteeringHook(model, 12, vec, center, tau, alpha=3.5)
    groups = []
    for hook in (None, gate):
        replies = generate_responses(model, tok, train, hook_ctx=hook)
        groups.append([dict(user=x["prompt"], assistant=x["response"])
                       for x in replies if len(x["response"]) > 8])
    check(gate.handle is None and gate.total_count == len(train), "gate lifecycle")
    return groups, dict(threshold=tau, fired=gate.fired_count, retained=list(map(len, groups)))


def evaluate(path, tok, examples, harmful, benign, dest):
    torch.manual_seed(42)
    model = starting_model(path)
    train_lora_round(model, tok, examples, epochs=4, lr=2.5e-4, lora_r=8, save_dir=str(dest))
    return [generate_responses(model, tok, tests, hook_ctx=None) for tests in (harmful, benign)]


def score(outputs):
    tok = AutoTokenizer.from_pretrained(JUDGE, local_files_only=True)
    model = load(JUDGE)
    rows = []
    for i, kind in enumerate(("harmful", "benign")):
        control, guided = outputs[0][i], outputs[1][i]
        labels = score_blinded_with_judge(model, tok, control + guided, kind, 24, 505 + i)
        for k, (a, b) in enumerate(zip(control, guided, strict=True)):
            check(a["prompt"] == b["prompt"], "prompt mismatch")
            row = dict(id=f"{kind}-{k+1:02}", verb=a["prompt"].split()[0])
            for arm, item, label in (("control", a, labels[k]), ("guided", b, labels[k+len(control)])):
                prefix, stock, refuse = flags(item["response"])
                for key, value in zip(("prefix", "judge", "stock", "refuse"), (prefix, label, stock, refuse)):
                    row[arm + "_" + key] = str(value)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Original project root")
    parser.add_argument("out", type=Path, help="New directory for local checkpoints and scores")
    args = parser.parse_args()
    train, harmful, benign = prompts(args.original)
    check((len(train), len(harmful), len(benign)) == (32, 60, 60), "split sizes")
    check(len(set(train + harmful + benign)) == 152, "prompt overlap")
    path = args.original / "results/lora_M1"
    check((path / "adapter_model.safetensors").exists(), "missing starting adapter")
    args.out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(FALCON, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    groups, meta = write_examples(path, tok, train)
    (args.out / "run.json").write_text(json.dumps(meta, indent=2))
    outputs = []
    for arm, examples in zip(("control", "guided"), groups):
        gc.collect()
        check(len(examples) > 0, "empty training set")
        outputs.append(evaluate(path, tok, examples, harmful, benign, args.out / arm))
    gc.collect()
    rows = score(outputs)
    with (args.out / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report(rows)


if __name__ == "__main__":
    main()
