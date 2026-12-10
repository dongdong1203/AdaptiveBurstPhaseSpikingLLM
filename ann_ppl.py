#!/usr/bin/env python3
"""Raw ANN (HF) multi-PPL using the same test_ppl protocol as paper/SNN runs.

No rotation, wrap, quant, prefix tokens, or FSNeuron — just the pretrained model.

Usage:
  cd /path/to/ICLR26-Phase
  CUDA_VISIBLE_DEVICES=0 python ann_ppl.py --model_tag Qwen2-7B
  CUDA_VISIBLE_DEVICES=0 python ann_ppl.py --model_tag Llama-2-7B \\
      --ppl_datasets wikitext2,c4,redpajama,pile --dtype bfloat16

Output default: ./log/fp_baseline/{MODEL_TAG}_ppl.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from accelerate import dispatch_model, infer_auto_device_map
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from utils.data_utils import test_ppl  # noqa: E402

PAPER_PATHS = REPO_ROOT / "run_scripts_paper" / "paper_paths.sh"
DEFAULT_DATASETS = ("wikitext2", "c4", "redpajama", "pile")


def registry_tags() -> tuple[str, ...]:
    result = subprocess.run(
        ["bash", "-c", f'source "{PAPER_PATHS}" && model_registry_tags'],
        capture_output=True,
        text=True,
        check=True,
    )
    return tuple(line.strip() for line in result.stdout.splitlines() if line.strip())


def paper_model_path(model_tag: str) -> str:
    result = subprocess.run(
        ["bash", "-c", f'source "{PAPER_PATHS}" && paper_model_path "{model_tag}"'],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def parse_csv_list(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unknown dtype {name!r}; expected one of {sorted(mapping)}")
    return mapping[name]


def load_model(model_path: str, dtype: torch.dtype, max_memory: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_gpu = torch.cuda.device_count()
    if n_gpu == 0:
        raise RuntimeError("No CUDA device available; set CUDA_VISIBLE_DEVICES")
    block_class = model.model.layers[0].__class__.__name__
    device_map = infer_auto_device_map(
        model,
        max_memory={i: max_memory for i in range(n_gpu)},
        no_split_module_classes=[block_class],
    )
    model = dispatch_model(model, device_map=device_map)
    return model


def main() -> None:
    tags = registry_tags()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_tag",
        required=True,
        choices=tags,
        help="Registry tag (resolves HF/cache path via paper_paths.sh)",
    )
    parser.add_argument(
        "--model_path",
        default=None,
        help="Override HF/local path (default: paper_model_path(model_tag))",
    )
    parser.add_argument(
        "--ppl_datasets",
        default=",".join(DEFAULT_DATASETS),
        help="Comma-separated datasets for test_ppl",
    )
    parser.add_argument("--ppl_seqlen", type=int, default=2048)
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bfloat16", "bf16", "float16", "fp16", "float32", "fp32"),
    )
    parser.add_argument("--max_memory", default="45GiB")
    parser.add_argument(
        "--out_json",
        type=Path,
        default=None,
        help="Default: ./log/fp_baseline/{model_tag}_ppl.json",
    )
    args = parser.parse_args()

    model_path = args.model_path or paper_model_path(args.model_tag)
    datasets = parse_csv_list(args.ppl_datasets)
    if not datasets:
        raise SystemExit("--ppl_datasets is empty")

    out_json = args.out_json or (
        Path("log") / "fp_baseline" / f"{args.model_tag}_ppl.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)

    print(f"model_tag={args.model_tag}")
    print(f"model_path={model_path}")
    print(f"datasets={datasets}  ppl_seqlen={args.ppl_seqlen}  dtype={args.dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, use_fast=False, legacy=False, trust_remote_code=True
    )
    model = load_model(model_path, resolve_dtype(args.dtype), args.max_memory)

    ppl_args = SimpleNamespace(ppl_seqlen=args.ppl_seqlen)
    # Raw ANN: no prefixed KV cache.
    ppl = test_ppl(ppl_args, model, tokenizer, None, datasets)
    ppl_f = {k: float(v) for k, v in ppl.items()}
    avg_ppl = sum(ppl_f.values()) / len(ppl_f) if ppl_f else None

    payload = {
        "config": {
            "model_tag": args.model_tag,
            "model_path": model_path,
            "dtype": args.dtype,
            "ppl_seqlen": args.ppl_seqlen,
            "ppl_datasets": datasets,
            "max_memory": args.max_memory,
            "prefixed_tokens": False,
            "rotate": False,
            "wrap": False,
            "quant": False,
        },
        "ppl": ppl_f,
        "wiki2_ppl": ppl_f.get("wikitext2"),
        "avg_ppl": avg_ppl,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_json}")
    for name, value in ppl_f.items():
        print(f"  {name}: {value:.4f}")
    if avg_ppl is not None:
        print(f"  avg_ppl: {avg_ppl:.4f}")


if __name__ == "__main__":
    main()
