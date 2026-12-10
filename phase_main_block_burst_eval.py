"""Evaluate block-wise burst cmax search results: PPL + lm-eval."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping

import numpy as np
import torch
from accelerate import dispatch_model, infer_auto_device_map

import utils.model_utils as model_utils
from phase.block_burst_search import load_result_json
from phase.block_burst_util import (
    DEFAULT_TARGET_OPS,
    apply_burst_overrides_map,
    force_dynamic_tau,
    infer_block_idx,
    infer_op_key,
)
from phase.phase_neuron import FSNeuronBurstDynamic, FSNeuronDynamic
from phase.phase_util import set_quant_state
from phase_main_block_burst import _build_model_and_neurons, parse_target_ops
from utils.data_utils import test_ppl
from utils.snn_utils import replicate_past_key_values
from utils import train_utils

torch.backends.cudnn.benchmark = True


def load_cmax_map(result: Mapping[str, Any]) -> Dict[int, Dict[str, int]]:
    if result.get("cmax_map"):
        raw = result["cmax_map"]
    else:
        raw = {
            k: v["cmax"]
            for k, v in result.get("blocks", {}).items()
            if isinstance(v, dict) and "cmax" in v
        }
    return {int(k): {op: int(c) for op, c in ops.items()} for k, ops in raw.items()}


def parse_csv_list(raw: str) -> List[str]:
    return [x.strip() for x in str(raw).split(",") if x.strip()]


class SpikeCounter:
    def __init__(self) -> None:
        self.network_total_spikes = 0
        self.spikes_by_op: Dict[str, int] = {}
        self.spikes_by_block: Dict[str, int] = {}
        self._hooks = []

    def register(self, model) -> None:
        q_to_meta = {}
        for name, module in model.named_modules():
            if isinstance(module, (FSNeuronDynamic, FSNeuronBurstDynamic)):
                q_to_meta[module] = (infer_op_key(name), infer_block_idx(name))

        def _hook(mod, _inp, _out):
            spike_sum = int(getattr(mod, "last_spike_sum", 0))
            self.network_total_spikes += spike_sum
            op, block_idx = q_to_meta.get(mod, ("other", None))
            self.spikes_by_op[op] = self.spikes_by_op.get(op, 0) + spike_sum
            if block_idx is not None:
                key = str(block_idx)
                self.spikes_by_block[key] = self.spikes_by_block.get(key, 0) + spike_sum

        for mod in q_to_meta:
            self._hooks.append(mod.register_forward_hook(_hook))

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def as_dict(self) -> Dict[str, Any]:
        return {
            "network_total_spikes": float(self.network_total_spikes),
            "spikes_by_op": dict(self.spikes_by_op),
            "spikes_by_block": dict(self.spikes_by_block),
        }


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    prefixed_key_values,
    args,
    logger,
) -> Dict[str, Any]:
    block_class_name = model.model.layers[0].__class__.__name__
    device_map = infer_auto_device_map(
        model,
        max_memory={i: args.max_memory for i in range(torch.cuda.device_count())},
        no_split_module_classes=[block_class_name],
    )
    model = dispatch_model(model, device_map=device_map, skip_keys="past_key_values")
    prefixed_key_values = model_utils.mv_kv_cache(prefixed_key_values, model)

    metrics: Dict[str, Any] = {
        "ppl": {},
        "lm_eval": {},
        "spikes": {},
    }

    if args.eval_ppl:
        ppl_datasets = parse_csv_list(args.ppl_datasets)
        count_wiki2_spikes = (
            args.count_spikes
            and "wikitext2" in ppl_datasets
        )
        if args.count_spikes and not count_wiki2_spikes:
            logger.warning(
                "count_spikes is set but wikitext2 is not in ppl_datasets; "
                "spike count skipped"
            )

        if count_wiki2_spikes:
            spike_counter = SpikeCounter()
            spike_counter.register(model)
            try:
                wt2_results = test_ppl(
                    args,
                    model,
                    tokenizer,
                    prefixed_key_values,
                    ["wikitext2"],
                )
                metrics["ppl"]["wikitext2"] = float(wt2_results["wikitext2"])
                metrics["spikes"] = spike_counter.as_dict()
                metrics["spikes"]["source"] = "wikitext2_ppl"
                logger.info(
                    "wikitext2 perplexity: %.4f",
                    metrics["ppl"]["wikitext2"],
                )
                logger.info(
                    "wikitext2 network_total_spikes: %.0f",
                    metrics["spikes"]["network_total_spikes"],
                )
            finally:
                spike_counter.close()

            other_datasets = [d for d in ppl_datasets if d != "wikitext2"]
            if other_datasets:
                other_results = test_ppl(
                    args,
                    model,
                    tokenizer,
                    prefixed_key_values,
                    other_datasets,
                )
                for dataset, ppl in other_results.items():
                    metrics["ppl"][dataset] = float(ppl)
                    logger.info("%s perplexity: %.4f", dataset, ppl)
        else:
            ppl_results = test_ppl(
                args, model, tokenizer, prefixed_key_values, ppl_datasets
            )
            for dataset, ppl in ppl_results.items():
                metrics["ppl"][dataset] = float(ppl)
                logger.info("%s perplexity: %.4f", dataset, ppl)

    if args.eval_tasks:
        task_list = parse_csv_list(args.eval_tasks)
        wrapped = model
        if prefixed_key_values is not None:
            wrapped = model_utils.WrappedPrefixCausalLM(model, prefixed_key_values)

        import lm_eval
        from lm_eval.models.huggingface import HFLM
        from lm_eval.tasks import TaskManager
        from lm_eval.utils import make_table

        hflm_kwargs = dict(pretrained=wrapped, batch_size=args.eval_batch_size)
        bos_mode = args.lm_eval_add_bos_token
        if bos_mode == "default" and prefixed_key_values is not None:
            bos_mode = "false"
            logger.info(
                "lm-eval: prefix KV active; using add_bos_token=false"
            )
        if bos_mode == "true":
            hflm_kwargs["add_bos_token"] = True
        elif bos_mode == "false":
            hflm_kwargs["add_bos_token"] = False

        hflm = HFLM(**hflm_kwargs)
        task_manager = TaskManager()
        lm_results = lm_eval.simple_evaluate(
            model=hflm,
            tasks=task_list,
            num_fewshot=0,
            task_manager=task_manager,
        )
        logger.info(make_table(lm_results))

        task_metrics: Dict[str, Any] = {}
        acc_sum = 0.0
        acc_norm_sum = 0.0
        n_acc = 0
        for task in task_list:
            if task not in lm_results.get("results", {}):
                continue
            row = lm_results["results"][task]
            entry: Dict[str, Any] = {}
            if "acc,none" in row:
                entry["acc"] = float(row["acc,none"])
                acc_sum += entry["acc"]
                n_acc += 1
            if "acc_norm,none" in row:
                entry["acc_norm"] = float(row["acc_norm,none"])
                acc_norm_sum += entry["acc_norm"]
            elif "acc,none" in row:
                acc_norm_sum += entry["acc"]
            task_metrics[task] = entry

        metrics["lm_eval"] = {
            "tasks": task_metrics,
            "average_acc": acc_sum / n_acc if n_acc else None,
            "average_acc_norm": acc_norm_sum / n_acc if n_acc else None,
        }
        if n_acc:
            logger.info(
                "lm-eval average acc: %.2f%%",
                metrics["lm_eval"]["average_acc"] * 100,
            )

    return metrics


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate block-wise burst cmax search result (PPL + lm-eval)"
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="Llama-3-8B")
    parser.add_argument(
        "--cache_dir",
        default="./hf_cache",
        type=str,
    )
    parser.add_argument("--output_dir", default="./log/block_burst", type=str)
    parser.add_argument("--result_json", type=str, required=True)
    parser.add_argument("--eval_json", type=str, default=None)
    parser.add_argument("--target_ops", type=str, default="q,silu,softmax")
    parser.add_argument("--wbits", type=int, default=8)
    parser.add_argument("--mse_init", action="store_true")
    parser.add_argument("--pre_rotate", action="store_true")
    parser.add_argument("--rotate_mode", type=str, default="hadamard")
    parser.add_argument("--down_online_had", action="store_true")
    parser.add_argument("--qk_online_had", action="store_true")
    parser.add_argument("--set_prefixed_tokens", action="store_true")
    parser.add_argument("--outlier_threshold", type=int, default=64)
    parser.add_argument("--use_fp32", action="store_true")
    parser.add_argument("--calib_dataset", type=str, default="pile")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--max_memory", type=str, default="20GiB")
    parser.add_argument("--ablate_prefix_number", type=int, default=None)
    parser.add_argument("--T", type=int, default=4)
    parser.add_argument("--spike_one", action="store_true", default=False)
    parser.add_argument("--no_v0_correction", action="store_true")

    parser.add_argument("--eval_ppl", action="store_true")
    parser.add_argument(
        "--ppl_datasets",
        type=str,
        default="wikitext2",
        help="Comma-separated PPL datasets, e.g. wikitext2,c4,pile",
    )
    parser.add_argument("--ppl_seqlen", type=int, default=2048)
    parser.add_argument(
        "--eval_tasks",
        type=str,
        default="",
        help="lm-eval tasks, e.g. piqa,arc_easy,arc_challenge,hellaswag,winogrande",
    )
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument(
        "--lm_eval_add_bos_token",
        type=str,
        default="default",
        choices=["default", "true", "false"],
    )
    parser.add_argument(
        "--count_spikes",
        action="store_true",
        help="Count spikes only during wikitext2 PPL forward (not lm-eval / other PPL)",
    )

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parser.parse_args()
    args.v0_correction = not args.no_v0_correction
    args.softmax_tau_mode = "dynamic"
    args.softmax_static_tau = 1.0
    args.train_size = 64
    args.val_size = 0
    args.training_seqlen = 512
    args.batch_size = 4

    if not args.eval_ppl and not args.eval_tasks:
        args.eval_ppl = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    result_path = Path(args.result_json)
    if not result_path.exists():
        raise FileNotFoundError(f"result_json not found: {result_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_json:
        eval_json_path = Path(args.eval_json)
    else:
        eval_json_path = result_path.with_name(result_path.stem + "_eval.json")
    eval_json_path.parent.mkdir(parents=True, exist_ok=True)

    logger = train_utils.create_logger(out_dir)
    logger.info(args)

    search_result = load_result_json(result_path)
    cmax_map = load_cmax_map(search_result)
    target_ops = parse_target_ops(args.target_ops)
    meta_ops = search_result.get("meta", {}).get("target_ops")
    if meta_ops:
        target_ops = list(meta_ops)

    model, tokenizer, prefixed_key_values = _build_model_and_neurons(args, logger)
    set_quant_state(model, act_quant=True)
    force_dynamic_tau(model)
    n_updated = apply_burst_overrides_map(
        model,
        cmax_map,
        target_ops,
        v0_correction=args.v0_correction,
        logger=logger,
        model_norm_cmax=(
            int(search_result.get("meta", {}).get("model_norm_cmax")
                or search_result.get("meta", {}).get("cmax_max")
                or 8)
            if search_result.get("meta", {}).get("fix_model_norm", False)
            or ("in_norm" in target_ops and "post_norm" in target_ops)
            else None
        ),
    )
    if n_updated == 0:
        logger.warning("apply_burst_overrides_map updated 0 quantizers; check result_json")

    spike_prefixed_key_values = replicate_past_key_values(prefixed_key_values, T=1)
    model.half()
    torch.cuda.empty_cache()

    t0 = time.time()
    metrics = evaluate(model, tokenizer, spike_prefixed_key_values, args, logger)
    elapsed_s = time.time() - t0

    output = {
        "result_json": str(result_path.resolve()),
        "eval_json": str(eval_json_path.resolve()),
        "elapsed_s": elapsed_s,
        "config": {
            "model_path": args.model_path,
            "model_name": args.model_name,
            "T": args.T,
            "target_ops": target_ops,
            "v0_correction": args.v0_correction,
            "ppl_datasets": parse_csv_list(args.ppl_datasets) if args.eval_ppl else [],
            "eval_tasks": parse_csv_list(args.eval_tasks) if args.eval_tasks else [],
            "ppl_seqlen": args.ppl_seqlen,
            "eval_batch_size": args.eval_batch_size,
            "count_spikes": args.count_spikes,
            "calib_dataset": args.calib_dataset,
            "n_burst_quantizers_updated": n_updated,
        },
        "search_meta": search_result.get("meta", {}),
        "cmax_map": {str(k): v for k, v in cmax_map.items()},
        "metrics": metrics,
    }

    with open(eval_json_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info("Wrote %s", eval_json_path)


if __name__ == "__main__":
    print(sys.argv)
    main()
