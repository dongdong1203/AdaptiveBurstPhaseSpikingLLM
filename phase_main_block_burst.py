"""Block-wise burst cmax search: phase1 budget + phase2 brute/greedy."""
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from accelerate import dispatch_model, infer_auto_device_map
from accelerate.hooks import remove_hook_from_module
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import utils.model_utils as model_utils
import utils.rotation_utils as rotation_utils
from phase.block_burst_budget import (
    BUDGET_MODE_LEGACY,
    BUDGET_MODE_RELATIVE,
    apply_budget_ratio,
    load_budget_json,
    run_phase_budget,
)
from phase.block_burst_cache import capture_fp_block_cache
from phase.block_burst_search import run_phase_search
from phase.block_burst_util import (
    DEFAULT_TARGET_OPS,
    QSSN_SEARCH_OPS,
    count_search_pairs,
    force_dynamic_tau,
    parse_search_ops,
)
from phase.model_shape import (
    config_n_layers,
    expected_qssn_search_pairs,
    normalize_pretraining_tp,
)
from phase.phase_util_dynamic import (
    init_input_neuron_dynamic,
    init_out_neuron_dynamic,
    register_online_had,
    set_phase_model_time_step,
    wrap_to_phase_model,
)
from utils.data_utils import get_loaders
from utils.snn_utils import replicate_past_key_values
from utils import train_utils

torch.backends.cudnn.benchmark = True


def parse_target_ops(raw: str):
    ops = parse_search_ops(raw) if raw else []
    if not ops:
        return sorted(DEFAULT_TARGET_OPS)
    return ops


def _build_model_and_neurons(args, logger):
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, use_fast=False, legacy=False, trust_remote_code=True
    )
    dtype = torch.float16 if not args.use_fp32 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        device_map="cpu",
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    normalize_pretraining_tp(model, logger)
    if args.pre_rotate:
        rotation_utils.fuse_layer_norms(model)
        rotation_utils.rotate_model(model, rotate_mode=args.rotate_mode, online=args.down_online_had)
        model.half()
    for param in model.parameters():
        param.requires_grad = False

    wrap_to_phase_model(model, T=1)

    if args.pre_rotate and args.down_online_had:
        register_online_had(model)

    rope_function_name = model_utils.get_rope_function_name(model)
    for layer in model_utils.get_layers(model):
        rotation_utils.add_qk_rotation_wrapper_after_function_call_in_forward(
            layer.self_attn,
            rope_function_name,
            config=model.config,
            online_had=args.qk_online_had,
        )

    prefixed_key_values = None
    args.prefixed_length = 0

    if args.set_prefixed_tokens:
        from utils.stat_utils import get_prefixed_tokens

        if model.device.type == "cpu":
            block_class_name = model.model.layers[0].__class__.__name__
            device_map = infer_auto_device_map(
                model,
                max_memory={i: args.max_memory for i in range(torch.cuda.device_count())},
                no_split_module_classes=[block_class_name],
            )
            model = dispatch_model(model, device_map=device_map)

        cal_dataloader, _ = get_loaders(
            args.calib_dataset,
            tokenizer,
            train_size=64,
            val_size=0,
            seed=args.seed,
            seqlen=512,
        )
        prefixed_tokens = get_prefixed_tokens(
            cal_dataloader,
            model,
            tokenizer,
            args.model_name,
            outlier_threshold=args.outlier_threshold,
            activation_type="down_proj",
        )
        logger.info("prefixed tokens (%d)", len(prefixed_tokens))
        model.config.prefixed_tokens = prefixed_tokens
        args.prefixed_length = len(prefixed_tokens)
        use_cache = model.config.use_cache
        model.config.use_cache = True
        if args.ablate_prefix_number is not None:
            prefixed_tokens = prefixed_tokens[: args.ablate_prefix_number]
        output = model(
            torch.tensor([prefixed_tokens], device=model.device), return_dict=True
        )
        prefixed_key_values = output.past_key_values
        model.config.use_cache = use_cache

        if model.device.type != "cpu":
            pass
        else:
            remove_hook_from_module(model, recurse=True)
            model = model.cpu()

    set_phase_model_time_step(model=model, T=1, logger=logger)
    init_input_neuron_dynamic(args, model, logger)
    init_out_neuron_dynamic(args, model, logger)
    from phase.phase_util_dynamic import force_dynamic_tau as force_dynamic_tau_softmax

    force_dynamic_tau_softmax(model)
    force_dynamic_tau(model)

    return model, tokenizer, prefixed_key_values


def _get_calib_loader(args, tokenizer):
    cache_train = (
        f"{args.cache_dir}/dataloader_{args.model_name}_{args.calib_dataset}_"
        f"{args.train_size}_{args.val_size}_{args.training_seqlen}_train.cache"
    )
    if os.path.exists(cache_train):
        return torch.load(cache_train)
    trainloader, _ = get_loaders(
        args.calib_dataset,
        tokenizer,
        args.train_size,
        args.val_size,
        seed=args.seed,
        seqlen=args.training_seqlen,
    )
    os.makedirs(args.cache_dir, exist_ok=True)
    torch.save(trainloader, cache_train)
    return trainloader


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Block-wise burst cmax search")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="Llama-3-8B")
    parser.add_argument(
        "--cache_dir",
        default="./hf_cache",
        type=str,
    )
    parser.add_argument("--output_dir", default="./log/block_burst", type=str)
    parser.add_argument("--wbits", type=int, default=8)
    parser.add_argument("--mse_init", action="store_true")
    parser.add_argument("--pre_rotate", action="store_true")
    parser.add_argument("--rotate_mode", type=str, default="hadamard")
    parser.add_argument("--down_online_had", action="store_true")
    parser.add_argument("--qk_online_had", action="store_true")
    parser.add_argument("--set_prefixed_tokens", action="store_true")
    parser.add_argument("--outlier_threshold", type=int, default=64)
    parser.add_argument("--use_fp32", action="store_true")
    parser.add_argument("--train_size", type=int, default=64)
    parser.add_argument("--val_size", type=int, default=0)
    parser.add_argument("--training_seqlen", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--calib_dataset",
        type=str,
        default="pile",
        choices=["wikitext2", "ptb", "c4", "mix", "redpajama", "pile"],
    )
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--max_memory", type=str, default="20GiB")
    parser.add_argument("--ablate_prefix_number", type=int, default=None)
    parser.add_argument("--T", type=int, default=4)
    parser.add_argument("--spike_one", action="store_true", default=False)
    parser.add_argument("--no_v0_correction", action="store_true")

    parser.add_argument("--phase", type=str, default="all", choices=["budget", "search", "all"])
    parser.add_argument("--budget_json", type=str, default=None)
    parser.add_argument("--result_json", type=str, default=None)
    parser.add_argument("--export_result_json", type=str, default=None)
    parser.add_argument(
        "--search_method",
        type=str,
        default="greedy",
        choices=["brute", "greedy"],
    )
    parser.add_argument(
        "--search_direction",
        type=str,
        default="spike_up",
        choices=["spike_up", "spike_down"],
        help="greedy only: spike_up (default) or spike_down (legacy)",
    )
    parser.add_argument(
        "--target_ops",
        type=str,
        default="q,silu,softmax,in_norm,post_norm",
    )
    parser.add_argument("--cmax_min", type=int, default=1)
    parser.add_argument("--cmax_max", type=int, default=8)
    parser.add_argument(
        "--budget_ratio",
        type=float,
        default=0.5,
        help="Budget ratio r. relative_base: target=(1+r)*base. legacy_roof: base+r*(comp-base).",
    )
    parser.add_argument(
        "--budget_mode",
        type=str,
        default=BUDGET_MODE_RELATIVE,
        choices=[BUDGET_MODE_RELATIVE, BUDGET_MODE_LEGACY],
    )
    parser.add_argument(
        "--budget_cap_comp",
        action="store_true",
        help="Cap target at comp_spikes: target=min((1+r)*base, comp)",
    )
    parser.add_argument(
        "--no_budget_cap_comp",
        action="store_true",
        help="Disable budget_cap_comp (overrides --budget_cap_comp)",
    )
    parser.add_argument(
        "--trace_r_max",
        type=float,
        default=None,
        help="spike_up early-stop r (default: budget_ratio)",
    )
    parser.add_argument(
        "--solution_ratio",
        type=float,
        default=None,
        help="Export primary cmax_map from solutions_by_r at this r (default: budget_ratio)",
    )
    parser.add_argument(
        "--no_record_trace",
        action="store_true",
        help="Disable per-step trace recording for spike_up",
    )
    parser.add_argument(
        "--no_trace_early_stop",
        action="store_true",
        help="Run spike_up to cmax_max / stall instead of stopping at target(r_max)",
    )
    parser.add_argument(
        "--fix_model_norm",
        action="store_true",
        help="Fix model.norm at cmax_max (recommended for qssn)",
    )
    parser.add_argument(
        "--no_fix_model_norm",
        action="store_true",
        help="Do not apply fixed burst to model.norm",
    )
    parser.add_argument("--block_start", type=int, default=0)
    parser.add_argument(
        "--block_end",
        type=int,
        default=None,
        help="Inclusive last block index (default: num_hidden_layers - 1)",
    )
    parser.add_argument("--resume_result_json", type=str, default=None)
    parser.add_argument(
        "--no_progress",
        action="store_true",
        help="Disable tqdm progress bars during phase-2 search",
    )

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parser.parse_args()
    args.v0_correction = not args.no_v0_correction
    args.softmax_tau_mode = "dynamic"
    args.softmax_static_tau = 1.0
    if args.no_budget_cap_comp:
        args.budget_cap_comp = False
    elif not getattr(args, "budget_cap_comp", False):
        # default ON for relative_base
        args.budget_cap_comp = args.budget_mode == BUDGET_MODE_RELATIVE
    # Default: fix model.norm for qssn search ops unless explicitly disabled.
    if args.no_fix_model_norm:
        args.fix_model_norm = False
    elif not args.fix_model_norm:
        args.fix_model_norm = set(parse_target_ops(args.target_ops)) == QSSN_SEARCH_OPS
    args.record_trace = not args.no_record_trace
    args.trace_early_stop = not args.no_trace_early_stop
    if args.trace_r_max is None:
        args.trace_r_max = args.budget_ratio
    if args.solution_ratio is None:
        args.solution_ratio = args.budget_ratio

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if not args.budget_json:
        args.budget_json = str(Path(args.output_dir) / f"budget_T{args.T}.json")
    if not args.result_json:
        ratio = getattr(args, "solution_ratio", args.budget_ratio)
        direction = args.search_direction if args.search_method == "greedy" else args.search_method
        args.result_json = str(
            Path(args.output_dir)
            / f"cmax_{direction}_T{args.T}_r{ratio}.json"
        )

    # Resolve block range from model depth before logging / phases.
    n_layers = config_n_layers(args.model_path)
    if args.block_end is None:
        args.block_end = n_layers - 1
    else:
        args.block_end = min(int(args.block_end), n_layers - 1)

    logger = train_utils.create_logger(Path(args.output_dir))
    logger.info(args)

    target_ops = parse_target_ops(args.target_ops)
    n_pairs = count_search_pairs(n_layers, target_ops)
    expected_pairs = expected_qssn_search_pairs(n_layers)
    if set(target_ops) == QSSN_SEARCH_OPS and n_pairs != expected_pairs:
        raise RuntimeError(
            f"qssn search: expected {expected_pairs} pairs, got {n_pairs} "
            f"for ops={target_ops} n_layers={n_layers}"
        )
    if set(target_ops) == QSSN_SEARCH_OPS:
        logger.info(
            "qssn search ops=%s n_layers=%d pairs=%d (expected %d); "
            "blocks=[%d,%d]; model.norm fixed=%s",
            target_ops,
            n_layers,
            n_pairs,
            expected_pairs,
            args.block_start,
            args.block_end,
            args.fix_model_norm,
        )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer, prefixed_key_values = _build_model_and_neurons(args, logger)
    layers = model.model.layers
    trainloader = _get_calib_loader(args, tokenizer)

    prefixed_key_values = replicate_past_key_values(prefixed_key_values, T=1)
    if prefixed_key_values is not None:
        prefixed_key_values = model_utils.mv_kv_cache(prefixed_key_values, dev=dev)

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.to(dev)

    import time

    logger.info("Capturing FP block cache...")
    t_cache0 = time.time()
    cache = capture_fp_block_cache(
        model,
        layers,
        trainloader,
        args,
        prefixed_key_values,
        dev,
        logger=logger,
    )
    elapsed_cache_s = time.time() - t_cache0
    logger.info("FP cache elapsed_s=%.1f n_batches=%d", elapsed_cache_s, cache.n_batches)

    budget = None
    if args.phase in ("budget", "all"):
        logger.info("=== Phase 1: block budget ===")
        budget = run_phase_budget(
            model,
            layers,
            cache,
            prefixed_key_values,
            args,
            target_ops,
            dev,
            logger=logger,
        )
        if budget and "meta" in budget:
            budget["meta"]["elapsed_cache_s"] = elapsed_cache_s
            from phase.block_burst_budget import save_budget_json

            save_budget_json(Path(args.budget_json), budget)
    elif args.phase == "search":
        budget = load_budget_json(Path(args.budget_json))
        logger.info("Loaded budget from %s", args.budget_json)

    if args.phase in ("search", "all"):
        if budget is None:
            budget = load_budget_json(Path(args.budget_json))
        apply_budget_ratio(
            budget,
            args.budget_ratio,
            logger=logger,
            budget_mode=args.budget_mode,
            budget_cap_comp=args.budget_cap_comp,
        )
        logger.info(
            "=== Phase 2: block search (%s / %s) ===",
            args.search_method,
            args.search_direction,
        )
        result = run_phase_search(
            model,
            layers,
            cache,
            prefixed_key_values,
            budget,
            args,
            target_ops,
            dev,
            logger=logger,
        )
        if result and "meta" in result:
            result["meta"]["elapsed_cache_s"] = elapsed_cache_s
            from phase.block_burst_search import save_result_json

            if args.result_json:
                save_result_json(Path(args.result_json), result)

    logger.info("Done.")


if __name__ == "__main__":
    print(sys.argv)
    main()
