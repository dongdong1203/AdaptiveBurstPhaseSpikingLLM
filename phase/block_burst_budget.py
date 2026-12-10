"""Phase 1: per-block spike budget from FP-isolated profiling."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from phase.block_burst_eval import eval_block_uniform_cmax


BUDGET_MODE_LEGACY = "legacy_roof"
BUDGET_MODE_RELATIVE = "relative_base"


def build_budget_meta(args, target_ops: Sequence[str]) -> Dict[str, Any]:
    budget_mode = getattr(args, "budget_mode", BUDGET_MODE_LEGACY)
    return {
        "model_name": args.model_name,
        "T": args.T,
        "target_ops": list(target_ops),
        "cmax_min": args.cmax_min,
        "cmax_max": args.cmax_max,
        "budget_ratio": args.budget_ratio,
        "budget_mode": budget_mode,
        "budget_cap_comp": bool(getattr(args, "budget_cap_comp", False)),
        "calib_dataset": args.calib_dataset,
        "train_size": args.train_size,
        "training_seqlen": args.training_seqlen,
        "batch_size": args.batch_size,
        "n_calib_tokens": int(args.train_size) * int(args.training_seqlen),
        "v0_correction": args.v0_correction,
    }


def compute_target_budget(
    base_sp: float,
    comp_sp: float,
    ratio: float,
    *,
    budget_mode: str = BUDGET_MODE_LEGACY,
    budget_cap_comp: bool = False,
) -> Dict[str, Any]:
    """Return target_budget fields for one block."""
    ratio = float(ratio)
    roof = float(comp_sp) - float(base_sp)
    if budget_mode == BUDGET_MODE_RELATIVE:
        uncapped = (1.0 + ratio) * float(base_sp)
    else:
        # legacy: base + r * (comp - base)
        uncapped = float(base_sp) + ratio * roof

    cap_applied = False
    target = uncapped
    if budget_cap_comp and uncapped > float(comp_sp):
        target = float(comp_sp)
        cap_applied = True

    return {
        "roof_budget": roof,
        "target_budget_uncapped": uncapped,
        "target_budget": target,
        "budget_cap_applied": cap_applied,
    }


def compute_block_budgets(
    model,
    layers,
    cache,
    prefixed_key_values,
    args,
    target_ops: Sequence[str],
    dev,
    logger=None,
) -> Dict[str, Any]:
    """Profile base/comp spikes per block; return budget dict ready for JSON."""
    blocks: Dict[str, Dict[str, float]] = {}
    n_layers = len(layers)
    budget_mode = getattr(args, "budget_mode", BUDGET_MODE_LEGACY)
    budget_cap_comp = bool(getattr(args, "budget_cap_comp", False))
    fix_model_norm = bool(getattr(args, "fix_model_norm", False))
    model_norm_at = int(args.cmax_max) if fix_model_norm else None

    block_start = int(getattr(args, "block_start", 0) or 0)
    block_end = getattr(args, "block_end", None)
    if block_end is None:
        block_end = n_layers - 1
    else:
        block_end = min(int(block_end), n_layers - 1)

    for block_idx in range(block_start, block_end + 1):
        layer = layers[block_idx].to(dev)

        base = eval_block_uniform_cmax(
            model,
            layer,
            block_idx,
            cache,
            prefixed_key_values,
            target_ops,
            args.cmax_min,
            dev,
            v0_correction=args.v0_correction,
            use_fp_input=True,
            model_norm_cmax=model_norm_at,
        )
        comp = eval_block_uniform_cmax(
            model,
            layer,
            block_idx,
            cache,
            prefixed_key_values,
            target_ops,
            args.cmax_max,
            dev,
            v0_correction=args.v0_correction,
            use_fp_input=True,
            model_norm_cmax=model_norm_at,
        )

        base_sp = base["spikes"]
        comp_sp = comp["spikes"]
        tgt = compute_target_budget(
            base_sp,
            comp_sp,
            args.budget_ratio,
            budget_mode=budget_mode,
            budget_cap_comp=budget_cap_comp,
        )

        blocks[str(block_idx)] = {
            "base_spikes": base_sp,
            "comp_spikes": comp_sp,
            "roof_budget": tgt["roof_budget"],
            "target_budget_uncapped": tgt["target_budget_uncapped"],
            "target_budget": tgt["target_budget"],
            "budget_cap_applied": tgt["budget_cap_applied"],
            "base_mse": base["mse"],
            "comp_mse": comp["mse"],
        }

        layer.cpu()
        if logger is not None:
            logger.info(
                "budget block %d: base=%.0f comp=%.0f uncapped=%.0f target=%.0f "
                "mode=%s cap=%s",
                block_idx,
                base_sp,
                comp_sp,
                tgt["target_budget_uncapped"],
                tgt["target_budget"],
                budget_mode,
                tgt["budget_cap_applied"],
            )

    return {
        "meta": build_budget_meta(args, target_ops),
        "blocks": blocks,
    }


def save_budget_json(path: Path, budget: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(budget, f, indent=2)


def load_budget_json(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def apply_budget_ratio(
    budget: Dict[str, Any],
    ratio: float,
    logger=None,
    *,
    budget_mode: str | None = None,
    budget_cap_comp: bool | None = None,
) -> Dict[str, Any]:
    """
    Recompute target_budget for every block from saved base/comp.

    relative_base: target = (1+r)*base  (± min with comp if cap)
    legacy_roof:   target = base + r*(comp-base)
    """
    ratio = float(ratio)
    meta = budget.setdefault("meta", {})
    old_ratio = meta.get("budget_ratio")
    meta["budget_ratio"] = ratio

    if budget_mode is not None:
        meta["budget_mode"] = budget_mode
    else:
        budget_mode = meta.get("budget_mode", BUDGET_MODE_LEGACY)

    if budget_cap_comp is not None:
        meta["budget_cap_comp"] = bool(budget_cap_comp)
    else:
        budget_cap_comp = bool(meta.get("budget_cap_comp", False))

    updated = 0
    skipped = 0
    for block_key, blk in budget.get("blocks", {}).items():
        base = blk.get("base_spikes")
        comp = blk.get("comp_spikes")
        if base is None or comp is None:
            skipped += 1
            if logger is not None:
                logger.warning(
                    "apply_budget_ratio: block %s missing base/comp; keeping target_budget=%s",
                    block_key,
                    blk.get("target_budget"),
                )
            continue
        tgt = compute_target_budget(
            float(base),
            float(comp),
            ratio,
            budget_mode=budget_mode,
            budget_cap_comp=budget_cap_comp,
        )
        blk.update(tgt)
        updated += 1

    if logger is not None:
        if old_ratio is not None and abs(old_ratio - ratio) > 1e-9:
            logger.info(
                "apply_budget_ratio: %.4f -> %.4f mode=%s cap=%s (%d updated, %d skipped)",
                old_ratio,
                ratio,
                budget_mode,
                budget_cap_comp,
                updated,
                skipped,
            )
        else:
            logger.info(
                "apply_budget_ratio: ratio=%.4f mode=%s cap=%s (%d updated, %d skipped)",
                ratio,
                budget_mode,
                budget_cap_comp,
                updated,
                skipped,
            )
    return budget


def run_phase_budget(
    model,
    layers,
    cache,
    prefixed_key_values,
    args,
    target_ops: List[str],
    dev,
    logger=None,
) -> Dict[str, Any]:
    budget = compute_block_budgets(
        model,
        layers,
        cache,
        prefixed_key_values,
        args,
        target_ops,
        dev,
        logger=logger,
    )
    if args.budget_json:
        save_budget_json(Path(args.budget_json), budget)
        if logger:
            logger.info("Wrote budget %s", args.budget_json)
    return budget
