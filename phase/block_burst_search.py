"""Phase 2: intra-block cmax search (brute / greedy down / greedy up) with sequential SNN cascade."""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from tqdm import tqdm

from phase.block_burst_budget import (
    BUDGET_MODE_LEGACY,
    BUDGET_MODE_RELATIVE,
    compute_target_budget,
)
from phase.block_burst_cache import propagate_snn_input
from phase.block_burst_eval import eval_block
from phase.block_burst_util import alpha_from_cmax, apply_burst_overrides_map


def _cmax_candidates(cmax_min: int, cmax_max: int) -> List[int]:
    return list(range(int(cmax_min), int(cmax_max) + 1))


def _merge_cmax_maps(
    fixed: Mapping[int, Mapping[str, int]],
    block_idx: int,
    trial: Mapping[str, int],
) -> Dict[int, Dict[str, int]]:
    out: Dict[int, Dict[str, int]] = {
        bi: dict(ops) for bi, ops in fixed.items()
    }
    out[block_idx] = dict(trial)
    return out


def _trace_point(state: Mapping[str, int], metrics: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "cmax": dict(state),
        "spikes": float(metrics["spikes"]),
        "mse": float(metrics["mse"]),
    }


def extract_solution_from_trace(
    trace: Sequence[Mapping[str, Any]],
    target_budget: float,
) -> Optional[Dict[str, Any]]:
    """Pick trace point with max spikes s.t. spikes <= target_budget."""
    best = None
    for pt in trace:
        if float(pt["spikes"]) <= target_budget:
            if best is None or float(pt["spikes"]) > float(best["spikes"]):
                best = pt
    return dict(best) if best is not None else None


def extract_solutions_by_r(
    block_traces: Mapping[str, Sequence[Mapping[str, Any]]],
    budget: Mapping[str, Any],
    ratios: Sequence[float],
    *,
    budget_mode: str = BUDGET_MODE_RELATIVE,
    budget_cap_comp: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Post-process per-block traces into solutions_by_r[r_str] = {blocks, cmax_map}.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for r in ratios:
        r = float(r)
        r_key = f"{r:g}"
        blocks: Dict[str, Any] = {}
        cmax_map: Dict[str, Dict[str, int]] = {}
        for blk_key, trace in block_traces.items():
            blk = budget["blocks"][blk_key]
            tgt = compute_target_budget(
                float(blk["base_spikes"]),
                float(blk["comp_spikes"]),
                r,
                budget_mode=budget_mode,
                budget_cap_comp=budget_cap_comp,
            )
            sol = extract_solution_from_trace(trace, tgt["target_budget"])
            if sol is None:
                # fallback: first (lowest spike) point
                sol = dict(trace[0]) if trace else {"cmax": {}, "spikes": 0.0, "mse": 0.0}
            cmax = {op: int(v) for op, v in sol["cmax"].items()}
            blocks[blk_key] = {
                "cmax": cmax,
                "alpha": {op: alpha_from_cmax(c) for op, c in cmax.items()},
                "mse": sol["mse"],
                "spikes": sol["spikes"],
                "target_budget": tgt["target_budget"],
                "target_budget_uncapped": tgt["target_budget_uncapped"],
                "budget_cap_applied": tgt["budget_cap_applied"],
                "feasible": float(sol["spikes"]) <= tgt["target_budget"],
            }
            cmax_map[blk_key] = cmax
        out[r_key] = {"blocks": blocks, "cmax_map": cmax_map, "budget_ratio": r}
    return out


def search_brute(
    model,
    layer,
    block_idx: int,
    cache,
    prefixed_key_values,
    target_ops: Sequence[str],
    target_budget: float,
    cmax_min: int,
    cmax_max: int,
    fixed_cmax_map: Mapping[int, Mapping[str, int]],
    dev,
    *,
    v0_correction: bool = True,
    show_progress: bool = True,
    model_norm_cmax: Optional[int] = None,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    candidates = _cmax_candidates(cmax_min, cmax_max)
    best_combo: Dict[str, int] | None = None
    best_metrics: Dict[str, Any] | None = None

    total = len(candidates) ** len(target_ops)
    combo_iter = itertools.product(candidates, repeat=len(target_ops))
    if show_progress:
        combo_iter = tqdm(
            combo_iter,
            total=total,
            desc=f"L{block_idx:02d} brute",
            leave=False,
            unit="combo",
        )

    for combo in combo_iter:
        trial = {op: int(c) for op, c in zip(target_ops, combo)}
        cmax_map = _merge_cmax_maps(fixed_cmax_map, block_idx, trial)
        metrics = eval_block(
            model,
            layer,
            block_idx,
            cache,
            prefixed_key_values,
            cmax_map,
            target_ops,
            dev,
            v0_correction=v0_correction,
            use_fp_input=False,
            model_norm_cmax=model_norm_cmax,
        )
        if metrics["spikes"] > target_budget:
            continue
        if best_metrics is None or metrics["mse"] < best_metrics["mse"] or (
            metrics["mse"] == best_metrics["mse"]
            and metrics["spikes"] < best_metrics["spikes"]
        ):
            best_combo = trial
            best_metrics = {**metrics, "cmax": trial}

    if best_combo is None:
        best_combo = {op: cmax_min for op in target_ops}
        cmax_map = _merge_cmax_maps(fixed_cmax_map, block_idx, best_combo)
        metrics = eval_block(
            model,
            layer,
            block_idx,
            cache,
            prefixed_key_values,
            cmax_map,
            target_ops,
            dev,
            v0_correction=v0_correction,
            use_fp_input=False,
            model_norm_cmax=model_norm_cmax,
        )
        best_metrics = {
            **metrics,
            "cmax": best_combo,
            "alpha": {op: alpha_from_cmax(c) for op, c in best_combo.items()},
            "feasible": False,
        }
    else:
        best_metrics = {
            **best_metrics,
            "alpha": {op: alpha_from_cmax(c) for op, c in best_combo.items()},
            "feasible": True,
        }

    return best_combo, best_metrics


def search_greedy(
    model,
    layer,
    block_idx: int,
    cache,
    prefixed_key_values,
    target_ops: Sequence[str],
    target_budget: float,
    cmax_min: int,
    cmax_max: int,
    fixed_cmax_map: Mapping[int, Mapping[str, int]],
    dev,
    *,
    v0_correction: bool = True,
    show_progress: bool = True,
    model_norm_cmax: Optional[int] = None,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """spike_down: start at cmax_max, decrease until spikes <= target."""
    current = {op: int(cmax_max) for op in target_ops}

    def _eval_state(state: Dict[str, int]) -> Dict[str, Any]:
        cmax_map = _merge_cmax_maps(fixed_cmax_map, block_idx, state)
        return eval_block(
            model,
            layer,
            block_idx,
            cache,
            prefixed_key_values,
            cmax_map,
            target_ops,
            dev,
            v0_correction=v0_correction,
            use_fp_input=False,
            model_norm_cmax=model_norm_cmax,
        )

    metrics = _eval_state(current)
    n_steps = 0
    step_pbar: Optional[tqdm] = None
    if show_progress:
        step_pbar = tqdm(
            desc=f"L{block_idx:02d} greedy_down",
            unit="step",
            leave=False,
        )
        step_pbar.set_postfix(spikes=int(metrics["spikes"]), budget=int(target_budget))

    try:
        while metrics["spikes"] > target_budget:
            best_op = None
            best_sensitivity = None
            best_state = None
            best_metrics = None

            op_iter: Sequence[str] = target_ops
            if show_progress:
                op_iter = tqdm(
                    target_ops,
                    desc=f"L{block_idx:02d} greedy trial",
                    leave=False,
                    unit="op",
                )

            for op in op_iter:
                if current[op] <= cmax_min:
                    continue
                trial_state = dict(current)
                trial_state[op] -= 1
                trial_metrics = _eval_state(trial_state)
                delta_spikes = metrics["spikes"] - trial_metrics["spikes"]
                if delta_spikes <= 0:
                    continue
                delta_mse = trial_metrics["mse"] - metrics["mse"]
                sensitivity = delta_mse / delta_spikes
                if best_sensitivity is None or sensitivity < best_sensitivity:
                    best_sensitivity = sensitivity
                    best_op = op
                    best_state = trial_state
                    best_metrics = trial_metrics

            if best_op is None:
                break
            current = best_state
            metrics = best_metrics
            n_steps += 1
            if step_pbar is not None:
                step_pbar.update(1)
                step_pbar.set_postfix(
                    spikes=int(metrics["spikes"]),
                    budget=int(target_budget),
                    down=best_op,
                )
    finally:
        if step_pbar is not None:
            step_pbar.close()

    alpha = {op: alpha_from_cmax(c) for op, c in current.items()}
    return current, {
        **metrics,
        "cmax": current,
        "alpha": alpha,
        "feasible": metrics["spikes"] <= target_budget,
        "n_greedy_steps": n_steps,
    }


def search_greedy_up(
    model,
    layer,
    block_idx: int,
    cache,
    prefixed_key_values,
    target_ops: Sequence[str],
    target_budget: float,
    cmax_min: int,
    cmax_max: int,
    fixed_cmax_map: Mapping[int, Mapping[str, int]],
    dev,
    *,
    v0_correction: bool = True,
    show_progress: bool = True,
    model_norm_cmax: Optional[int] = None,
    record_trace: bool = True,
    early_stop: bool = True,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """
    spike_up: start at cmax_min, increase op with max -Δmse/Δspike.

    Stops when spikes >= target_budget (if early_stop) or no improving move / all at cmax_max.
    Records the overshooting step in trace when early_stop triggers.
    """
    current = {op: int(cmax_min) for op in target_ops}

    def _eval_state(state: Dict[str, int]) -> Dict[str, Any]:
        cmax_map = _merge_cmax_maps(fixed_cmax_map, block_idx, state)
        return eval_block(
            model,
            layer,
            block_idx,
            cache,
            prefixed_key_values,
            cmax_map,
            target_ops,
            dev,
            v0_correction=v0_correction,
            use_fp_input=False,
            model_norm_cmax=model_norm_cmax,
        )

    metrics = _eval_state(current)
    trace: List[Dict[str, Any]] = []
    if record_trace:
        trace.append(_trace_point(current, metrics))

    n_steps = 0
    step_pbar: Optional[tqdm] = None
    if show_progress:
        step_pbar = tqdm(
            desc=f"L{block_idx:02d} greedy_up",
            unit="step",
            leave=False,
        )
        step_pbar.set_postfix(spikes=int(metrics["spikes"]), budget=int(target_budget))

    try:
        while True:
            if early_stop and metrics["spikes"] >= target_budget:
                break
            if all(current[op] >= cmax_max for op in target_ops):
                break

            best_op = None
            best_gain = None
            best_state = None
            best_metrics = None

            op_iter: Sequence[str] = target_ops
            if show_progress:
                op_iter = tqdm(
                    target_ops,
                    desc=f"L{block_idx:02d} up trial",
                    leave=False,
                    unit="op",
                )

            for op in op_iter:
                if current[op] >= cmax_max:
                    continue
                trial_state = dict(current)
                trial_state[op] += 1
                trial_metrics = _eval_state(trial_state)
                delta_spikes = trial_metrics["spikes"] - metrics["spikes"]
                if delta_spikes <= 0:
                    continue
                # Prefer larger MSE reduction per spike increase.
                delta_mse = metrics["mse"] - trial_metrics["mse"]
                gain = delta_mse / delta_spikes
                if best_gain is None or gain > best_gain:
                    best_gain = gain
                    best_op = op
                    best_state = trial_state
                    best_metrics = trial_metrics

            if best_op is None:
                break

            current = best_state
            metrics = best_metrics
            n_steps += 1
            if record_trace:
                trace.append(_trace_point(current, metrics))
            if step_pbar is not None:
                step_pbar.update(1)
                step_pbar.set_postfix(
                    spikes=int(metrics["spikes"]),
                    budget=int(target_budget),
                    up=best_op,
                )
            # Include overshooting step then stop.
            if early_stop and metrics["spikes"] >= target_budget:
                break
    finally:
        if step_pbar is not None:
            step_pbar.close()

    alpha = {op: alpha_from_cmax(c) for op, c in current.items()}
    return current, {
        **metrics,
        "cmax": current,
        "alpha": alpha,
        "feasible": metrics["spikes"] >= target_budget
        if early_stop
        else metrics["spikes"] <= target_budget,
        "n_greedy_steps": n_steps,
        "trace": trace,
    }


def load_result_json(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def save_result_json(path: Path, result: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)


def export_solution_result(
    result: Dict[str, Any],
    ratio: float,
    out_path: Path,
) -> Dict[str, Any]:
    """Write a single-r result JSON (for eval) from solutions_by_r."""
    r_key = f"{float(ratio):g}"
    solutions = result.get("solutions_by_r", {})
    if r_key not in solutions:
        # try formatted alternatives
        for k in solutions:
            if abs(float(k) - float(ratio)) < 1e-9:
                r_key = k
                break
    if r_key not in solutions:
        raise KeyError(f"ratio {ratio} not in solutions_by_r keys={list(solutions)}")

    sol = solutions[r_key]
    exported = {
        "meta": {
            **result.get("meta", {}),
            "budget_ratio": float(ratio),
            "exported_from_trace": True,
            "source_result": result.get("meta", {}).get("result_json"),
        },
        "blocks": sol["blocks"],
        "cmax_map": sol["cmax_map"],
    }
    save_result_json(out_path, exported)
    return exported


def run_phase_search(
    model,
    layers,
    cache,
    prefixed_key_values,
    budget: Dict[str, Any],
    args,
    target_ops: List[str],
    dev,
    logger=None,
) -> Dict[str, Any]:
    meta = budget.get("meta", {})
    cmax_min = int(meta.get("cmax_min", args.cmax_min))
    cmax_max = int(meta.get("cmax_max", args.cmax_max))
    search_method = args.search_method
    search_direction = getattr(args, "search_direction", "spike_down")
    if search_method == "greedy" and search_direction == "spike_up":
        direction = "spike_up"
    elif search_method == "greedy":
        direction = "spike_down"
    else:
        direction = search_method

    record_trace = bool(getattr(args, "record_trace", True))
    trace_early_stop = bool(getattr(args, "trace_early_stop", True))
    trace_r_max = float(getattr(args, "trace_r_max", getattr(args, "budget_ratio", 0.5)))
    solution_ratio = getattr(args, "solution_ratio", None)
    if solution_ratio is None:
        solution_ratio = float(getattr(args, "budget_ratio", trace_r_max))
    else:
        solution_ratio = float(solution_ratio)

    budget_mode = meta.get("budget_mode", getattr(args, "budget_mode", BUDGET_MODE_LEGACY))
    budget_cap_comp = bool(
        meta.get("budget_cap_comp", getattr(args, "budget_cap_comp", False))
    )
    fix_model_norm = bool(getattr(args, "fix_model_norm", False))
    model_norm_cmax = cmax_max if fix_model_norm else None

    n_layers = len(layers)
    block_start = int(getattr(args, "block_start", 0) or 0)
    block_end = getattr(args, "block_end", None)
    if block_end is None:
        block_end = n_layers - 1
    else:
        block_end = min(int(block_end), n_layers - 1)

    cmax_map: Dict[int, Dict[str, int]] = {}
    block_results: Dict[str, Any] = {}
    block_traces: Dict[str, List[Dict[str, Any]]] = {}

    show_progress = not getattr(args, "no_progress", False)

    # For spike_up + early stop, constrain each block to target(trace_r_max).
    if direction == "spike_up" and trace_early_stop:
        search_ratio = trace_r_max
    else:
        search_ratio = float(meta.get("budget_ratio", getattr(args, "budget_ratio", 0.5)))

    if args.resume_result_json:
        prev = load_result_json(Path(args.resume_result_json))
        for k, v in prev.get("blocks", {}).items():
            if "cmax" in v:
                cmax_map[int(k)] = dict(v["cmax"])
                block_results[k] = v
                if "trace" in v:
                    block_traces[k] = list(v["trace"])
        apply_burst_overrides_map(
            model,
            cmax_map,
            target_ops,
            v0_correction=args.v0_correction,
            logger=logger,
            model_norm_cmax=model_norm_cmax,
        )
        resume_blocks = list(range(0, block_start))
        resume_iter = resume_blocks
        if show_progress and resume_blocks:
            resume_iter = tqdm(
                resume_blocks,
                desc="resume propagate",
                unit="block",
                leave=False,
            )
        for bi in resume_iter:
            layer = layers[bi].to(dev)
            propagate_snn_input(layer, bi, cache, prefixed_key_values, dev)
            layer.cpu()

    block_range = list(range(block_start, block_end + 1))
    block_iter = block_range
    if show_progress:
        block_iter = tqdm(
            block_range,
            desc=f"phase2/{direction}",
            unit="block",
        )

    t_search0 = time.time()

    for block_idx in block_iter:
        layer = layers[block_idx].to(dev)
        blk = budget["blocks"][str(block_idx)]
        tgt = compute_target_budget(
            float(blk["base_spikes"]),
            float(blk["comp_spikes"]),
            search_ratio,
            budget_mode=budget_mode,
            budget_cap_comp=budget_cap_comp,
        )
        target_budget = float(tgt["target_budget"])

        fixed = {bi: dict(ops) for bi, ops in cmax_map.items() if bi != block_idx}

        if search_method == "brute":
            combo, metrics = search_brute(
                model,
                layer,
                block_idx,
                cache,
                prefixed_key_values,
                target_ops,
                target_budget,
                cmax_min,
                cmax_max,
                fixed,
                dev,
                v0_correction=args.v0_correction,
                show_progress=show_progress,
                model_norm_cmax=model_norm_cmax,
            )
        elif search_method == "greedy" and direction == "spike_up":
            combo, metrics = search_greedy_up(
                model,
                layer,
                block_idx,
                cache,
                prefixed_key_values,
                target_ops,
                target_budget,
                cmax_min,
                cmax_max,
                fixed,
                dev,
                v0_correction=args.v0_correction,
                show_progress=show_progress,
                model_norm_cmax=model_norm_cmax,
                record_trace=record_trace,
                early_stop=trace_early_stop,
            )
        elif search_method == "greedy":
            combo, metrics = search_greedy(
                model,
                layer,
                block_idx,
                cache,
                prefixed_key_values,
                target_ops,
                target_budget,
                cmax_min,
                cmax_max,
                fixed,
                dev,
                v0_correction=args.v0_correction,
                show_progress=show_progress,
                model_norm_cmax=model_norm_cmax,
            )
        else:
            raise ValueError(f"unknown search_method: {search_method}")

        cmax_map[block_idx] = combo
        apply_burst_overrides_map(
            model,
            cmax_map,
            target_ops,
            v0_correction=args.v0_correction,
            model_norm_cmax=model_norm_cmax,
        )

        alpha = {op: alpha_from_cmax(c) for op, c in combo.items()}
        blk_out: Dict[str, Any] = {
            "cmax": combo,
            "alpha": alpha,
            "mse": metrics["mse"],
            "spikes": metrics["spikes"],
            "target_budget": target_budget,
            "target_budget_uncapped": tgt["target_budget_uncapped"],
            "budget_cap_applied": tgt["budget_cap_applied"],
            "feasible": metrics.get("feasible", True),
            "spikes_by_op": metrics.get("spikes_by_op", {}),
            "n_greedy_steps": metrics.get("n_greedy_steps", 0),
        }
        if "trace" in metrics:
            blk_out["trace"] = metrics["trace"]
            block_traces[str(block_idx)] = metrics["trace"]
        block_results[str(block_idx)] = blk_out

        if block_idx + 1 < n_layers:
            propagate_snn_input(layer, block_idx, cache, prefixed_key_values, dev)

        layer.cpu()
        torch.cuda.empty_cache()

        if show_progress and isinstance(block_iter, tqdm):
            block_iter.set_postfix(
                mse=f"{metrics['mse']:.2e}",
                spikes=int(metrics["spikes"]),
            )

        if logger:
            logger.info(
                "search block %d: cmax=%s mse=%.6e spikes=%.0f budget=%.0f steps=%s",
                block_idx,
                combo,
                metrics["mse"],
                metrics["spikes"],
                target_budget,
                metrics.get("n_greedy_steps"),
            )

    elapsed_search_s = time.time() - t_search0

    # Build ratio list for solutions_by_r (0.1 steps up to trace_r_max).
    ratios: List[float] = []
    if block_traces:
        r = 0.1
        while r <= trace_r_max + 1e-9:
            ratios.append(round(r, 10))
            r += 0.1
        if solution_ratio not in ratios and abs(solution_ratio) > 1e-12:
            ratios.append(solution_ratio)
            ratios = sorted(set(round(x, 10) for x in ratios))

    solutions_by_r = {}
    if block_traces:
        solutions_by_r = extract_solutions_by_r(
            block_traces,
            budget,
            ratios,
            budget_mode=budget_mode,
            budget_cap_comp=budget_cap_comp,
        )

    # Primary cmax_map / blocks: solution_ratio if available, else final search state.
    primary_blocks = block_results
    primary_cmax = {str(k): v for k, v in cmax_map.items()}
    sol_key = f"{solution_ratio:g}"
    if sol_key in solutions_by_r:
        primary_blocks = solutions_by_r[sol_key]["blocks"]
        primary_cmax = solutions_by_r[sol_key]["cmax_map"]
        # Keep traces on primary blocks for debugging.
        for bk, br in block_results.items():
            if bk in primary_blocks and "trace" in br:
                primary_blocks[bk]["trace"] = br["trace"]
                primary_blocks[bk]["n_greedy_steps"] = br.get("n_greedy_steps", 0)

    train_size = int(getattr(args, "train_size", meta.get("train_size", 64)))
    training_seqlen = int(
        getattr(args, "training_seqlen", meta.get("training_seqlen", 512))
    )
    batch_size = int(getattr(args, "batch_size", meta.get("batch_size", 4)))

    result = {
        "meta": {
            "search_method": search_method,
            "search_direction": direction,
            "budget_json": str(args.budget_json) if args.budget_json else None,
            "target_ops": list(target_ops),
            "cmax_min": cmax_min,
            "cmax_max": cmax_max,
            "T": int(meta.get("T", getattr(args, "T", 4))),
            "budget_ratio": float(search_ratio),
            "solution_ratio": float(solution_ratio),
            "budget_mode": budget_mode,
            "budget_cap_comp": budget_cap_comp,
            "trace_r_max": float(trace_r_max),
            "trace_early_stop": bool(trace_early_stop),
            "record_trace": bool(record_trace),
            "fix_model_norm": bool(fix_model_norm),
            "model_norm_cmax": model_norm_cmax,
            "train_size": train_size,
            "training_seqlen": training_seqlen,
            "batch_size": batch_size,
            "n_batches": train_size // max(batch_size, 1),
            "n_calib_tokens": train_size * training_seqlen,
            "elapsed_search_s": elapsed_search_s,
            "result_json": str(args.result_json) if args.result_json else None,
        },
        "blocks": primary_blocks,
        "cmax_map": primary_cmax,
        "solutions_by_r": solutions_by_r,
    }

    if args.result_json:
        save_result_json(Path(args.result_json), result)
        if logger:
            logger.info(
                "Wrote result %s (elapsed_search_s=%.1f solution_ratio=%s)",
                args.result_json,
                elapsed_search_s,
                solution_ratio,
            )
        # Also write dedicated export for solution_ratio if different filename requested.
        export_path = getattr(args, "export_result_json", None)
        if export_path:
            export_solution_result(result, solution_ratio, Path(export_path))
            if logger:
                logger.info("Exported solution_ratio=%s -> %s", solution_ratio, export_path)
    return result
