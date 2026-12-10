"""Block-wise burst cmax utilities: FSNeuronBurstDynamic (default alpha=1/cmax)."""
from __future__ import annotations

import re
from typing import Dict, Iterable, Mapping, Optional, Set

import torch

from phase.phase_hetero_t import resolve_quantizer
from phase.phase_neuron import FSNeuronBurstDynamic, FSNeuronDynamic

CONFIG_KEY_TO_OP = {
    "q_identity": "q",
    "k_identity": "k",
    "v_identity": "v",
    "silu": "silu",
    "softmax": "softmax",
    "norm": "norm",  # legacy alias → expanded in parse_burst_ops
    "in_norm": "in_norm",
    "post_norm": "post_norm",
    "model_norm": "model_norm",
    "o_proj": "o_proj",
    "down_proj": "down_proj",
}

NORM_OP_KEYS = frozenset({"in_norm", "post_norm", "model_norm"})
DEFAULT_TARGET_OPS = frozenset({"q", "silu", "softmax"})
QSS_BURST_OPS = frozenset({"q", "silu", "softmax"})
# Uniform qssn burst: all three norm sites (161 quantizers).
QSSN_BURST_OPS = frozenset({"q", "silu", "softmax", "in_norm", "post_norm", "model_norm"})
# Block search: layer norms only; model.norm fixed at cmax_max separately.
QSSN_SEARCH_OPS = frozenset({"q", "silu", "softmax", "in_norm", "post_norm"})
ALL_BURST_OPS = frozenset(
    {"q", "k", "v", "silu", "softmax", "in_norm", "post_norm", "model_norm", "o_proj", "down_proj"}
)
from phase.model_shape import (  # noqa: F401  (re-exported for callers)
    DEFAULT_N_LAYERS,
    expected_all_quantizers,
    expected_qss_quantizers,
    expected_qssn_quantizers,
    expected_qssn_search_pairs,
    model_n_layers,
)

# Backward-compatible 32-layer values (Llama-2-7B / Llama-3-8B).
# 32×(q,k,v,silu,softmax,o_proj,down_proj) + 65 norms = 289
EXPECTED_BURST_QSS_QUANTIZERS = expected_qss_quantizers(DEFAULT_N_LAYERS)  # 96
EXPECTED_BURST_QSSN_QUANTIZERS = expected_qssn_quantizers(DEFAULT_N_LAYERS)  # 161
EXPECTED_BURST_ALL_QUANTIZERS = expected_all_quantizers(DEFAULT_N_LAYERS)  # 289
EXPECTED_QSSN_SEARCH_PAIRS = expected_qssn_search_pairs(DEFAULT_N_LAYERS)  # 160


def parse_burst_ops(spec: str) -> Set[str]:
    spec = spec.strip().lower()
    if spec == "all":
        return set(ALL_BURST_OPS)
    ops = {s.strip() for s in spec.split(",") if s.strip()}
    # Expand legacy "norm" to all three RMSNorm sites.
    if "norm" in ops:
        ops.discard("norm")
        ops |= set(NORM_OP_KEYS)
    unknown = ops - ALL_BURST_OPS
    if unknown:
        raise ValueError(f"unknown burst_ops: {sorted(unknown)}; valid: {sorted(ALL_BURST_OPS)}")
    return ops


def parse_search_ops(spec: str) -> list:
    """Parse comma-separated search target_ops; expand legacy 'norm' → in_norm,post_norm."""
    ops = [o.strip() for o in spec.split(",") if o.strip()]
    out: list = []
    for op in ops:
        if op == "norm":
            out.extend(["in_norm", "post_norm"])
        else:
            out.append(op)
    # preserve order, drop dups
    seen = set()
    ordered = []
    for op in out:
        if op not in seen:
            seen.add(op)
            ordered.append(op)
    return ordered


def alpha_from_cmax(c_max: int) -> float:
    if c_max < 1:
        raise ValueError(f"c_max must be >= 1, got {c_max}")
    return 1.0 / float(c_max)


def infer_block_idx(module_name: str) -> Optional[int]:
    m = re.search(r"\.layers\.(\d+)\.", module_name)
    return int(m.group(1)) if m else None


def infer_op_key(module_name: str) -> str:
    if "q_Identity" in module_name:
        return "q"
    if "k_Identity" in module_name:
        return "k"
    if "v_Identity" in module_name:
        return "v"
    if "silu_Identity" in module_name:
        return "silu"
    if "softmax_Identity" in module_name:
        return "softmax"
    if "input_layernorm" in module_name:
        return "in_norm"
    if "post_attention_layernorm" in module_name:
        return "post_norm"
    # Final model.norm (outside layers)
    if re.search(r"(^|\.)norm$", module_name) and "layers" not in module_name:
        return "model_norm"
    if ".norm" in module_name or "RMSNorm" in module_name:
        return "norm"
    if ".o_proj" in module_name:
        return "o_proj"
    if ".down_proj" in module_name:
        return "down_proj"
    if "phaseSnnLinear" in module_name:
        return "linear"
    return "other"


def _make_burst_quantizer(
    quantizer: FSNeuronDynamic,
    c_max: int,
    v0_correction: bool,
    alpha: Optional[float] = None,
) -> FSNeuronBurstDynamic:
    device = next(quantizer.parameters()).device
    dtype = next(quantizer.parameters()).dtype
    alpha_val = alpha_from_cmax(c_max) if alpha is None else float(alpha)
    return FSNeuronBurstDynamic(
        T=quantizer.T,
        num_grains=quantizer.num_grains,
        beta=quantizer.beta,
        genotype=list(quantizer.grain_assignment),
        spike_one=quantizer.spike_one,
        tau_mode="dynamic",
        static_tau=quantizer.static_tau,
        tau_min=quantizer.tau_min,
        fixed_d=float(quantizer.d[0].item()),
        fixed_h=float(quantizer.h[0].item()),
        fixed_theta=float(quantizer.theta[0].item()),
        alpha=alpha_val,
        c_max=int(c_max),
        v0_correction=v0_correction,
    ).to(device=device, dtype=dtype)


def _update_burst_inplace(
    quantizer: FSNeuronBurstDynamic,
    c_max: int,
    alpha: Optional[float] = None,
) -> None:
    quantizer.c_max = int(c_max)
    quantizer.alpha = alpha_from_cmax(c_max) if alpha is None else float(alpha)


def apply_burst_uniform_cmax(
    model,
    c_max: int,
    target_ops: Iterable[str],
    *,
    alpha: Optional[float] = None,
    v0_correction: bool = True,
    logger=None,
) -> int:
    """Apply uniform cmax burst to matching ops (default alpha=1/cmax)."""
    target_set: Set[str] = set(target_ops)
    alpha_val = alpha_from_cmax(c_max) if alpha is None else float(alpha)
    n_updated = 0

    for name, module in model.named_modules():
        config_key, quantizer = resolve_quantizer(name, module, require_active=False)
        if config_key is None or quantizer is None:
            continue

        op = CONFIG_KEY_TO_OP.get(config_key)
        if op is None or op not in target_set:
            continue

        if isinstance(quantizer, FSNeuronBurstDynamic):
            _update_burst_inplace(quantizer, c_max, alpha=alpha_val)
            n_updated += 1
            continue

        if not isinstance(quantizer, FSNeuronDynamic):
            continue

        new_q = _make_burst_quantizer(quantizer, c_max, v0_correction, alpha=alpha_val)

        if hasattr(module, "input_quantizer") and module.input_quantizer is quantizer:
            module.input_quantizer = new_q
            module.use_act_quant = True
            n_updated += 1
        elif hasattr(module, "output_quantizer") and module.output_quantizer is quantizer:
            module.output_quantizer = new_q
            module.use_act_quant = True
            n_updated += 1

    if logger is not None:
        logger.info(
            "apply_burst_uniform_cmax: cmax=%d alpha=%.6f updated %d quantizers ops=%s",
            c_max,
            alpha_val,
            n_updated,
            sorted(target_set),
        )
        n_layers = model_n_layers(model)
        if target_set == ALL_BURST_OPS and n_updated != expected_all_quantizers(n_layers):
            logger.warning(
                "apply_burst_uniform_cmax: burst_ops=all expected %d quantizers, got %d",
                expected_all_quantizers(n_layers),
                n_updated,
            )
        if target_set == QSSN_BURST_OPS and n_updated != expected_qssn_quantizers(n_layers):
            logger.warning(
                "apply_burst_uniform_cmax: burst_ops=q,silu,softmax,norm expected %d quantizers, got %d",
                expected_qssn_quantizers(n_layers),
                n_updated,
            )
    return n_updated


def apply_burst_overrides_map(
    model,
    cmax_map: Mapping[int, Mapping[str, int]],
    target_ops: Iterable[str],
    *,
    v0_correction: bool = True,
    logger=None,
    model_norm_cmax: Optional[int] = None,
) -> int:
    """
    Apply per-block per-op cmax via FSNeuronBurstDynamic (alpha = 1/cmax).

    cmax_map: {block_idx: {op: c_max}}
    Only ops in target_ops are converted to burst; others stay FSNeuronDynamic.

    If model_norm_cmax is set, apply that cmax to model.norm (outside blocks).
    """
    target_set: Set[str] = set(target_ops)
    # Expand legacy "norm" in target_ops to layer norms only (not model_norm).
    if "norm" in target_set:
        target_set.discard("norm")
        target_set |= {"in_norm", "post_norm"}
    n_updated = 0

    for name, module in model.named_modules():
        config_key, quantizer = resolve_quantizer(name, module, require_active=False)
        if config_key is None or quantizer is None:
            continue

        op = CONFIG_KEY_TO_OP.get(config_key) or infer_op_key(name)

        # Fixed final norm (search excludes model.norm).
        if op == "model_norm" and model_norm_cmax is not None:
            c_max = int(model_norm_cmax)
        else:
            block_idx = infer_block_idx(name)
            if block_idx is None or op not in target_set:
                continue
            block_cfg = cmax_map.get(block_idx)
            if not block_cfg or op not in block_cfg:
                continue
            c_max = int(block_cfg[op])

        if isinstance(quantizer, FSNeuronBurstDynamic):
            _update_burst_inplace(quantizer, c_max)
            n_updated += 1
            continue

        if not isinstance(quantizer, FSNeuronDynamic):
            continue

        new_q = _make_burst_quantizer(quantizer, c_max, v0_correction)

        if hasattr(module, "input_quantizer") and module.input_quantizer is quantizer:
            module.input_quantizer = new_q
            module.use_act_quant = True
            n_updated += 1
        elif hasattr(module, "output_quantizer") and module.output_quantizer is quantizer:
            module.output_quantizer = new_q
            module.use_act_quant = True
            n_updated += 1

    if logger is not None:
        logger.info(
            "apply_burst_overrides_map: updated %d quantizers, blocks=%s model_norm_cmax=%s",
            n_updated,
            sorted(cmax_map.keys()),
            model_norm_cmax,
        )
    return n_updated


def count_search_pairs(n_layers: int, target_ops: Iterable[str]) -> int:
    ops = [o for o in target_ops if o != "model_norm"]
    return n_layers * len(ops)


def uniform_block_cmax(
    block_idx: int,
    target_ops: Iterable[str],
    c_max: int,
) -> Dict[int, Dict[str, int]]:
    return {block_idx: {op: int(c_max) for op in target_ops}}


def force_dynamic_tau(model) -> None:
    for module in model.modules():
        for attr in ("input_quantizer", "output_quantizer"):
            q = getattr(module, attr, None)
            if isinstance(q, (FSNeuronDynamic, FSNeuronBurstDynamic)):
                q.tau_mode = "dynamic"


class BlockSpikeCounter:
    """Count spikes from quantizers within a single transformer block."""

    def __init__(self, block_idx: int):
        self.block_idx = block_idx
        self.total_spikes = 0
        self.spikes_by_op: Dict[str, int] = {}
        self._hooks = []

    def register(self, layer, layer_index: int) -> None:
        if layer_index != self.block_idx:
            raise ValueError(
                f"BlockSpikeCounter block_idx={self.block_idx} but layer_index={layer_index}"
            )
        q_to_op: Dict[torch.nn.Module, str] = {}
        prefix = f".layers.{layer_index}."
        for name, module in layer.named_modules():
            full_name = prefix + name if name else prefix.rstrip(".")
            if isinstance(module, (FSNeuronDynamic, FSNeuronBurstDynamic)):
                q_to_op[module] = infer_op_key(full_name)

        def _hook(mod, _inp, _out):
            spike_sum = int(getattr(mod, "last_spike_sum", 0))
            self.total_spikes += spike_sum
            op = q_to_op.get(mod, "other")
            self.spikes_by_op[op] = self.spikes_by_op.get(op, 0) + spike_sum

        for mod in q_to_op:
            self._hooks.append(mod.register_forward_hook(_hook))

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def reset(self) -> None:
        self.total_spikes = 0
        self.spikes_by_op = {}
