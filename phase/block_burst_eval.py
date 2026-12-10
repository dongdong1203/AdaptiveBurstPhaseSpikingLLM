"""Single-block MSE + spike evaluation for burst cmax search."""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
from contextlib import nullcontext

from phase.block_burst_cache import BlockLayerCache
from phase.block_burst_util import (
    BlockSpikeCounter,
    apply_burst_overrides_map,
    uniform_block_cmax,
)
from phase.phase_util import set_quant_state
from utils.model_utils import get_kv_cache


@torch.no_grad()
def eval_block(
    model,
    layer: nn.Module,
    block_idx: int,
    cache: BlockLayerCache,
    prefixed_key_values,
    cmax_map: Mapping[int, Mapping[str, int]],
    target_ops: Sequence[str],
    dev,
    *,
    v0_correction: bool = True,
    use_fp_input: bool = False,
    model_norm_cmax: Optional[int] = None,
) -> Dict[str, float]:
    """
    Run one block forward over calib batches; return mean MSE vs FP GT and spike count.

    Uses the same layout as burst PoC / perstep eval: structure T=1 tensors (B, seq, H)
    with FSNeuronDynamic(T=args.T) handling internal spike steps.

    cmax_map: full or partial map; block_idx entry is used for burst on this block.
    use_fp_input: if True, use fp_inputs (phase-1 budget); else snn_inputs (phase-2).
    """
    apply_burst_overrides_map(
        model,
        cmax_map,
        target_ops,
        v0_correction=v0_correction,
        model_norm_cmax=model_norm_cmax,
    )

    set_quant_state(layer, act_quant=True)
    traincast = torch.cuda.amp.autocast if cache.dtype == torch.float16 else nullcontext
    loss_fn = nn.MSELoss()

    counter = BlockSpikeCounter(block_idx)
    counter.register(layer, block_idx)

    mse_sum = 0.0
    n_batches = cache.n_batches
    inputs = cache.fp_inputs if use_fp_input else cache.snn_inputs

    try:
        for bi in range(n_batches):
            block_in = inputs[block_idx][bi].to(dev)
            past_kv = get_kv_cache(prefixed_key_values, bs=block_in.shape[0])
            with traincast():
                out = layer(
                    block_in,
                    attention_mask=cache.attention_mask,
                    position_ids=cache.position_ids,
                    past_key_value=past_kv,
                )[0]

            gt = cache.outputs_fp[block_idx][bi].to(dev)
            mse_sum += loss_fn(out, gt).item()
    finally:
        counter.close()

    return {
        "mse": mse_sum / max(n_batches, 1),
        "spikes": float(counter.total_spikes),
        "spikes_by_op": dict(counter.spikes_by_op),
    }


def eval_block_uniform_cmax(
    model,
    layer,
    block_idx: int,
    cache: BlockLayerCache,
    prefixed_key_values,
    target_ops: Sequence[str],
    c_max: int,
    dev,
    *,
    v0_correction: bool = True,
    use_fp_input: bool = False,
    model_norm_cmax: Optional[int] = None,
) -> Dict[str, float]:
    cmax_map = uniform_block_cmax(block_idx, target_ops, c_max)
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
        use_fp_input=use_fp_input,
        model_norm_cmax=model_norm_cmax,
    )
