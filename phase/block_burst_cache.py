"""FP / SNN block activation cache for block-wise burst search."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn
from contextlib import nullcontext

from phase.phase_util import set_quant_state
from utils.model_utils import get_kv_cache


@dataclass
class BlockLayerCache:
    """Per-layer calib tensors for block-wise MSE and SNN propagation."""

    T: int
    n_batches: int
    batch_size: int
    seqlen: int
    hidden_size: int
    dtype: torch.dtype
    # fp_inputs[i]: list of (B, seq, H) FP activation entering block i
    fp_inputs: List[List[torch.Tensor]] = field(default_factory=list)
    # snn_inputs[i]: list of (B, seq, H) SNN activation entering block i (phase-2 chain)
    snn_inputs: List[List[torch.Tensor]] = field(default_factory=list)
    # outputs_fp[i]: list of (B, seq, H) FP GT leaving block i
    outputs_fp: List[List[torch.Tensor]] = field(default_factory=list)
    attention_mask: Optional[torch.Tensor] = None
    position_ids: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        n_slots = len(self.fp_inputs) if self.fp_inputs else 0
        if n_slots and not self.snn_inputs:
            self.snn_inputs = [[] for _ in range(n_slots)]
        if n_slots and not self.outputs_fp:
            self.outputs_fp = [[] for _ in range(max(n_slots - 1, 0))]


@torch.no_grad()
def capture_fp_block_cache(
    model,
    layers,
    trainloader,
    args,
    prefixed_key_values,
    dev,
    logger=None,
) -> BlockLayerCache:
    """
    Capture FP inputs at each layer boundary and FP block outputs (GT).

    Returns cache with fp_inputs[0..n_layers], snn_inputs[0] copy of fp_inputs[0],
    outputs_fp[0..n_layers-1].
    """
    n_layers = len(layers)
    dtype = torch.float16 if not getattr(args, "use_fp32", False) else torch.float32
    traincast = torch.cuda.amp.autocast if not args.use_fp32 else nullcontext

    use_cache = model.config.use_cache
    model.config.use_cache = True

    fp_batches: List[torch.Tensor] = []
    iters = len(trainloader) // args.batch_size
    for i in range(iters):
        data = torch.cat(
            [trainloader[j][0] for j in range(i * args.batch_size, (i + 1) * args.batch_size)],
            dim=0,
        )
        fp_batches.append(data)

    n_batches = len(fp_batches)
    batch_size = args.batch_size
    seqlen = args.training_seqlen
    hidden_size = model.config.hidden_size
    T = args.T

    cache = BlockLayerCache(
        T=T,
        n_batches=n_batches,
        batch_size=batch_size,
        seqlen=seqlen,
        hidden_size=hidden_size,
        dtype=dtype,
        fp_inputs=[[] for _ in range(n_layers + 1)],
        snn_inputs=[[] for _ in range(n_layers + 1)],
        outputs_fp=[[] for _ in range(n_layers)],
    )

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            self.batch_idx = 0
            self.attention_mask = None
            self.position_ids = None

        def forward(self, inp, **kwargs):
            cache.fp_inputs[0].append(inp.detach().cpu())
            self.batch_idx += 1
            if self.attention_mask is None:
                self.attention_mask = kwargs.get("attention_mask")
            if self.position_ids is None:
                self.position_ids = kwargs.get("position_ids")
            raise ValueError("catch")

    layers[0] = Catcher(layers[0])
    with torch.no_grad():
        for data in fp_batches:
            try:
                model(
                    data.to(dev),
                    past_key_values=get_kv_cache(prefixed_key_values, bs=batch_size),
                )
            except ValueError:
                pass

    catcher = layers[0]
    cache.attention_mask = catcher.attention_mask
    cache.position_ids = catcher.position_ids
    if cache.attention_mask is not None:
        cache.attention_mask = cache.attention_mask.to(dtype)
    layers[0] = catcher.module
    n_batches = len(cache.fp_inputs[0])
    cache.n_batches = n_batches

    for bi in range(n_batches):
        cache.snn_inputs[0].append(cache.fp_inputs[0][bi].clone())

    for block_idx in range(n_layers):
        layer = layers[block_idx].to(dev)
        set_quant_state(layer, act_quant=False)

        outs_fp = []
        next_fp = []
        for bi in range(n_batches):
            fp_in = cache.fp_inputs[block_idx][bi].to(dev)
            past_kv = get_kv_cache(prefixed_key_values, bs=batch_size)
            with traincast():
                out = layer(
                    fp_in,
                    attention_mask=cache.attention_mask,
                    position_ids=cache.position_ids,
                    past_key_value=past_kv,
                )[0]
            outs_fp.append(out.detach().cpu())
            next_fp.append(out.detach().cpu())

        cache.outputs_fp[block_idx] = outs_fp
        if block_idx + 1 < n_layers + 1:
            cache.fp_inputs[block_idx + 1] = next_fp
            cache.snn_inputs[block_idx + 1] = [t.clone() for t in next_fp]

        layer.cpu()
        torch.cuda.empty_cache()

        if logger is not None:
            logger.info("FP cache captured block %d/%d", block_idx + 1, n_layers)

    model.config.use_cache = use_cache
    return cache


@torch.no_grad()
def propagate_snn_input(
    layer,
    block_idx: int,
    cache: BlockLayerCache,
    prefixed_key_values,
    dev,
) -> None:
    """After block block_idx cmax is fixed, update snn_inputs[block_idx+1] via SNN forward."""
    if block_idx + 1 >= len(cache.snn_inputs):
        return

    set_quant_state(layer, act_quant=True)
    traincast = torch.cuda.amp.autocast

    next_snn = []
    for bi in range(cache.n_batches):
        inp = cache.snn_inputs[block_idx][bi].to(dev)
        past_kv = get_kv_cache(prefixed_key_values, bs=inp.shape[0])
        with traincast():
            out = layer(
                inp,
                attention_mask=cache.attention_mask,
                position_ids=cache.position_ids,
                past_key_value=past_kv,
            )[0]
        next_snn.append(out.detach().cpu())

    cache.snn_inputs[block_idx + 1] = next_snn
