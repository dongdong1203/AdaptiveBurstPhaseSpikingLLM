"""Layer-count helpers so quantizer-count checks work for any Llama depth.

Counts per decoder block: q,k,v,silu,softmax,o_proj,down_proj (7 act sites)
plus input_layernorm and post_attention_layernorm (2 norms); model.norm adds 1.
"""
from __future__ import annotations

DEFAULT_N_LAYERS = 32  # Llama-2-7B / Llama-3-8B


def expected_qss_quantizers(n_layers: int) -> int:
    """burst_ops = q,silu,softmax."""
    return int(n_layers) * 3


def expected_qssn_quantizers(n_layers: int) -> int:
    """burst_ops = q,silu,softmax,in_norm,post_norm (+ model.norm)."""
    return int(n_layers) * 5 + 1


def expected_all_quantizers(n_layers: int) -> int:
    """burst_ops = all (7 act sites + 2 norms per block, + model.norm)."""
    return int(n_layers) * 9 + 1


def expected_qssn_search_pairs(n_layers: int) -> int:
    """Block search pairs for qssn ops; model.norm is fixed outside the search."""
    return int(n_layers) * 5


def expected_las_quantizers(n_layers: int) -> int:
    """LAS covers every FSNeuron site, same layout as burst_ops=all."""
    return expected_all_quantizers(n_layers)


def normalize_pretraining_tp(model, logger=None) -> None:
    """Force pretraining_tp=1 so phaseSnnLlamaMLP never takes the sliced path,
    which bypasses the phase/burst quantizers."""
    config = getattr(model, "config", None)
    if config is None:
        return
    original = getattr(config, "pretraining_tp", 1)
    config.pretraining_tp = 1
    if logger is not None:
        logger.info("pretraining_tp: %s -> 1", original)


def model_n_layers(model, default: int = DEFAULT_N_LAYERS) -> int:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is not None:
        return len(layers)
    config = getattr(model, "config", None)
    n = getattr(config, "num_hidden_layers", None)
    if n is not None:
        return int(n)
    return int(default)


def config_n_layers(model_path: str, default: int = DEFAULT_N_LAYERS) -> int:
    """Read num_hidden_layers without materializing weights."""
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_path)
    except Exception:
        return int(default)
    return int(getattr(config, "num_hidden_layers", default))
