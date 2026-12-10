"""
Per-op hetero T utilities for FSNeuronDynamic.

v1: global hetero T per op-type (all layers share the same T override).
TODO(v2): layer-wise hetero T via --hetero_min_layer / --hetero_max_layer so only
  model.layers.{i} in [min, max] receive the override (error map peaks at L24-31).
"""
from phase.phase_layer import phaseSnnIdentity, phaseSnnLinear, phaseSnnRMSNorm
from phase.phase_neuron import FSNeuronDynamic

HETERO_CONFIG_KEYS = [
    "q_identity",
    "k_identity",
    "v_identity",
    "softmax",
    "silu",
    "norm",
    "o_proj",
    "down_proj",
]

HETERO_ARG_TO_KEY = {
    "hetero_T_q": "q_identity",
    "hetero_T_k": "k_identity",
    "hetero_T_v": "v_identity",
    "hetero_T_norm": "norm",
    "hetero_T_silu": "silu",
    "hetero_T_softmax": "softmax",
    "hetero_T_o_proj": "o_proj",
    "hetero_T_down_proj": "down_proj",
}


def extend_genotype(genotype, new_T):
    """Stretch genotype to new_T while preserving grain block structure when possible."""
    genotype = list(genotype)
    old_T = len(genotype)
    if new_T == old_T:
        return genotype
    if new_T > old_T and new_T % old_T == 0:
        repeat = new_T // old_T
        return [g for g in genotype for _ in range(repeat)]
    return [genotype[min(int(i * old_T / new_T), old_T - 1)] for i in range(new_T)]


def resolve_quantizer(module_name, module, require_active=True):
    """Return (config_key, quantizer) for a module that may carry FSNeuronDynamic."""
    if isinstance(module, phaseSnnIdentity):
        if not hasattr(module, "input_quantizer"):
            return None, None
        if require_active and not module.use_act_quant:
            return None, None
        quantizer = module.input_quantizer
        if "q_Identity" in module_name:
            return "q_identity", quantizer
        if "k_Identity" in module_name:
            return "k_identity", quantizer
        if "v_Identity" in module_name:
            return "v_identity", quantizer
        if "softmax_Identity" in module_name:
            return "softmax", quantizer
        if "silu_Identity" in module_name:
            return "silu", quantizer
        return None, None

    if isinstance(module, phaseSnnRMSNorm):
        if not hasattr(module, "output_quantizer"):
            return None, None
        if require_active and not module.use_act_quant:
            return None, None
        # Distinguish layer norms for block search; model.norm is outside blocks.
        if "input_layernorm" in module_name:
            return "in_norm", module.output_quantizer
        if "post_attention_layernorm" in module_name:
            return "post_norm", module.output_quantizer
        # Final RMSNorm (e.g. model.norm) — not searched; fixed at cmax_max.
        return "model_norm", module.output_quantizer

    if isinstance(module, phaseSnnLinear):
        if not hasattr(module, "input_quantizer"):
            return None, None
        if require_active and not module.use_act_quant:
            return None, None
        layer_name = module_name.split(".")[-1]
        if layer_name == "o_proj":
            return "o_proj", module.input_quantizer
        if layer_name == "down_proj":
            return "down_proj", module.input_quantizer
        return None, None

    return None, None


def build_hetero_config(args):
    """Build {config_key: target_T} from CLI args. Omitted args are not included."""
    config = {}
    for arg_name, key in HETERO_ARG_TO_KEY.items():
        val = getattr(args, arg_name, None)
        if val is not None:
            config[key] = int(val)
    return config


def format_hetero_config_summary(base_T, hetero_config):
    parts = [f"base_T={base_T}"]
    for key in HETERO_CONFIG_KEYS:
        if key in hetero_config:
            parts.append(f"{key}={hetero_config[key]}")
    return ", ".join(parts)


def apply_hetero_t_dynamic(model, hetero_config, base_T, logger):
    """
    Raise FSNeuronDynamic internal T for ops listed in hetero_config.

    hetero_config maps config_key -> target_T. Keys not present keep base_T.
    Each target_T must be > base_T or it is skipped with a warning.
    """
    if not hetero_config:
        logger.info("hetero T: no overrides (all ops use base_T=%d)", base_T)
        return 0

    updated = 0
    for arg_name, key in HETERO_ARG_TO_KEY.items():
        target_T = hetero_config.get(key)
        if target_T is None:
            continue
        if target_T <= base_T:
            logger.warning(
                "%s=%d must be > base_T=%d; skipping %s",
                arg_name,
                target_T,
                base_T,
                key,
            )
            hetero_config.pop(key, None)

    for name, module in model.named_modules():
        config_key, quantizer = resolve_quantizer(name, module)
        if config_key is None or quantizer is None:
            continue
        if not isinstance(quantizer, FSNeuronDynamic):
            logger.warning("skip hetero T (not FSNeuronDynamic): %s", name)
            continue

        target_T = hetero_config.get(config_key, base_T)
        # Legacy hetero_T_norm applies to all RMSNorm sites.
        if config_key in ("in_norm", "post_norm", "model_norm") and "norm" in hetero_config:
            target_T = hetero_config["norm"]
        if target_T <= base_T:
            continue

        old_T = quantizer.T
        old_genotype = list(quantizer.grain_assignment)
        new_genotype = extend_genotype(old_genotype, target_T)
        quantizer.T = target_T
        quantizer.grain_assignment = new_genotype
        updated += 1
        logger.info(
            "hetero T %s: %s T %d->%d genotype %s->%s",
            config_key,
            name,
            old_T,
            target_T,
            old_genotype,
            new_genotype,
        )

    logger.info(
        "hetero T summary [%s]: updated %d quantizers",
        format_hetero_config_summary(base_T, hetero_config),
        updated,
    )
    return updated
