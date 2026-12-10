from phase.phase_util import (
    wrap_to_phase_model,
    register_online_had,
    set_phase_model_time_step,
    get_act_stat,
    set_quant_state,
)
from phase.phase_hetero_t import resolve_quantizer
from phase.phase_layer import phaseSnnLinear, phaseSnnRMSNorm, phaseSnnIdentity
from phase.phase_neuron import FSNeuronDynamic

HETERO_KEY_TO_ABLATION = {
    "q_identity": "q",
    "k_identity": "k",
    "v_identity": "v",
    "silu": "silu",
    "softmax": "softmax",
    "o_proj": "o_proj",
    "down_proj": "down_proj",
    "norm": "norm",
}
ABLATION_OPS = frozenset(HETERO_KEY_TO_ABLATION.values())
VALID_ABLATION_MODES = frozenset({"none", "all", *ABLATION_OPS})


def _make_neuron(args, spike_one=False, tau_mode='dynamic', static_tau=1.0):
    return FSNeuronDynamic(
        T=args.T,
        num_grains=1,
        spike_one=spike_one,
        tau_mode=tau_mode,
        static_tau=static_tau,
    )


def init_input_neuron_dynamic(args, model, logger=None):
    for name, module in model.named_modules():
        if isinstance(module, phaseSnnLinear):
            layer_name = name.split('.')[-1]
            if layer_name in ['q_proj', 'k_proj', 'v_proj', 'up_proj', 'gate_proj'] or 'lm_head' in name:
                continue
            module.use_act_quant = True
            module.input_quantizer = _make_neuron(args, spike_one=args.spike_one)
            logger.info(f'dynamic input activation neuron: set {name}')
        elif isinstance(module, phaseSnnRMSNorm):
            module.use_act_quant = True
            module.output_quantizer = _make_neuron(args, spike_one=args.spike_one)
            logger.info(f'dynamic output activation neuron: set {name}')


def init_out_neuron_dynamic(args, model, logger=None):
    softmax_tau_mode = getattr(args, 'softmax_tau_mode', 'static')
    softmax_static_tau = getattr(args, 'softmax_static_tau', 1.0)

    for name, module in model.named_modules():
        if not isinstance(module, phaseSnnIdentity):
            continue

        module.use_act_quant = True
        if 'softmax_Identity' in name:
            module.input_quantizer = _make_neuron(
                args,
                spike_one=False,
                tau_mode=softmax_tau_mode,
                static_tau=softmax_static_tau,
            )
        elif 'q_Identity' in name:
            module.input_quantizer = _make_neuron(args, spike_one=args.spike_one)
        else:
            module.input_quantizer = _make_neuron(args, spike_one=args.spike_one)

        logger.info(f'dynamic input identity neuron: set {name}')


def force_dynamic_tau(model):
    """Set tau_mode='dynamic' on every FSNeuronDynamic quantizer."""
    for module in model.modules():
        for attr in ("input_quantizer", "output_quantizer"):
            q = getattr(module, attr, None)
            if isinstance(q, FSNeuronDynamic):
                q.tau_mode = "dynamic"


def apply_neuron_ablation(model, mode, logger=None):
    """
    Pattern A: init all neurons first, then toggle use_act_quant per op-group.

    mode: 'none' | 'all' | one of ABLATION_OPS (single op on, rest off)
    Returns: {op: enabled_module_count}
    """
    if mode not in VALID_ABLATION_MODES:
        raise ValueError(f"invalid ablation mode {mode!r}; expected one of {sorted(VALID_ABLATION_MODES)}")

    if mode == "all":
        enabled_ops = ABLATION_OPS
    elif mode == "none":
        enabled_ops = frozenset()
    else:
        enabled_ops = frozenset({mode})

    enabled_counts = {op: 0 for op in sorted(ABLATION_OPS)}
    total_modules = 0

    for name, module in model.named_modules():
        config_key, _ = resolve_quantizer(name, module, require_active=False)
        if config_key is None:
            continue
        op = HETERO_KEY_TO_ABLATION[config_key]
        on = op in enabled_ops
        module.use_act_quant = on
        if on:
            enabled_counts[op] += 1
        total_modules += 1

    if logger is not None:
        logger.info(
            "neuron ablation mode=%s: %d quantizer sites, enabled_counts=%s",
            mode,
            total_modules,
            enabled_counts,
        )

    return enabled_counts
