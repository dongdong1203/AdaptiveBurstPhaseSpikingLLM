import torch
import torch.nn as nn
import sys
from quantize.quantizer import round_ste, clamp_ste, floor_ste
rate_list = []

class _HeavisideSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, beta: float):
        ctx.save_for_backward(x); ctx.beta = beta
        return (x > 0).to(x.dtype)
    @staticmethod
    def backward(ctx, grad_out):
        # print("here")
        (x,) = ctx.saved_tensors; beta = ctx.beta
        sig = torch.sigmoid(beta * x)
        return grad_out * (beta * sig * (1 - sig)), None


def heaviside_ste(x, beta=10.0):
    return _HeavisideSTE.apply(x, beta)


def _spike_tensor_sum(spikes: torch.Tensor) -> int:
    """Sum spike counts in int64 (bf16/fp16 .sum() overflows on large tensors)."""
    return int(spikes.detach().round().to(dtype=torch.int64).sum().item())


class FSNeuron(nn.Module):
    def __init__(self, T: int, quantized_shape, quantized_item_stat, num_grains: int = 1, beta : float = 1.0, genotype : list = None, neuron_d : torch.Tensor = None, tau : float = 1.0, neuron_h : torch.Tensor = None, neuron_theta : torch.Tensor = None, neuron_v0 : float = 0.0, spike_one: bool = False):
        """
        Args:
            T: total number of timesteps
            num_grains: number of grains (default 2)
        """
        super().__init__()
        self.T = T
        self.num_grains = num_grains
        
        if neuron_d is not None:
            self.d = nn.Parameter(neuron_d)
            self.tau = nn.Parameter(torch.Tensor([tau]))
            self.h = nn.Parameter(neuron_h)
            self.theta = nn.Parameter(neuron_theta) 
        else:
            self.d = nn.Parameter(torch.ones(num_grains)*2)
            self.tau = None
            self.group_size = quantized_shape[-1]
            self.find_activation_quant_param(quantized_item_stat)
            genotype = [0] * self.T
            self.h = nn.Parameter(torch.ones(num_grains)*2)
            self.theta = nn.Parameter(torch.ones(num_grains)*2) 

        self.beta = beta
        
        self.grain_assignment = self._assign_grains(genotype)

        self.v = None

        # self.v0 = nn.Parameter(torch.Tensor([neuron_v0])) 
        self.v0 = nn.Parameter(torch.Tensor([0.5 * self.tau* 2**(-self.T)]))

        self.spike_one = spike_one
    
    def extra_repr(self):
        return f"T={self.T}, num_grains={self.num_grains}"
        # return f"T={self.T}, num_grains={self.num_grains}, grain={self.grain_assignment}, \ntau={self.tau}, \nd={self.d}, \nh={self.h}, \ntheta={self.theta}, \nv0={self.v0}"
    
    def _heaviside_ste(self, x, beta=10.0):
        return _HeavisideSTE.apply(x, beta)

    def _assign_grains(self, genotype=None):
        assignment = []
        steps_per_grain = self.T // self.num_grains
        remainder = self.T % self.num_grains
          
        if genotype is not None:
            assignment = genotype
            return assignment
        else:
            return [0, 0, 0, 0, 0, 0, 0, 0]

    def get_grain_power(self, t: int, mode='d'):
        grain_idx = self.grain_assignment[t]
        grain_start = 0
        position_in_grain = t - grain_start

        if mode == 'd':
            return torch.pow(self.d[grain_idx], -(position_in_grain + 1)) * self.tau
        if mode == 'h':
            return torch.pow(self.h[grain_idx], -(position_in_grain + 1)) * self.tau
        if mode == 'theta':
            return torch.pow(self.theta[grain_idx], -(position_in_grain + 1)) * self.tau
    
    def forward(self, x, spikes: torch.Tensor = None, return_spikes: bool = False):
        T, bs, n, dim1 = x.shape
        y = []

        if spikes is None and x is not None:
            self.v = torch.zeros(x.shape[1:], dtype=x.dtype, device=x.device)
            # for t in range(self.T):
            #     self.v = self.v + x[t, ...]
            for t in range(1):
                self.v = self.v + x[t, ...]
            v_sign = torch.sign(self.v)
            
            # device = next(self.parameters()).device
            self.v = self.v.abs() + self.v0.to(x.device)
            # self.v = self.v.abs() + self.v0
            # self.v = torch.zeros(x.shape[1:], dtype=x.dtype, device=x.device) + self.v0

            spikes = []
            for t in range(self.T):
                # self.v = self.v + x[t, ...]
                h = self.get_grain_power(t, mode='h')
                theta = self.get_grain_power(t, mode='theta')
                s_t = self._heaviside_ste(self.v - theta, self.beta)
                spikes.append(s_t)
                self.v = self.v - h * s_t
            spikes = torch.stack(spikes, dim=0).reshape(self.T, bs, n, dim1)

            if self.spike_one:
                nonzero_mask = (spikes != 0)
                cumsum_mask = torch.cumsum(nonzero_mask.int(), dim=0)
                first_nonzero_mask = ((cumsum_mask <= 2) & nonzero_mask)
                spikes = spikes * first_nonzero_mask

        for t in range(self.T):
            d = self.get_grain_power(t, mode='d')
            y.append(v_sign * d * spikes[t])  

        if spikes is not None:
            self.last_spike_sum = _spike_tensor_sum(spikes)
        y = torch.stack(y, dim=0).sum(0).reshape(T, bs, n, dim1)
        # nonzero_count = torch.count_nonzero(y)
        # total_count = y.numel()
        # ratio = nonzero_count / total_count
        # rate_list.append(float(ratio))
        if return_spikes:
            return y, spikes
        return y

    def find_activation_quant_param(self, quantized_item_stat):
        x = quantized_item_stat.reshape(-1,self.group_size)
        xmax = x.amax([-1], keepdim=True)   
        # scale = 2*xmax/(2**self.n_bits-1)
        # scale = 2*xmax/(2**self.n_bits)
        # scale = scale.clamp(min=5e-4, max=1e4)
        self.tau = float(xmax)


def _extend_grain_assignment(assignment, new_T):
    """Stretch grain assignment to new_T (mirrors phase_hetero_t.extend_genotype)."""
    assignment = list(assignment)
    old_T = len(assignment)
    if new_T <= old_T:
        return assignment[:new_T]
    if new_T % old_T == 0:
        repeat = new_T // old_T
        return [g for g in assignment for _ in range(repeat)]
    return [assignment[min(int(i * old_T / new_T), old_T - 1)] for i in range(new_T)]


def run_fsneuron_dynamic_spike(x, neuron, override_T=None, update_state=False):
    """
    Run FSNeuronDynamic spike encoding and decode.

    Args:
        x: (T_in, bs, n, dim1) input activations
        neuron: FSNeuronDynamic instance
        override_T: spike steps for offline T-sweep (default: neuron.T)
        update_state: if True, write neuron.v during encoding (forward path)

    Returns:
        y: (T_in, bs, n, dim1) reconstructed output
        spikes: (spike_T, bs, n, dim1)
        v_end: (bs, n, dim1) residual membrane after spike loop
        v_init: (bs, n, dim1) initial membrane (|x| + v0)
    """
    T_in, bs, n, dim1 = x.shape
    spike_T = neuron.T if override_T is None else override_T
    tau = neuron._compute_tau(x)
    v0 = 0.5 * tau * 2 ** (-spike_T)

    grain_assignment = neuron.grain_assignment
    if len(grain_assignment) < spike_T:
        grain_assignment = _extend_grain_assignment(grain_assignment, spike_T)

    def _grain_power(t, mode):
        grain_idx = grain_assignment[t]
        position_in_grain = t
        if mode == 'd':
            return torch.pow(neuron.d[grain_idx], -(position_in_grain + 1)) * tau
        if mode == 'h':
            return torch.pow(neuron.h[grain_idx], -(position_in_grain + 1)) * tau
        return torch.pow(neuron.theta[grain_idx], -(position_in_grain + 1)) * tau

    v = torch.zeros(x.shape[1:], dtype=x.dtype, device=x.device)
    v = v + x[0, ...]
    v_sign = torch.sign(v)
    v = v.abs() + v0
    v_init = v.clone()

    spikes = []
    for t in range(spike_T):
        h = _grain_power(t, 'h')
        theta = _grain_power(t, 'theta')
        s_t = neuron._heaviside_ste(v - theta, neuron.beta)
        spikes.append(s_t)
        v = v - h * s_t
    v_end = v
    if update_state:
        neuron.v = v_end

    spikes = torch.stack(spikes, dim=0).reshape(spike_T, bs, n, dim1)

    if neuron.spike_one:
        nonzero_mask = (spikes != 0)
        cumsum_mask = torch.cumsum(nonzero_mask.int(), dim=0)
        first_nonzero_mask = ((cumsum_mask <= 2) & nonzero_mask)
        spikes = spikes * first_nonzero_mask

    y_parts = []
    for t in range(spike_T):
        d = _grain_power(t, 'd')
        y_parts.append(v_sign * d * spikes[t])
    y = torch.stack(y_parts, dim=0).sum(0).reshape(T_in, bs, n, dim1)
    return y, spikes, v_end, v_init


def run_fsneuron_burst_dynamic_spike(x, neuron, override_T=None, update_state=False):
    """
    Run burst-enabled dynamic phase neuron spike encoding and decode.

    Differences vs run_fsneuron_dynamic_spike:
      - spike per step is integer-valued in [0, c_max] (burst count)
      - tau is dynamic and may be scaled by alpha inside neuron._compute_tau()
      - v0 correction can be enabled/disabled via neuron.v0_correction
    """
    T_in, bs, n, dim1 = x.shape
    spike_T = neuron.T if override_T is None else override_T
    tau = neuron._compute_tau(x)
    v0 = 0.5 * tau * 2 ** (-spike_T) if neuron.v0_correction else torch.zeros_like(tau)

    grain_assignment = neuron.grain_assignment
    if len(grain_assignment) < spike_T:
        grain_assignment = _extend_grain_assignment(grain_assignment, spike_T)

    def _grain_power(t, mode):
        grain_idx = grain_assignment[t]
        position_in_grain = t
        if mode == "d":
            return torch.pow(neuron.d[grain_idx], -(position_in_grain + 1)) * tau
        if mode == "h":
            return torch.pow(neuron.h[grain_idx], -(position_in_grain + 1)) * tau
        return torch.pow(neuron.theta[grain_idx], -(position_in_grain + 1)) * tau

    v = torch.zeros(x.shape[1:], dtype=x.dtype, device=x.device)
    v = v + x[0, ...]
    v_sign = torch.sign(v)
    v = v.abs() + v0
    v_init = v.clone()

    spikes = []
    for t in range(spike_T):
        h = _grain_power(t, "h")
        theta = _grain_power(t, "theta")
        # burst count in [0, c_max]
        # NOTE: theta should be > 0 given tau>=tau_min and fixed_theta>0.
        s_t = torch.floor(v / theta).clamp(min=0, max=neuron.c_max).to(dtype=x.dtype)
        spikes.append(s_t)
        v = v - h * s_t

    v_end = v
    if update_state:
        neuron.v = v_end

    spikes = torch.stack(spikes, dim=0).reshape(spike_T, bs, n, dim1)

    if neuron.spike_one:
        nonzero_mask = (spikes != 0)
        cumsum_mask = torch.cumsum(nonzero_mask.int(), dim=0)
        first_nonzero_mask = ((cumsum_mask <= 2) & nonzero_mask)
        spikes = spikes * first_nonzero_mask

    y_parts = []
    for t in range(spike_T):
        d = _grain_power(t, "d")
        y_parts.append(v_sign * d * spikes[t])
    y = torch.stack(y_parts, dim=0).sum(0).reshape(T_in, bs, n, dim1)
    return y, spikes, v_end, v_init


class FSNeuronDynamic(nn.Module):
    def __init__(
        self,
        T: int,
        num_grains: int = 1,
        beta: float = 1.0,
        genotype: list = None,
        spike_one: bool = False,
        tau_mode: str = 'dynamic',
        static_tau: float = 1.0,
        tau_min: float = 5e-4,
        fixed_d: float = 2.0,
        fixed_h: float = 2.0,
        fixed_theta: float = 2.0,
    ):
        super().__init__()
        self.T = T
        self.num_grains = num_grains
        self.d = nn.Parameter(torch.ones(num_grains) * fixed_d, requires_grad=False)
        self.h = nn.Parameter(torch.ones(num_grains) * fixed_h, requires_grad=False)
        self.theta = nn.Parameter(torch.ones(num_grains) * fixed_theta, requires_grad=False)

        self.beta = beta
        self.spike_one = spike_one
        self.tau_mode = tau_mode
        self.static_tau = static_tau
        self.tau_min = tau_min

        if genotype is None:
            genotype = [0] * self.T
        self.grain_assignment = self._assign_grains(genotype)
        self.v = None

    def extra_repr(self):
        return f"T={self.T}, tau_mode={self.tau_mode}"
        # return (
        #     f"T={self.T}, num_grains={self.num_grains}, grain={self.grain_assignment}, "
        #     f"tau_mode={self.tau_mode}, static_tau={self.static_tau}, "
        #     f"d={self.d}, h={self.h}, theta={self.theta}"
        # )

    def _heaviside_ste(self, x, beta=10.0):
        return _HeavisideSTE.apply(x, beta)

    def _assign_grains(self, genotype=None):
        if genotype is not None:
            return genotype
        return [0, 0, 0, 0, 0, 0, 0, 0]

    def _compute_tau(self, x):
        if self.tau_mode == 'static':
            tau = torch.full(
                (x.shape[1], x.shape[2], 1),
                self.static_tau,
                device=x.device,
                dtype=x.dtype,
            )
        else:
            tau = x[0].abs().amax(dim=-1, keepdim=True).detach().clamp(min=self.tau_min)
        return tau

    def get_grain_power(self, t: int, tau, mode='d'):
        grain_idx = self.grain_assignment[t]
        position_in_grain = t

        if mode == 'd':
            return torch.pow(self.d[grain_idx], -(position_in_grain + 1)) * tau
        if mode == 'h':
            return torch.pow(self.h[grain_idx], -(position_in_grain + 1)) * tau
        if mode == 'theta':
            return torch.pow(self.theta[grain_idx], -(position_in_grain + 1)) * tau

    def forward(self, x, spikes: torch.Tensor = None, return_spikes: bool = False):
        if spikes is None and x is not None:
            y, spikes, _, _ = run_fsneuron_dynamic_spike(
                x, self, override_T=None, update_state=True
            )
            # For spike/energy accounting (hook-friendly).
            self.last_spike_sum = _spike_tensor_sum(spikes)
        else:
            T, bs, n, dim1 = x.shape
            tau = self._compute_tau(x)
            v_sign = torch.sign(x[0])
            y_parts = []
            for t in range(self.T):
                d = self.get_grain_power(t, tau, mode='d')
                y_parts.append(v_sign * d * spikes[t])
            y = torch.stack(y_parts, dim=0).sum(0).reshape(T, bs, n, dim1)
            self.last_spike_sum = _spike_tensor_sum(spikes)

        if return_spikes:
            return y, spikes
        return y


class FSNeuronBurstDynamic(nn.Module):
    """
    Burst-enabled phase neuron with dynamic tau.

    - tau: dynamic (max|x|) scaled by alpha, optionally static (for ablation parity)
    - spike: burst count per step in [0, c_max]
    - v0_correction: if True, adds v0 = 0.5 * tau * 2^{-T} to |x| (matches current FSNeuronDynamic)
    """

    def __init__(
        self,
        T: int,
        num_grains: int = 1,
        beta: float = 1.0,
        genotype: list = None,
        spike_one: bool = False,
        tau_mode: str = "dynamic",
        static_tau: float = 1.0,
        tau_min: float = 5e-4,
        fixed_d: float = 2.0,
        fixed_h: float = 2.0,
        fixed_theta: float = 2.0,
        alpha: float = 1.0,
        c_max: int = 1,
        v0_correction: bool = True,
    ):
        super().__init__()
        self.T = T
        self.num_grains = num_grains
        self.d = nn.Parameter(torch.ones(num_grains) * fixed_d, requires_grad=False)
        self.h = nn.Parameter(torch.ones(num_grains) * fixed_h, requires_grad=False)
        self.theta = nn.Parameter(torch.ones(num_grains) * fixed_theta, requires_grad=False)

        self.beta = beta
        self.spike_one = spike_one
        self.tau_mode = tau_mode
        self.static_tau = static_tau
        self.tau_min = tau_min

        self.alpha = float(alpha)
        self.c_max = int(c_max)
        self.v0_correction = bool(v0_correction)

        if genotype is None:
            genotype = [0] * self.T
        self.grain_assignment = self._assign_grains(genotype)
        self.v = None

    def extra_repr(self):
        return (
            f"T={self.T}, tau_mode={self.tau_mode}, alpha={self.alpha}, "
            f"c_max={self.c_max}, v0_correction={self.v0_correction}"
        )

    def _assign_grains(self, genotype=None):
        if genotype is not None:
            return genotype
        return [0, 0, 0, 0, 0, 0, 0, 0]

    def _compute_tau(self, x):
        if self.tau_mode == "static":
            tau = torch.full(
                (x.shape[1], x.shape[2], 1),
                self.static_tau,
                device=x.device,
                dtype=x.dtype,
            )
        else:
            tau = x[0].abs().amax(dim=-1, keepdim=True).detach().clamp(min=self.tau_min)
        return tau * self.alpha

    def get_grain_power(self, t: int, tau, mode="d"):
        grain_idx = self.grain_assignment[t]
        position_in_grain = t

        if mode == "d":
            return torch.pow(self.d[grain_idx], -(position_in_grain + 1)) * tau
        if mode == "h":
            return torch.pow(self.h[grain_idx], -(position_in_grain + 1)) * tau
        if mode == "theta":
            return torch.pow(self.theta[grain_idx], -(position_in_grain + 1)) * tau

    def forward(self, x, spikes: torch.Tensor = None, return_spikes: bool = False):
        if spikes is None and x is not None:
            y, spikes, _, _ = run_fsneuron_burst_dynamic_spike(
                x, self, override_T=None, update_state=True
            )
            # For spike/energy accounting (hook-friendly).
            self.last_spike_sum = _spike_tensor_sum(spikes)
        else:
            T, bs, n, dim1 = x.shape
            tau = self._compute_tau(x)
            v_sign = torch.sign(x[0])
            y_parts = []
            for t in range(self.T):
                d = self.get_grain_power(t, tau, mode="d")
                y_parts.append(v_sign * d * spikes[t])
            y = torch.stack(y_parts, dim=0).sum(0).reshape(T, bs, n, dim1)
            self.last_spike_sum = _spike_tensor_sum(spikes)

        if return_spikes:
            return y, spikes
        return y


def _normalize_perstep_list(values, T: int, *, cast=float):
    """Broadcast scalar or length-1 list to length T; pad/truncate longer lists."""
    if isinstance(values, (int, float)):
        return [cast(values)] * T
    lst = [cast(v) for v in values]
    if len(lst) == 1:
        return lst * T
    if len(lst) < T:
        lst = lst + [lst[-1]] * (T - len(lst))
    return lst[:T]


def _extend_perstep_list(lst, new_T: int):
    """Extend per-step list to new_T by repeating the last entry."""
    lst = list(lst)
    if new_T <= len(lst):
        return lst[:new_T]
    while len(lst) < new_T:
        lst.append(lst[-1])
    return lst


def run_fsneuron_burst_perstep_spike(x, neuron, override_T=None, update_state=False):
    """
    Per-step burst phase neuron: optional per-timestep c_max_list and base_list.

    When base_list is set, weights use base_list[t]^-(t+1) * tau for d/h/theta.
    Otherwise falls back to grain-based powers (same as FSNeuronBurstDynamic).
    """
    T_in, bs, n, dim1 = x.shape
    spike_T = neuron.T if override_T is None else override_T
    tau = neuron._compute_tau(x)
    v0 = 0.5 * tau * 2 ** (-spike_T) if neuron.v0_correction else torch.zeros_like(tau)

    grain_assignment = neuron.grain_assignment
    if len(grain_assignment) < spike_T:
        grain_assignment = _extend_grain_assignment(grain_assignment, spike_T)

    c_max_list = _extend_perstep_list(neuron.c_max_list, spike_T)
    base_list = (
        _extend_perstep_list(neuron.base_list, spike_T)
        if neuron.base_list is not None
        else None
    )

    def _step_power(t, mode):
        if base_list is not None:
            base = base_list[t]
            return torch.pow(
                torch.tensor(base, device=tau.device, dtype=tau.dtype),
                -(t + 1),
            ) * tau
        grain_idx = grain_assignment[t]
        position_in_grain = t
        if mode == "d":
            return torch.pow(neuron.d[grain_idx], -(position_in_grain + 1)) * tau
        if mode == "h":
            return torch.pow(neuron.h[grain_idx], -(position_in_grain + 1)) * tau
        return torch.pow(neuron.theta[grain_idx], -(position_in_grain + 1)) * tau

    v = torch.zeros(x.shape[1:], dtype=x.dtype, device=x.device)
    v = v + x[0, ...]
    v_sign = torch.sign(v)
    v = v.abs() + v0
    v_init = v.clone()

    spikes = []
    for t in range(spike_T):
        h = _step_power(t, "h")
        theta = _step_power(t, "theta")
        c_max_t = c_max_list[t]
        s_t = torch.floor(v / theta).clamp(min=0, max=c_max_t).to(dtype=x.dtype)
        spikes.append(s_t)
        v = v - h * s_t

    v_end = v
    if update_state:
        neuron.v = v_end

    spikes = torch.stack(spikes, dim=0).reshape(spike_T, bs, n, dim1)

    if neuron.spike_one:
        nonzero_mask = spikes != 0
        cumsum_mask = torch.cumsum(nonzero_mask.int(), dim=0)
        first_nonzero_mask = (cumsum_mask <= 2) & nonzero_mask
        spikes = spikes * first_nonzero_mask

    y_parts = []
    for t in range(spike_T):
        d = _step_power(t, "d")
        y_parts.append(v_sign * d * spikes[t])
    y = torch.stack(y_parts, dim=0).sum(0).reshape(T_in, bs, n, dim1)
    return y, spikes, v_end, v_init


class FSNeuronBurstPerStep(nn.Module):
    """
    Per-step burst phase neuron with dynamic tau.

    - c_max: scalar or per-timestep list (burst cap per step)
    - base_list: optional per-timestep radix base for d/h/theta weights
    - alpha: scales dynamic tau (clip level)
    """

    def __init__(
        self,
        T: int,
        num_grains: int = 1,
        beta: float = 1.0,
        genotype: list = None,
        spike_one: bool = False,
        tau_mode: str = "dynamic",
        static_tau: float = 1.0,
        tau_min: float = 5e-4,
        fixed_d: float = 2.0,
        fixed_h: float = 2.0,
        fixed_theta: float = 2.0,
        alpha: float = 1.0,
        c_max=1,
        base_list=None,
        v0_correction: bool = True,
    ):
        super().__init__()
        self.T = T
        self.num_grains = num_grains
        self.d = nn.Parameter(torch.ones(num_grains) * fixed_d, requires_grad=False)
        self.h = nn.Parameter(torch.ones(num_grains) * fixed_h, requires_grad=False)
        self.theta = nn.Parameter(torch.ones(num_grains) * fixed_theta, requires_grad=False)

        self.beta = beta
        self.spike_one = spike_one
        self.tau_mode = tau_mode
        self.static_tau = static_tau
        self.tau_min = tau_min

        self.alpha = float(alpha)
        if isinstance(c_max, (list, tuple)):
            self.c_max_list = _normalize_perstep_list(c_max, T, cast=int)
        else:
            self.c_max_list = [int(c_max)] * T
        self.c_max = max(self.c_max_list)

        if base_list is None:
            self.base_list = None
        elif isinstance(base_list, (list, tuple)):
            self.base_list = _normalize_perstep_list(base_list, T, cast=float)
        else:
            self.base_list = [float(base_list)] * T

        self.v0_correction = bool(v0_correction)

        if genotype is None:
            genotype = [0] * self.T
        self.grain_assignment = self._assign_grains(genotype)
        self.v = None

    def extra_repr(self):
        base_repr = self.base_list if self.base_list is not None else "grain"
        return (
            f"T={self.T}, tau_mode={self.tau_mode}, alpha={self.alpha}, "
            f"c_max_list={self.c_max_list}, base_list={base_repr}, "
            f"v0_correction={self.v0_correction}"
        )

    def _assign_grains(self, genotype=None):
        if genotype is not None:
            return genotype
        return [0, 0, 0, 0, 0, 0, 0, 0]

    def _compute_tau(self, x):
        if self.tau_mode == "static":
            tau = torch.full(
                (x.shape[1], x.shape[2], 1),
                self.static_tau,
                device=x.device,
                dtype=x.dtype,
            )
        else:
            tau = x[0].abs().amax(dim=-1, keepdim=True).detach().clamp(min=self.tau_min)
        return tau * self.alpha

    def get_grain_power(self, t: int, tau, mode="d"):
        if self.base_list is not None:
            base = self.base_list[min(t, len(self.base_list) - 1)]
            return torch.pow(
                torch.tensor(base, device=tau.device, dtype=tau.dtype),
                -(t + 1),
            ) * tau
        grain_idx = self.grain_assignment[t]
        position_in_grain = t
        if mode == "d":
            return torch.pow(self.d[grain_idx], -(position_in_grain + 1)) * tau
        if mode == "h":
            return torch.pow(self.h[grain_idx], -(position_in_grain + 1)) * tau
        if mode == "theta":
            return torch.pow(self.theta[grain_idx], -(position_in_grain + 1)) * tau

    def forward(self, x, spikes: torch.Tensor = None, return_spikes: bool = False):
        if spikes is None and x is not None:
            y, spikes, _, _ = run_fsneuron_burst_perstep_spike(
                x, self, override_T=None, update_state=True
            )
            self.last_spike_sum = _spike_tensor_sum(spikes)
        else:
            T, bs, n, dim1 = x.shape
            tau = self._compute_tau(x)
            v_sign = torch.sign(x[0])
            y_parts = []
            for t in range(self.T):
                d = self.get_grain_power(t, tau, mode="d")
                y_parts.append(v_sign * d * spikes[t])
            y = torch.stack(y_parts, dim=0).sum(0).reshape(T, bs, n, dim1)
            self.last_spike_sum = _spike_tensor_sum(spikes)

        if return_spikes:
            return y, spikes
        return y


class LMHTNeuron(nn.Module):
    def __init__(self, L: int, ori, T=2, avg=True, initv=0.5):
        super(LMHTNeuron, self).__init__()
        self.scale = nn.Parameter(ori.scale, requires_grad=True)
        # self.register_parameter('scale', ori.scale)
        if ori.zero_point is not None:
            self.zero_point = nn.Parameter(ori.zero_point, requires_grad=True)
        self.v = None
        self.avg = avg
        # self.act = MultiLevelFunction.apply
        self.T = T
        self.L = L
        self.quantized_shape = ori.quantized_shape
        self.group_size = ori.group_size
        self.mode = ori.mode
        self.asym = ori.asym
        self.disable_zero_point_in_sym = ori.disable_zero_point_in_sym
        self.activation_clipping = ori.activation_clipping
        self.enable = True
        self.qmin = ori.qmin
        self.qmax = ori.qmax
        self.initv = nn.Parameter(torch.tensor(initv))
        
        self.ori = ori  # original quantizer params for SNN-to-ANN conversion

    def forward(self, x: torch.Tensor):
        """
        x: (TB, lenSeq, dim)
        """
        scale = clamp_ste(self.scale, 5e-4, 1e4)
        if self.asym or not self.disable_zero_point_in_sym:
            round_zero_point = clamp_ste(round_ste(self.zero_point), self.qmin, self.qmax) if self.zero_point is not None else None
        if self.asym:
            T, bs, n, dim1 = x.shape
            x_reshaped = x.reshape( T, bs, n, -1, self.group_size)
            self.v = torch.ones_like(x_reshaped[ 0, ...]) * scale * self.initv
            # self.v = torch.ones_like(x_reshaped[ 0, ...]) * scale * 0.5
            # self.v = self.v + torch.ones_like(x_reshaped[ 0, ...]) * self.initv
            I_z = round_zero_point / self.T
            I_z = I_z * scale
            spike_pot = []
            if self.avg: 
                x_s = x_reshaped.sum(dim=0) + round_zero_point * scale
                max_val = self.qmax * scale
                min_val = torch.zeros_like(max_val)
                x_s = torch.clamp(x_s, min_val, max_val)
                # x_s = clamp_ste(x_s, min_val, max_val)
                x_tmp = x_s / self.T
            for t in range(self.T):
                # max_val = self.L * scale
                # min_val = torch.zeros_like(max_val)
                # x_tmp = torch.clamp(x_reshaped[t, ...].add(I_z), min_val, max_val)
                # x_tmp = torch.clamp(x_tmp, min_val, max_val)
                if not self.avg:
                    x_tmp = x_reshaped[t, ...] + I_z
                self.v = self.v + x_tmp
                output = floor_ste(self.v / scale)
                output = output.clamp(0, self.L)
                output = output * scale
                # output = self.act(self.v, scale, self.L)
                self.v = self.v - output
                output = output - I_z
                # self.v = self.v.clamp(min=min_val, max=max_val-1e-4)
                # self.v = self.v.clamp(0, self.L*scale-1e-4)
                spike_pot.append(output)
            spike_pot = torch.stack(spike_pot, dim=0)
            if self.group_size:
                spike_pot = spike_pot.reshape(T, bs, n, dim1)
        else:
            T, bs, n, dim1 = x.shape
            x_reshaped = x.reshape(T, bs, n, -1, self.group_size)
            self.v = torch.ones_like(x_reshaped[ 0, ...]).mul(scale)*self.initv
            # self.v = torch.ones_like(x_reshaped[ 0, ...]) * scale * 0.5
            # self.v = self.v + torch.ones_like(x_reshaped[ 0, ...]) *  self.initv
            I_z = (self.L * T + 1) * scale / 2
            spike_pot = []
            if self.avg:
                x_s = x_reshaped.sum(dim=0)
                max_val = self.qmax * scale
                min_val = self.qmin * scale
                x_s = torch.clamp(x_s, min_val, max=max_val)
                # x_s = clamp_ste(x_s, min_val, max_val)
                x_tmp = x_s / self.T
            for t in range(self.T):
                if not self.avg:
                    x_tmp = x_reshaped[t, ...]
                self.v = self.v.add(x_tmp.add(I_z / self.T))
                # output = self.act(self.v, scale, self.L)
                output = floor_ste(self.v / scale)
                output = output.clamp(0, self.L)  # hard clamp; clamp_ste hurts training loss badly
                # output = clamp_ste(output, 0, self.L)
                output = output * scale
                
                self.v = self.v - output
                # output = output.sub(I_z / self.T)
                output = output - (I_z / self.T)
                spike_pot.append(output)
            spike_pot = torch.stack(spike_pot, dim=0)
            if self.group_size:
                spike_pot = spike_pot.reshape(T, bs, n, dim1)

        return spike_pot