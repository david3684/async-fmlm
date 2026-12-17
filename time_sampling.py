"""Inverse-CDF time samplers; uniforms come from the caller's DDP sampler."""
import math

import torch


def sample_flow_times(self, B, current_accumulation_step=None):
    """Native global clocks and split; preserve RNG order and DDP stratification."""
    algo = self.config.algo
    # The original FMLM names are canonical.  The FMLM+ names remain readable
    # so old checkpoints and saved Hydra configs continue to load.
    offdiagonal_sampling = getattr(
        algo, 'offdiagonal_sampling', getattr(algo, 'time_sampling', None))
    set_midpoint = getattr(
        algo, 'set_midpoint', getattr(algo, 'midpoint_mode', 'midpoint'))
    boundary_value = getattr(algo, 'add_boundary', True)
    if isinstance(boundary_value, str):
        if boundary_value not in ('fixed', 'none'):
            raise ValueError(f'Unknown add_boundary={boundary_value!r}')
        add_boundary = boundary_value == 'fixed'
    else:
        add_boundary = bool(boundary_value)
    if offdiagonal_sampling is None:
        raise ValueError('algo.offdiagonal_sampling must be configured')

    tau_diag = self._sample_t_interval(B, current_accumulation_step,
                                       t_min=self.t_min, t_max=self.t_max)
    if self.config.algo.diagonal_fraction == 1.0:
        # Diagonal-only training has no off-diagonal categories to split.
        return (tau_diag, tau_diag, tau_diag,
                torch.arange(B, device=self.device),
                torch.empty(0, dtype=torch.long, device=self.device))
    if offdiagonal_sampling == 'logit_normal_trunc':
        from time_sampling import sample_logit_normal_trunc
        if self.t_min != 0.0 or self.t_max != 1.0:
            raise ValueError('logit_normal_trunc requires t_min=0 and t_max=1')
        uniform_t = self._sample_t_interval(B, current_accumulation_step,
                                           t_min=0., t_max=1.)
        uniform_s = self._sample_t_interval(B, current_accumulation_step,
                                           t_min=0., t_max=1.)
        cfg = self.config.algo
        tau_s_offdiag, tau_t_offdiag = sample_logit_normal_trunc(
            uniform_s, uniform_t,
            mu_s=getattr(cfg, 'time_mu_s', -2.5),
            sigma_s=getattr(cfg, 'time_sigma_s', 1.0),
            mu_t=getattr(cfg, 'time_mu_t', -1.0),
            sigma_t=getattr(cfg, 'time_sigma_t', 1.0))
    elif offdiagonal_sampling == "uniform_diff":
        tau_d_offdiag = self._sample_t_interval(
            B, current_accumulation_step, t_min=self.t_min, t_max=self.t_max)
        tau_s_offdiag = self._sample_t_interval(
            B, current_accumulation_step, t_min=self.t_min, t_max=self.t_max)
        tau_s_offdiag = tau_s_offdiag * (1 - tau_d_offdiag)
        tau_t_offdiag = tau_s_offdiag + tau_d_offdiag

    else:
        raise ValueError(
            f"Unknown offdiagonal_sampling: {offdiagonal_sampling}")

    idx_diag, idx_offdiag_bndry, idx_offdiag = self._get_split_indices(
        B, current_accumulation_step,
        ratios=(algo.diagonal_fraction,
                ((1.0 - algo.diagonal_fraction) * (1.0 / algo.boundary_prob)
                 if add_boundary else 0.0)))
    tau_s = torch.zeros(B, device=self.device)
    tau_t = torch.zeros(B, device=self.device)
    tau_s[idx_diag] = tau_diag[idx_diag]
    tau_s[idx_offdiag_bndry] = 0.0
    tau_s[idx_offdiag] = tau_s_offdiag[idx_offdiag]
    tau_t[idx_diag] = tau_diag[idx_diag]
    tau_t[idx_offdiag_bndry] = 1.0
    tau_t[idx_offdiag] = tau_t_offdiag[idx_offdiag]

    tau_s = torch.clamp(tau_s, 0.0, 1.0)
    tau_t = torch.clamp(tau_t, 0.0, 1.0)

    idx_offdiag = torch.cat([idx_offdiag, idx_offdiag_bndry])

    if set_midpoint == 'midpoint':
        tau_u = 0.5 * (tau_s + tau_t)
    else:
        raise ValueError(f'Unknown set_midpoint: {set_midpoint}')
    return tau_s, tau_u, tau_t, idx_diag, idx_offdiag


def truncated_normal_from_uniform(uniform, upper, mean, std):
    """Normal(mean, std) conditioned on value < upper (no rejection loop).

    Float64 CDF arithmetic avoids cancellation in the normal's lower tail.
    mean/std describe the underlying normal, not the resulting time variable.
    """
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError('Normal mean must be finite and std finite and positive')
    u = uniform.double().clamp(torch.finfo(torch.float64).eps,
                               1 - torch.finfo(torch.float64).eps)
    cdf_upper = .5 * torch.erfc(-(upper.double() - mean) / (std * math.sqrt(2)))
    probability = (u * cdf_upper).clamp(torch.finfo(torch.float64).tiny,
                                       1 - torch.finfo(torch.float64).eps)
    return mean + std * torch.special.ndtri(probability)


def sample_logit_normal_trunc(uniform_s, uniform_t, *, mu_s=-2.5,
                             sigma_s=1.0, mu_t=-1.0, sigma_t=1.0):
    """Draw t ~ logit-normal, then s ~ logit-normal conditioned on s < t.

    Not sorting or clamping independently drawn times: the t marginal is
    preserved. Endpoint guards only address floating-point rounding.
    """
    upper = torch.full_like(uniform_t, float('inf'), dtype=torch.float64)
    z_t = truncated_normal_from_uniform(uniform_t, upper, mu_t, sigma_t)
    z_s = truncated_normal_from_uniform(uniform_s, z_t, mu_s, sigma_s)
    s, t = z_s.sigmoid().to(uniform_s.dtype), z_t.sigmoid().to(uniform_t.dtype)
    zero, one = torch.zeros_like(t), torch.ones_like(t)
    tiny = torch.nextafter(zero, one)
    t = t.clamp(min=2 * tiny, max=torch.nextafter(one, zero))
    s = torch.minimum(s.clamp_min(tiny), torch.nextafter(t, zero))
    return s, t
