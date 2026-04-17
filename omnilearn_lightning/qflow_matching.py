import math

import numpy as np
import torch
from torchdiffeq import odeint

from .qspace import qs_to_ps, sample_qspace

HALF_PI = math.pi / 2.0



def interp_linear(q_0, q_1, t):
    q_t = (1.0 - t) * q_0 + t * q_1
    velocity = q_1 - q_0
    return q_t, velocity


def interp_cosine(q_0, q_1, t):
    alpha = math.cos(t * HALF_PI)
    sigma = math.sin(t * HALF_PI)
    q_t = alpha * q_0 + sigma * q_1
    dalpha = -HALF_PI * math.sin(t * HALF_PI)
    dsigma = HALF_PI * math.cos(t * HALF_PI)
    velocity = dalpha * q_0 + dsigma * q_1
    return q_t, velocity


def interp_power(q_0, q_1, t, beta=2.0):
    t_eff = t ** beta
    q_t = (1.0 - t_eff) * q_0 + t_eff * q_1
    dt_eff = beta * t ** (beta - 1.0) if t > 0 else 0.0
    velocity = dt_eff * (q_1 - q_0)
    return q_t, velocity


def interp_slerp(q_0, q_1, t):
    eps = 1e-7

    r_0 = torch.linalg.norm(q_0, dim=-1, keepdim=True).clamp(min=eps)
    r_1 = torch.linalg.norm(q_1, dim=-1, keepdim=True).clamp(min=eps)
    n_0 = q_0 / r_0
    n_1 = q_1 / r_1

    cos_theta = (n_0 * n_1).sum(dim=-1, keepdim=True).clamp(-1 + eps, 1 - eps)
    theta = torch.acos(cos_theta)
    sin_theta = torch.sin(theta).clamp(min=eps)

    w_0 = torch.sin((1.0 - t) * theta) / sin_theta
    w_1 = torch.sin(t * theta) / sin_theta
    n_t = w_0 * n_0 + w_1 * n_1

    r_t = (1.0 - t) * r_0 + t * r_1
    q_t = r_t * n_t

    # velocity: dq/dt = dr/dt * n_t + r_t * dn/dt
    dr_dt = r_1 - r_0
    dw0 = -theta * torch.cos((1.0 - t) * theta) / sin_theta
    dw1 = theta * torch.cos(t * theta) / sin_theta
    dn_dt = dw0 * n_0 + dw1 * n_1
    velocity = dr_dt * n_t + r_t * dn_dt

    return q_t, velocity


def get_interp_fn(schedule, power_beta=2.0):
    if schedule == "linear":
        return interp_linear
    elif schedule == "cosine":
        return interp_cosine
    elif schedule == "power":
        return lambda q_0, q_1, t: interp_power(q_0, q_1, t, beta=power_beta)
    elif schedule == "slerp":
        return interp_slerp
    else:
        raise ValueError(f"Unknown qflow schedule: {schedule}")



@torch.no_grad()
def qflow_generate(
    velocity_net,
    n_samples: int,
    n_particles: int,
    means: torch.Tensor,
    stds: torch.Tensor,
    nsteps: int = 128,
    energy: float = 1.0,
    device: torch.device = None,
    seed: int = -1,
    verbose: bool = True,
    prior_type: str = "rambo",
    q_prior_means: torch.Tensor = None,
    q_prior_stds: torch.Tensor = None,
    sorted_q_norms: torch.Tensor = None,
    blur_eta: float = 0.3,
    broad_sigma: float = 0.3,
) -> torch.Tensor:
    if seed >= 0:
        torch.manual_seed(seed)

    means = means.to(device)
    stds = stds.to(device)

    # Sample from chosen prior in raw q-space, then normalize
    if prior_type == "gaussian" and q_prior_means is not None:
        q_prior_means = q_prior_means.to(device)
        q_prior_stds = q_prior_stds.to(device)
        q_raw = torch.randn(n_samples, n_particles, 3, device=device) * q_prior_stds + q_prior_means
    elif prior_type in ("factorized", "factorized_blur", "factorized_broad"):
        if sorted_q_norms is not None and len(sorted_q_norms) > 1:
            from .qflow_dataloader import (
                _sample_factorized,
                _sample_factorized_blur,
                _sample_factorized_broad,
            )
            # Sample on CPU (torch.rand/randn default to CPU), then move to device
            norms_cpu = sorted_q_norms.cpu()
            if prior_type == "factorized":
                q_raw = _sample_factorized(n_samples, n_particles, norms_cpu)
            elif prior_type == "factorized_blur":
                q_raw = _sample_factorized_blur(n_samples, n_particles, norms_cpu, blur_eta)
            elif prior_type == "factorized_broad":
                q_raw = _sample_factorized_broad(n_samples, n_particles, norms_cpu, broad_sigma)
            q_raw = q_raw.to(device)
        else:
            # Fallback to Gaussian if sorted_q_norms unavailable
            if q_prior_means is not None:
                q_prior_means = q_prior_means.to(device)
                q_prior_stds = q_prior_stds.to(device)
                q_raw = torch.randn(n_samples, n_particles, 3, device=device) * q_prior_stds + q_prior_means
                if prior_type == "factorized_blur":
                    q_raw = q_raw + blur_eta * torch.randn_like(q_raw)
            else:
                q_raw = sample_qspace(n_samples, n_particles, seed=seed, device=device)
    elif prior_type == "soft":
        from .qflow_dataloader import _sample_soft_rambo
        q_raw = _sample_soft_rambo(n_samples, n_particles).to(device)
    else:
        q_raw = sample_qspace(n_samples, n_particles, seed=seed, device=device)

    q_init = (q_raw - means) / stds

    def ode_fn(t, q_t):
        time = t * torch.ones(n_samples, device=device)
        return velocity_net(q_t, time)

    t_span = torch.tensor(
        np.linspace(1, 0, nsteps), device=device, dtype=q_init.dtype
    )

    if verbose:
        print(f"Q-space flow matching ODE: {nsteps} steps, midpoint method")

    q_t = odeint(func=ode_fn, y0=q_init, t=t_span, method="midpoint")

    q_0 = q_t[-1] * stds + means
    p = qs_to_ps(q_0, energy=energy)

    if verbose:
        print(f"Generated {n_samples} events, applied qs_to_ps (energy={energy})")

    return p
