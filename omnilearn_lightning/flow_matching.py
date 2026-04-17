import numpy as np
import torch
from torchdiffeq import odeint


def compute_fitted_prior_stats(data: torch.Tensor) -> dict:
    flat = data.reshape(-1, data.shape[-1])
    return {"means": flat.mean(dim=0), "stds": flat.std(dim=0)}


def sample_fitted_prior(shape, means, stds, device=None):
    eps = torch.randn(shape, device=device)
    return eps * stds.view(1, 1, -1) + means.view(1, 1, -1)


def flow_perturb(x_0, t, means, stds):
    eps = sample_fitted_prior(x_0.shape, means, stds, device=x_0.device)
    alpha = (1.0 - t)[:, None, None]
    sigma = t[:, None, None]
    z_t = alpha * x_0 + sigma * eps
    velocity = eps - x_0
    return z_t, velocity, eps


@torch.no_grad()
def flow_generate(
    velocity_net,
    n_samples: int,
    n_particles: int,
    means: torch.Tensor,
    stds: torch.Tensor,
    nsteps: int = 128,
    device: torch.device = None,
    seed: int = -1,
    verbose: bool = True,
) -> torch.Tensor:
    if seed >= 0:
        torch.manual_seed(seed)

    # Start from fitted prior at t=1
    x_init = sample_fitted_prior(
        (n_samples, n_particles, 3), means, stds, device=device
    )

    def ode_fn(t, x_t):
        time = t * torch.ones(n_samples, device=device)
        return velocity_net(x_t, time)

    # Integration from t=1 to t=0 (same as omnilearned)
    t_span = torch.tensor(
        np.linspace(1, 0, nsteps), device=device, dtype=x_init.dtype
    )

    if verbose:
        print(f"Flow matching ODE: {nsteps} steps, midpoint method")

    x_t = odeint(
        func=ode_fn,
        y0=x_init,
        t=t_span,
        method="midpoint",
    )
    return x_t[-1]
