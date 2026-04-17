import math

import torch
from tqdm import tqdm


def build_ddpm_schedule(
    t_steps: int,
    beta_min: float = 1e-4,
    beta_max: float = 0.02,
    schedule_type: str = "linear",
    device: torch.device = None,
    dtype: torch.dtype = torch.float32,
) -> dict:

    if device is None:
        device = torch.device("cpu")

    if schedule_type == "linear":
        betas = torch.linspace(beta_min, beta_max, t_steps, device=device, dtype=dtype)
    elif schedule_type == "cosine":
        s = 0.008
        steps = torch.arange(t_steps + 1, device=device, dtype=dtype) / t_steps
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bars_full = f / f[0]
        betas = 1.0 - alpha_bars_full[1:] / alpha_bars_full[:-1]
        betas = betas.clamp(max=0.999)
    else:
        raise ValueError(f"Unknown schedule_type: {schedule_type}")

    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bars": alpha_bars,
        "sqrt_alpha_bars": torch.sqrt(alpha_bars),
        "sqrt_one_minus_alpha_bars": torch.sqrt(1.0 - alpha_bars),
    }


def ddpm_forward(x_0, t, sqrt_alpha_bars, sqrt_one_minus_alpha_bars, noise=None):
    if noise is None:
        noise = torch.randn_like(x_0)

    sqrt_abar = sqrt_alpha_bars[t][:, None, None]       # (B, 1, 1)
    sqrt_1m_abar = sqrt_one_minus_alpha_bars[t][:, None, None]  # (B, 1, 1)

    x_t = sqrt_abar * x_0 + sqrt_1m_abar * noise
    return x_t, noise


@torch.no_grad()
def ddpm_reverse_step(x_t, t, eps_pred, betas, alphas, alpha_bars, add_noise=True):
    beta_t = betas[t]
    alpha_t = alphas[t]
    alpha_bar_t = alpha_bars[t]

    # Mean prediction
    coeff = beta_t / torch.sqrt(1.0 - alpha_bar_t)
    mean = (1.0 / torch.sqrt(alpha_t)) * (x_t - coeff * eps_pred)

    if add_noise and t > 0:
        sigma_t = torch.sqrt(beta_t)
        noise = torch.randn_like(x_t)
        return mean + sigma_t * noise
    else:
        return mean


@torch.no_grad()
def ddpm_sample(
    score_net,
    n_samples: int,
    n_particles: int,
    schedule: dict,
    device: torch.device = None,
    seed: int = -1,
    verbose: bool = True,
) -> torch.Tensor:
    if seed >= 0:
        torch.manual_seed(seed)
    if device is None:
        device = schedule["betas"].device

    betas = schedule["betas"].to(device)
    alphas = schedule["alphas"].to(device)
    alpha_bars = schedule["alpha_bars"].to(device)
    T = len(betas)

    # Start from pure noise
    x = torch.randn(n_samples, n_particles, 3, device=device)

    for t in tqdm(range(T - 1, -1, -1), desc="DDPM sampling", disable=not verbose):
        # Normalized time for the network (matches training: (t+1)/T)
        t_norm = torch.full(
            (n_samples,), (t + 1) / T, device=device, dtype=torch.float32
        )
        eps_pred = score_net(x, t_norm)
        x = ddpm_reverse_step(x, t, eps_pred, betas, alphas, alpha_bars,
                              add_noise=(t > 0))

    return x
