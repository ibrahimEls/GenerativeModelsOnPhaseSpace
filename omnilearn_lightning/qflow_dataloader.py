import math

import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from .qflow_matching import get_interp_fn
from .qspace import fluff_in_q_space, qs_to_ps, sample_qspace

OT_CHUNK_SIZE = 64

SOFT_OVERSAMPLE = 10  
SOFT_S_CUT = 1e-4    
SOFT_ALPHA = 0.5       


def _do_ot_matching(q_0, q_1):
    from scipy.optimize import linear_sum_assignment

    B, N, D = q_0.shape

    perm = torch.arange(B)
    flat_0 = q_0.reshape(B, -1)
    flat_1 = q_1.reshape(B, -1)
    for start in range(0, B, OT_CHUNK_SIZE):
        end = min(start + OT_CHUNK_SIZE, B)
        cost = torch.cdist(flat_0[start:end], flat_1[start:end]).pow(2)
        cost = cost.nan_to_num(nan=1e6, posinf=1e6)
        _, col_idx = linear_sum_assignment(cost.numpy())
        perm[start:end] = torch.tensor(col_idx, dtype=torch.long) + start
    q_1 = q_1[perm]

    for i in range(B):
        cost = torch.cdist(q_0[i], q_1[i]).pow(2)
        cost = cost.nan_to_num(nan=1e6, posinf=1e6)
        _, col_idx = linear_sum_assignment(cost.numpy())
        q_1[i] = q_1[i, col_idx]

    return q_1


def _sample_factorized(B, n_particles, sorted_q_norms):
    n_total = B * n_particles

    # Inverse CDF sampling: draw uniform, map to empirical |q|
    u = torch.rand(n_total)
    indices = (u * len(sorted_q_norms)).long().clamp(max=len(sorted_q_norms) - 1)
    r = sorted_q_norms[indices]  # (B*N,)

    # Uniform directions on S^2
    cos_theta = 2.0 * torch.rand(n_total) - 1.0
    sin_theta = torch.sqrt((1.0 - cos_theta ** 2).clamp(min=0))
    phi = 2.0 * math.pi * torch.rand(n_total)

    q = torch.stack([
        r * sin_theta * torch.cos(phi),
        r * sin_theta * torch.sin(phi),
        r * cos_theta,
    ], dim=-1)  # (B*N, 3)

    return q.reshape(B, n_particles, 3)


def _sample_factorized_blur(B, n_particles, sorted_q_norms, blur_eta):
    q_fact = _sample_factorized(B, n_particles, sorted_q_norms)
    return q_fact + blur_eta * torch.randn_like(q_fact)


def _sample_factorized_broad(B, n_particles, sorted_q_norms, broad_sigma):
    n_total = B * n_particles

    # Inverse CDF sampling from empirical distribution
    u = torch.rand(n_total)
    indices = (u * (len(sorted_q_norms) - 1)).long().clamp(0, len(sorted_q_norms) - 1)
    r = sorted_q_norms[indices]

    # Add KDE broadening noise to magnitude, clamp positive
    r = (r + broad_sigma * torch.randn(n_total)).clamp(min=1e-6)

    # Uniform directions on S^2
    cos_theta = 2.0 * torch.rand(n_total) - 1.0
    sin_theta = torch.sqrt((1.0 - cos_theta ** 2).clamp(min=0))
    phi = 2.0 * math.pi * torch.rand(n_total)

    q = torch.stack([
        r * sin_theta * torch.cos(phi),
        r * sin_theta * torch.sin(phi),
        r * cos_theta,
    ], dim=-1)  # (B*N, 3)

    return q.reshape(B, n_particles, 3)


def _sample_soft_rambo(B, n_particles):
    pool_size = B * SOFT_OVERSAMPLE

    # Sample large RAMBO pool in q-space
    q_pool = sample_qspace(pool_size, n_particles)

    # Map to p-space to compute invariant masses
    p_pool = qs_to_ps(q_pool, energy=1.0)  # (pool_size, N, 3)
    E = torch.linalg.norm(p_pool, dim=-1)  # (pool_size, N)

    # Compute pairwise invariant masses: s_ij = 2*E_i*E_j*(1 - cos_theta_ij)
    # Using s_ij = 2*(E_i*E_j - p_i·p_j) for massless particles
    log_weight = torch.zeros(pool_size)
    for i in range(n_particles):
        for j in range(i + 1, n_particles):
            s_ij = 2.0 * (E[:, i] * E[:, j] - (p_pool[:, i] * p_pool[:, j]).sum(dim=-1))
            s_ij = s_ij.clamp(min=SOFT_S_CUT)
            log_weight -= SOFT_ALPHA * torch.log(s_ij / SOFT_S_CUT)

    # Convert to probabilities and resample
    log_weight -= log_weight.max()  # numerical stability
    # Clamp to prevent extreme underflow (exp of very negative = NaN issues)
    log_weight = log_weight.clamp(min=-50.0)
    weights = torch.exp(log_weight)
    total = weights.sum()
    if total <= 0 or torch.isnan(total):
        # Fallback: uniform weights if reweighting fails
        weights = torch.ones(pool_size)
    else:
        weights /= total

    indices = torch.multinomial(weights, B, replacement=True)
    return q_pool[indices]  # (B, N, 3)


def _sample_prior(B, n_particles, prior_type, norm_means, norm_stds,
                  q_prior_means=None, q_prior_stds=None, sorted_q_norms=None,
                  blur_eta=0.3, broad_sigma=0.3):
    """Sample from the chosen prior and normalize."""
    if prior_type == "gaussian":
        q_1_raw = torch.randn(B, n_particles, 3) * q_prior_stds + q_prior_means
    elif prior_type == "factorized":
        q_1_raw = _sample_factorized(B, n_particles, sorted_q_norms)
    elif prior_type == "factorized_blur":
        q_1_raw = _sample_factorized_blur(B, n_particles, sorted_q_norms, blur_eta)
    elif prior_type == "factorized_broad":
        q_1_raw = _sample_factorized_broad(B, n_particles, sorted_q_norms, broad_sigma)
    elif prior_type == "soft":
        q_1_raw = _sample_soft_rambo(B, n_particles)
    else:  # rambo
        q_1_raw = sample_qspace(B, n_particles)

    q_1 = (q_1_raw - norm_means) / norm_stds
    return q_1


def _collate_fn(batch, norm_means, norm_stds, n_particles, interp_fn, use_ot,
                prior_type, q_prior_means, q_prior_stds, sorted_q_norms,
                blur_eta=0.3, broad_sigma=0.3):
    """Collate: sample prior + optional OT + configurable interpolation."""
    q_0_list, t_list = zip(*batch)
    q_0 = torch.stack(q_0_list)
    t_vals = torch.stack(t_list)
    B = q_0.shape[0]

    q_1 = _sample_prior(B, n_particles, prior_type, norm_means, norm_stds,
                        q_prior_means, q_prior_stds, sorted_q_norms,
                        blur_eta, broad_sigma)

    if use_ot:
        q_1 = _do_ot_matching(q_0, q_1)

    q_t_list = []
    vel_list = []
    for i in range(B):
        q_t_i, vel_i = interp_fn(q_0[i], q_1[i], t_vals[i].item())
        q_t_list.append(q_t_i)
        vel_list.append(vel_i)

    q_t = torch.stack(q_t_list)
    velocity = torch.stack(vel_list)

    dummy = torch.zeros(B)
    return q_t, velocity, t_vals, dummy


class QFlowDataset(Dataset):
    def __init__(self, data_path, start_idx, n_samples, n_particles, norm_stats=None):
        super().__init__()
        self.n_samples = n_samples
        self.n_particles = n_particles

        all_data = torch.load(data_path, map_location="cpu", weights_only=True).float()
        pspace_data = all_data[start_idx : start_idx + n_samples]
        assert len(pspace_data) == n_samples, (
            f"Requested {n_samples} samples starting at {start_idx}, "
            f"but data has {len(all_data)} total"
        )
        del all_data

        self.q_data_raw = fluff_in_q_space(1, pspace_data, seed=42)

        if norm_stats is None:
            flat = self.q_data_raw.reshape(-1, self.q_data_raw.shape[-1])
            self.means = flat.mean(dim=0)
            self.stds = flat.std(dim=0)
        else:
            self.means = norm_stats["means"]
            self.stds = norm_stats["stds"]

        self.q_data = (self.q_data_raw - self.means) / self.stds

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        q_0 = self.q_data[idx]
        t = torch.rand(1).squeeze(0)
        return q_0, t


class QFlowDataModule(LightningDataModule):

    def __init__(
        self,
        data_path: str,
        n_train: int = 50000,
        n_val: int = 5000,
        n_particles: int = 10,
        batch_size: int = 1024,
        num_workers: int = 4,
        use_ot: bool = False,
        qflow_schedule: str = "linear",
        qflow_power: float = 2.0,
        qflow_prior: str = "rambo",
        blur_eta: float = 0.3,
        broad_sigma: float = 0.3,
    ):
        super().__init__()
        self.data_path = data_path
        self.n_train = n_train
        self.n_val = n_val
        self.n_particles = n_particles
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_ot = use_ot
        self.qflow_schedule = qflow_schedule
        self.qflow_power = qflow_power
        self.qflow_prior = qflow_prior
        self.blur_eta = blur_eta
        self.broad_sigma = broad_sigma
        self.norm_stats = None
        self.prior_stats = None
        self.sorted_q_norms = None

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = QFlowDataset(
                self.data_path,
                start_idx=0,
                n_samples=self.n_train,
                n_particles=self.n_particles,
            )
            self.norm_stats = {
                "means": self.train_dataset.means,
                "stds": self.train_dataset.stds,
            }

            raw = self.train_dataset.q_data_raw
            flat_raw = raw.reshape(-1, raw.shape[-1])
            self.prior_stats = {
                "means": flat_raw.mean(dim=0),
                "stds": flat_raw.std(dim=0),
            }

            # Precompute sorted |q| norms for factorized prior
            self.sorted_q_norms = torch.linalg.norm(raw, dim=-1).flatten().sort().values

            self.val_dataset = QFlowDataset(
                self.data_path,
                start_idx=self.n_train,
                n_samples=self.n_val,
                n_particles=self.n_particles,
                norm_stats=self.norm_stats,
            )

    def _make_collate(self):
        norm_means = self.norm_stats["means"]
        norm_stds = self.norm_stats["stds"]
        n_particles = self.n_particles
        interp_fn = get_interp_fn(self.qflow_schedule, self.qflow_power)
        use_ot = self.use_ot
        prior_type = self.qflow_prior
        q_prior_means = self.prior_stats["means"] if self.prior_stats else None
        q_prior_stds = self.prior_stats["stds"] if self.prior_stats else None
        sorted_q_norms = self.sorted_q_norms
        blur_eta = self.blur_eta
        broad_sigma = self.broad_sigma
        return lambda batch: _collate_fn(
            batch, norm_means, norm_stds, n_particles, interp_fn, use_ot,
            prior_type, q_prior_means, q_prior_stds, sorted_q_norms,
            blur_eta, broad_sigma,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=True,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
            collate_fn=self._make_collate(),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=True,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
            collate_fn=self._make_collate(),
        )
