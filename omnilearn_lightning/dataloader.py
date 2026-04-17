import os

import numpy as np
import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from .diffusion import forward_step


class PrecomputedForwardDataset(Dataset):
    def __init__(self, precomputed_dir, start_idx, n_samples, time_weight_power=2.0):
        super().__init__()
        self.start_idx = start_idx
        self.n_samples = n_samples

        # Load metadata
        metadata = torch.load(
            os.path.join(precomputed_dir, "metadata.pt"),
            map_location="cpu", weights_only=False,
        )
        self.gammas = metadata["gammas"]
        self.t_gaus = metadata["t_gaus"]
        self.T = metadata["T"]
        self.N_total = metadata["N"]
        self.n_particles = metadata["n_particles"]
        self.checkpoint_steps = metadata["checkpoint_steps"]  # sorted list

        assert start_idx + n_samples <= self.N_total, (
            f"start_idx({start_idx}) + n_samples({n_samples}) > N_total({self.N_total})"
        )

        # Memory-map the checkpoint file (read-only)
        n_ckpts = len(self.checkpoint_steps)
        self.Q_mm = np.memmap(
            os.path.join(precomputed_dir, "Q_checkpoints.npy"),
            dtype="float32", mode="r",
            shape=(n_ckpts, self.N_total, self.n_particles, 3),
        )

        # Precompute time sampling weights: bias toward early times
        t_indices = torch.arange(1, self.T + 1, dtype=torch.float32)
        t_norm = t_indices / self.T
        self.time_weights = (1.0 - t_norm + 0.01) ** time_weight_power
        self.time_weights /= self.time_weights.sum()

        # Precompute checkpoint lookup: for each step t in [1, T],
        # find the index of the largest checkpoint_step <= t
        self._ckpt_lookup = torch.zeros(self.T + 1, dtype=torch.long)
        ckpt_arr = torch.tensor(self.checkpoint_steps, dtype=torch.long)
        for t in range(self.T + 1):
            # Largest checkpoint step <= t
            mask = ckpt_arr <= t
            self._ckpt_lookup[t] = mask.sum() - 1

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        sample_idx = self.start_idx + idx

        # 1. Sample random time step t in [1, T] (1-indexed diffusion step)
        t = torch.multinomial(self.time_weights, 1).item() + 1

        # 2. Find nearest checkpoint
        ckpt_idx = self._ckpt_lookup[t].item()
        ckpt_step = self.checkpoint_steps[ckpt_idx]

        # 3. Load Q at checkpoint (single event from memmap)
        Q = torch.from_numpy(self.Q_mm[ckpt_idx, sample_idx].copy()).unsqueeze(0)

        # 4. Replay forward steps from ckpt_step to t
        noise = torch.zeros_like(Q)
        for s in range(ckpt_step, t):
            noscore = s < self.t_gaus
            Q, noise = forward_step(Q, self.gammas[s], noscore=noscore)

        # 5. Return (Q_t, noise_t, t_norm, gamma_t)
        t_norm = torch.tensor(t / self.T, dtype=torch.float32)
        gamma_t = self.gammas[t - 1].clone()

        return Q.squeeze(0), noise.squeeze(0), t_norm, gamma_t


class QSpaceDataModule(LightningDataModule):

    def __init__(
        self,
        precomputed_dir: str,
        n_train: int = 50000,
        n_val: int = 5000,
        batch_size: int = 1024,
        num_workers: int = 4,
        time_weight_power: float = 2.0,
    ):
        super().__init__()
        self.precomputed_dir = precomputed_dir
        self.n_train = n_train
        self.n_val = n_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.time_weight_power = time_weight_power

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = PrecomputedForwardDataset(
                self.precomputed_dir,
                start_idx=0,
                n_samples=self.n_train,
                time_weight_power=self.time_weight_power,
            )
            self.val_dataset = PrecomputedForwardDataset(
                self.precomputed_dir,
                start_idx=self.n_train,
                n_samples=self.n_val,
                time_weight_power=self.time_weight_power,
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
        )
