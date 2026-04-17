import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset


class PSpaceDataset(Dataset):
    def __init__(self, data_path, start_idx, n_samples, schedule, time_weight_power=2.0):
        super().__init__()
        self.n_samples = n_samples

        # Load data slice into memory
        all_data = torch.load(data_path, map_location="cpu", weights_only=True).float()
        self.data = all_data[start_idx : start_idx + n_samples]
        assert len(self.data) == n_samples, (
            f"Requested {n_samples} samples starting at {start_idx}, "
            f"but data has {len(all_data)} total"
        )

        self.T = len(schedule["betas"])
        self.sqrt_alpha_bars = schedule["sqrt_alpha_bars"]
        self.sqrt_one_minus_alpha_bars = schedule["sqrt_one_minus_alpha_bars"]
        self.alpha_bars = schedule["alpha_bars"]

        # Time sampling weights: bias toward early times (same formula as q-space)
        t_indices = torch.arange(1, self.T + 1, dtype=torch.float32)
        t_norm = t_indices / self.T
        self.time_weights = (1.0 - t_norm + 0.01) ** time_weight_power
        self.time_weights /= self.time_weights.sum()

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x_0 = self.data[idx]  # (n_particles, 3)

        # Sample random time step t in [0, T-1]
        t = torch.multinomial(self.time_weights, 1).item()

        # Closed-form forward
        eps = torch.randn_like(x_0)
        sqrt_abar = self.sqrt_alpha_bars[t]
        sqrt_1m_abar = self.sqrt_one_minus_alpha_bars[t]
        x_t = sqrt_abar * x_0 + sqrt_1m_abar * eps

        # Normalized time: (t+1)/T to match reverse process convention
        t_norm = torch.tensor((t + 1) / self.T, dtype=torch.float32)
        alpha_bar_t = self.alpha_bars[t].clone()

        return x_t, eps, t_norm, alpha_bar_t


class PSpaceDataModule(LightningDataModule):

    def __init__(
        self,
        data_path: str,
        schedule: dict,
        n_train: int = 50000,
        n_val: int = 5000,
        batch_size: int = 1024,
        num_workers: int = 4,
        time_weight_power: float = 2.0,
    ):
        super().__init__()
        self.data_path = data_path
        self.schedule = schedule
        self.n_train = n_train
        self.n_val = n_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.time_weight_power = time_weight_power

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = PSpaceDataset(
                self.data_path,
                start_idx=0,
                n_samples=self.n_train,
                schedule=self.schedule,
                time_weight_power=self.time_weight_power,
            )
            self.val_dataset = PSpaceDataset(
                self.data_path,
                start_idx=self.n_train,
                n_samples=self.n_val,
                schedule=self.schedule,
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
