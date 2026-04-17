
import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from .flow_matching import compute_fitted_prior_stats


class FlowDataset(Dataset):
    def __init__(self, data_path, start_idx, n_samples, prior_stats=None):
        super().__init__()
        self.n_samples = n_samples

        all_data = torch.load(data_path, map_location="cpu", weights_only=True).float()
        self.data = all_data[start_idx : start_idx + n_samples]
        assert len(self.data) == n_samples, (
            f"Requested {n_samples} samples starting at {start_idx}, "
            f"but data has {len(all_data)} total"
        )

        if prior_stats is None:
            prior_stats = compute_fitted_prior_stats(self.data)
        self.means = prior_stats["means"]  # (3,)
        self.stds = prior_stats["stds"]    # (3,)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x_0 = self.data[idx]  

        # Uniform time sampling (continuous, like omnilearned)
        t = torch.rand(1).item()

        # Sample from fitted prior
        eps = torch.randn_like(x_0) * self.stds.unsqueeze(0) + self.means.unsqueeze(0)

        # Flow matching forward: z_t = (1-t)*x_0 + t*eps
        z_t = (1.0 - t) * x_0 + t * eps

        # Velocity target: v = eps - x_0
        velocity = eps - x_0

        t_tensor = torch.tensor(t, dtype=torch.float32)
        dummy = torch.tensor(0.0)

        return z_t, velocity, t_tensor, dummy


class FlowDataModule(LightningDataModule):
    def __init__(
        self,
        data_path: str,
        n_train: int = 50000,
        n_val: int = 5000,
        batch_size: int = 1024,
        num_workers: int = 4,
    ):
        super().__init__()
        self.data_path = data_path
        self.n_train = n_train
        self.n_val = n_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prior_stats = None

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            all_data = torch.load(
                self.data_path, map_location="cpu", weights_only=True
            ).float()
            train_data = all_data[: self.n_train]
            self.prior_stats = compute_fitted_prior_stats(train_data)
            del all_data, train_data

            self.train_dataset = FlowDataset(
                self.data_path,
                start_idx=0,
                n_samples=self.n_train,
                prior_stats=self.prior_stats,
            )
            self.val_dataset = FlowDataset(
                self.data_path,
                start_idx=self.n_train,
                n_samples=self.n_val,
                prior_stats=self.prior_stats,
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
