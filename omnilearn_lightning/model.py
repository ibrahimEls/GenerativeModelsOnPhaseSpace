import math

import torch
import torch.amp as amp
import torch.nn as nn
from diffusers.optimization import get_cosine_schedule_with_warmup
from omnilearned.layers import DynamicTanh
from omnilearned.network import PET_body, PET_generator
from pytorch_lightning import LightningModule
from pytorch_optimizer import Lion
from rangerlite import RangerLite
from torch.optim.lr_scheduler import OneCycleLR

from .diffusion import build_gamma_schedule, sample
from .qspace import qs_to_ps
from .utils import get_param_groups


class PET2(nn.Module):
    def __init__(
        self,
        input_dim=3,
        base_dim=32,
        num_transformers=2,
        num_transformers_head=2,
        num_heads=4,
        mlp_ratio=2,
        norm_layer=DynamicTanh,
        act_layer=nn.GELU,
        mlp_drop=0.1,
        attn_drop=0.1,
        feature_drop=0.0,
        num_tokens=4,
        K=15,
        use_int=True,
        skip=False,
    ):
        super().__init__()

        self.body = PET_body(
            input_dim,
            base_dim,
            num_transformers=num_transformers,
            num_transf_local=num_transformers_head,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            norm_layer=norm_layer,
            act_layer=act_layer,
            mlp_drop=mlp_drop,
            attn_drop=attn_drop,
            feature_drop=feature_drop,
            num_tokens=num_tokens,
            K=K,
            use_int=use_int,
            pid=False,
            pid_dim=9,
            add_info=False,
            add_dim=4,
            conditional=False,
            cond_dim=3,
            use_time=True,
            skip=skip,
        )

        self.num_add = self.body.num_add

        self.generator = PET_generator(
            input_dim,  # output_size = 3 (score has same shape as input)
            base_dim,
            num_transformers=num_transformers_head,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            norm_layer=norm_layer,
            act_layer=act_layer,
            mlp_drop=mlp_drop,
            attn_drop=attn_drop,
            num_tokens=num_tokens,
            num_add=self.num_add,
            num_classes=1,
            skip_pid=True,
        )

        self.initialize_weights()

    def initialize_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.apply(_init_weights)

    def no_weight_decay(self):
        return {"norm", "scale", "token"}

    def forward(self, Q, time):
        """Forward pass: Q (B, N, 3), time (B,) -> score (B, N, 3)."""
        features = self.body(Q, time=time)
        score = self.generator(features)
        return score


class PETLightning(LightningModule):
    def __init__(
        self,
        # Diffusion
        loss_type: str = "ism",
        diffusion_mode: str = "qspace",
        t_steps: int = 5000,
        gamma_min: float = 0.001,
        gamma_max: float = 0.005,
        t_gaus: int = 100,
        gamma_gaus: float = 0.0001,
        schedule_type: str = "linear",
        n_particles: int = 10,
        time_weight_power: float = 2.0,
        loss_weight_power: float = 1.0,
        # DDPM-specific (pspace mode)
        beta_min: float = 1e-4,
        beta_max: float = 0.02,
        # Flow matching-specific
        flow_nsteps: int = 128,
        qflow_prior: str = "rambo",
        blur_eta: float = 0.3,
        broad_sigma: float = 0.3,
        # Model
        attn_drop: float = 0.0,
        mlp_drop: float = 0.0,
        feature_drop: float = 0.1,
        # Optimizer
        lr: float = 1e-3,
        b1: float = 0.95,
        b2: float = 0.99,
        weight_decay: float = 0.01,
        warmup_steps: int = 1000,
        total_steps: int = 500000,
        use_amp: bool = False,
        use_one_cycle: bool = False,
        optimizer_type: str = "lion",
        use_int: bool = True,
        model_params: dict = {},
        seed: int = -1,
        precomputed_dir: str = "",
        data_stem: str = "",
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.loss_type = loss_type
        self.diffusion_mode = diffusion_mode
        self.t_gaus = t_gaus
        self.n_particles = n_particles
        self.time_weight_power = time_weight_power
        self.loss_weight_power = loss_weight_power
        self.use_amp = use_amp

        if diffusion_mode == "pspace" and loss_type != "dsm_eps":
            raise ValueError(
                f"P-space DDPM mode only supports dsm_eps loss, got: {loss_type}"
            )
        if diffusion_mode == "flow" and loss_type != "flow_vel":
            raise ValueError(
                f"Flow mode only supports flow_vel loss, got: {loss_type}"
            )
        if diffusion_mode == "qflow" and loss_type != "flow_vel":
            raise ValueError(
                f"Q-space flow mode only supports flow_vel loss, got: {loss_type}"
            )

        self.lr = lr
        self.betas = (b1, b2)
        self.weight_decay = weight_decay
        self.use_one_cycle = use_one_cycle

        self.model = PET2(
            input_dim=3,
            mlp_drop=mlp_drop,
            attn_drop=attn_drop,
            feature_drop=feature_drop,
            use_int=use_int,
            **model_params,
        )

        # Build diffusion schedule
        if diffusion_mode == "pspace":
            from .ddpm import build_ddpm_schedule

            sched = build_ddpm_schedule(
                t_steps=t_steps,
                beta_min=beta_min,
                beta_max=beta_max,
                schedule_type=schedule_type,
            )
            self.register_buffer("ddpm_betas", sched["betas"])
            self.register_buffer("ddpm_alphas", sched["alphas"])
            self.register_buffer("ddpm_alpha_bars", sched["alpha_bars"])
            self.register_buffer("ddpm_sqrt_alpha_bars", sched["sqrt_alpha_bars"])
            self.register_buffer(
                "ddpm_sqrt_one_minus_alpha_bars", sched["sqrt_one_minus_alpha_bars"]
            )
            # Dummy gammas so old code paths don't crash on attribute access
            self.register_buffer(
                "gammas", torch.zeros(t_steps)
            )
        elif diffusion_mode == "flow":

            self.register_buffer("flow_prior_means", torch.zeros(3))
            self.register_buffer("flow_prior_stds", torch.ones(3))
            self.register_buffer("gammas", torch.zeros(t_steps))
        elif diffusion_mode == "qflow":
            self.register_buffer("qflow_norm_means", torch.zeros(3))
            self.register_buffer("qflow_norm_stds", torch.ones(3))
            self.register_buffer("qflow_prior_means", torch.zeros(3))
            self.register_buffer("qflow_prior_stds", torch.ones(3))
            self.register_buffer("sorted_q_norms", torch.zeros(1))
            self.register_buffer("gammas", torch.zeros(t_steps))
        else:
            self.register_buffer(
                "gammas",
                build_gamma_schedule(
                    t_steps=t_steps,
                    gamma_min=gamma_min,
                    gamma_max=gamma_max,
                    schedule_type=schedule_type,
                    t_gaus=t_gaus,
                    gamma_gaus=gamma_gaus,
                ),
            )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Handle dynamic-sized sorted_q_norms buffer on checkpoint load."""
        key = prefix + "sorted_q_norms"
        if key in state_dict and hasattr(self, "sorted_q_norms"):
            self.sorted_q_norms = state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def _compute_ism_loss(self, Q_t, t_norm):
        v = torch.randn_like(Q_t)
        eps = 1e-3

        score = self.model(Q_t, t_norm)
        score_perturbed = self.model(Q_t + eps * v, t_norm)

        score_norm_sq = (score ** 2).mean(dim=(1, 2))  # (B,)

        # Finite-difference Hutchinson: v^T J v ≈ v^T (s(x+εv) - s(x)) / ε
        Jv_approx = (score_perturbed - score) / eps
        hutchinson_div = (v * Jv_approx).mean(dim=(1, 2))  # (B,)

        # Loss weighting by time (per-item)
        weight = (1.0 - t_norm + 0.01) ** self.loss_weight_power
        per_sample = 0.5 * score_norm_sq + hutchinson_div
        return (weight * per_sample).mean()

    def _compute_dsm_loss(self, Q_t, noise_t, t_norm, gamma_t):
        score_pred = self.model(Q_t, t_norm)

        # Target score: -noise / sqrt(2*gamma), gamma is per-item
        target_score = -noise_t / torch.sqrt(2.0 * gamma_t[:, None, None])

        weight = (1.0 - t_norm + 0.01) ** self.loss_weight_power
        per_sample = ((score_pred - target_score) ** 2).mean(dim=(1, 2))
        return (weight * per_sample).mean()

    def _compute_dsm_eps_loss(self, Q_t, noise_t, t_norm):
        eps_pred = self.model(Q_t, t_norm)

        weight = (1.0 - t_norm + 0.01) ** self.loss_weight_power
        per_sample = ((eps_pred - noise_t) ** 2).mean(dim=(1, 2))
        return (weight * per_sample).mean()

    def _compute_flow_vel_loss(self, z_t, velocity, t_norm):
        v_pred = self.model(z_t, t_norm)
        per_sample = ((v_pred - velocity) ** 2).mean(dim=(1, 2))
        per_sample = per_sample.clamp(max=100.0)
        return per_sample.mean()

    def set_flow_prior_stats(self, means, stds):
        self.flow_prior_means.copy_(means)
        self.flow_prior_stds.copy_(stds)

    def set_qflow_norm_stats(self, means, stds):
        self.qflow_norm_means.copy_(means)
        self.qflow_norm_stds.copy_(stds)

    def set_qflow_prior_stats(self, means, stds):
        self.qflow_prior_means.copy_(means)
        self.qflow_prior_stds.copy_(stds)

    def set_sorted_q_norms(self, norms):
        self.register_buffer("sorted_q_norms", norms.clone())

    def training_step(self, batch, batch_idx):
        Q_t, noise_t, t_norm, gamma_t = batch
        Q_t = Q_t.to(self.device)
        t_norm = t_norm.to(self.device)

        with amp.autocast(enabled=self.use_amp, device_type="cuda"):
            if self.loss_type == "ism":
                loss = self._compute_ism_loss(Q_t, t_norm)
            elif self.loss_type == "dsm":
                noise_t = noise_t.to(self.device)
                gamma_t = gamma_t.to(self.device)
                loss = self._compute_dsm_loss(Q_t, noise_t, t_norm, gamma_t)
            elif self.loss_type == "dsm_eps":
                noise_t = noise_t.to(self.device)
                loss = self._compute_dsm_eps_loss(Q_t, noise_t, t_norm)
            elif self.loss_type == "flow_vel":
                noise_t = noise_t.to(self.device)  # velocity target
                loss = self._compute_flow_vel_loss(Q_t, noise_t, t_norm)
            else:
                raise ValueError(f"Unknown loss type: {self.loss_type}")

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        Q_t, noise_t, t_norm, gamma_t = batch
        Q_t = Q_t.to(self.device)
        t_norm = t_norm.to(self.device)

        with torch.no_grad(), amp.autocast(enabled=self.use_amp, device_type="cuda"):
            if self.loss_type == "flow_vel":
                noise_t = noise_t.to(self.device)
                loss = self._compute_flow_vel_loss(Q_t, noise_t, t_norm)
            elif self.loss_type == "dsm_eps":
                noise_t = noise_t.to(self.device)
                loss = self._compute_dsm_eps_loss(Q_t, noise_t, t_norm)
            else:
                # For ISM and DSM, use DSM as validation proxy
                noise_t = noise_t.to(self.device)
                gamma_t = gamma_t.to(self.device)
                loss = self._compute_dsm_loss(Q_t, noise_t, t_norm, gamma_t)

        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return {"loss": loss}

    @torch.no_grad()
    def generate(self, n_samples, device=None, seed=-1, verbose=True):
        """Generate p-space samples using reverse diffusion."""
        if device is None:
            device = self.device

        def score_fn(Q, t):
            return self.model(Q, t)

        diffusion_mode = getattr(self, "diffusion_mode",
                                 self.hparams.get("diffusion_mode", "qspace"))

        if diffusion_mode == "pspace":
            from .ddpm import ddpm_sample

            schedule = {
                "betas": self.ddpm_betas.to(device),
                "alphas": self.ddpm_alphas.to(device),
                "alpha_bars": self.ddpm_alpha_bars.to(device),
                "sqrt_alpha_bars": self.ddpm_sqrt_alpha_bars.to(device),
                "sqrt_one_minus_alpha_bars": self.ddpm_sqrt_one_minus_alpha_bars.to(device),
            }
            return ddpm_sample(
                score_net=score_fn,
                n_samples=n_samples,
                n_particles=self.n_particles,
                schedule=schedule,
                device=device,
                seed=seed,
                verbose=verbose,
            )
        elif diffusion_mode == "flow":
            from .flow_matching import flow_generate

            return flow_generate(
                velocity_net=score_fn,
                n_samples=n_samples,
                n_particles=self.n_particles,
                means=self.flow_prior_means.to(device),
                stds=self.flow_prior_stds.to(device),
                nsteps=getattr(self.hparams, "flow_nsteps", 128),
                device=device,
                seed=seed,
                verbose=verbose,
            )
        elif diffusion_mode == "qflow":
            from .qflow_matching import qflow_generate

            prior_type = getattr(self.hparams, "qflow_prior", "rambo")
            sorted_norms = self.sorted_q_norms.to(device) if len(self.sorted_q_norms) > 1 else None
            return qflow_generate(
                velocity_net=score_fn,
                n_samples=n_samples,
                n_particles=self.n_particles,
                means=self.qflow_norm_means.to(device),
                stds=self.qflow_norm_stds.to(device),
                nsteps=getattr(self.hparams, "flow_nsteps", 128),
                energy=1.0,
                device=device,
                seed=seed,
                verbose=verbose,
                prior_type=prior_type,
                q_prior_means=self.qflow_prior_means.to(device),
                q_prior_stds=self.qflow_prior_stds.to(device),
                sorted_q_norms=sorted_norms,
                blur_eta=getattr(self.hparams, "blur_eta", 0.3),
                broad_sigma=getattr(self.hparams, "broad_sigma", 0.3),
            )
        else:
            Q_gen = sample(
                score_net=score_fn,
                n_samples=n_samples,
                n_particles=self.n_particles,
                gammas=self.gammas.to(device),
                t_gaus=self.t_gaus,
                device=device,
                seed=seed,
                verbose=verbose,
                predict_eps=(self.loss_type == "dsm_eps"),
            )
            return qs_to_ps(Q_gen)

    def configure_optimizers(self):
        pg = get_param_groups(self.model, wd=self.weight_decay, lr=self.lr)

        if self.use_one_cycle:
            optimizer = torch.optim.AdamW(pg, betas=self.betas)
            group_max_lrs = [g["lr"] for g in optimizer.param_groups]
            total = self.trainer.estimated_stepping_batches
            scheduler = OneCycleLR(
                optimizer, max_lr=group_max_lrs, total_steps=total,
                pct_start=0.1, anneal_strategy="cos",
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
            }

        if self.hparams.optimizer_type.lower() == "lion":
            optimizer = Lion(pg, betas=self.betas)
        elif self.hparams.optimizer_type.lower() == "ranger":
            optimizer = RangerLite(
                pg, lr=self.lr, betas=(0.95, 0.999),
                eps=1e-5, lookahead_alpha=0.5, lookahead_steps=6,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.hparams.optimizer_type}")

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.hparams.warmup_steps,
            num_training_steps=self.hparams.total_steps,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }
