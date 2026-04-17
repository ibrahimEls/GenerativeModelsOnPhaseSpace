"""Train PET score network for q-space Langevin diffusion."""

import argparse
import os

import torch
from omnilearned.utils import get_model_parameters
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.utilities import rank_zero_only

from omnilearn_lightning.dataloader import QSpaceDataModule
from omnilearn_lightning.model import PETLightning
from omnilearn_lightning.utils import get_version_number


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def main():
    parser = argparse.ArgumentParser(description="Train PET q-space diffusion")

    # I/O
    parser.add_argument("--outdir", type=str, required=True, help="Output directory")
    parser.add_argument("--run_dir", type=str, default=None, help="Run directory")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint to resume from")

    # Diffusion mode
    parser.add_argument("--diffusion-mode", type=str, default="qspace",
                        choices=["qspace", "pspace", "flow", "qflow"],
                        help="qspace (Langevin + conformal map) | pspace (DDPM) | flow (flow matching) | qflow (flow matching in q-space)")

    # Data
    parser.add_argument("--precomputed-dir", type=str, default=None,
                        help="Path to precomputed forward diffusion directory (qspace mode)")
    parser.add_argument("--data-path", type=str, default=None,
                        help="Path to raw .pt data file (pspace mode)")
    parser.add_argument("--n-train", type=int, default=50000, help="Number of training samples")
    parser.add_argument("--n-val", type=int, default=5000, help="Number of validation samples")
    parser.add_argument("--n-particles", type=int, default=10, help="Number of particles per event")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)

    # Diffusion schedule
    parser.add_argument("--t-steps", type=int, default=5000, help="Number of diffusion steps")
    parser.add_argument("--gamma-min", type=float, default=0.001)
    parser.add_argument("--gamma-max", type=float, default=0.005)
    parser.add_argument("--t-gaus", type=int, default=100, help="Number of Gaussian OU steps")
    parser.add_argument("--gamma-gaus", type=float, default=0.0001, help="Gamma during Gaussian phase")
    parser.add_argument("--schedule-type", type=str, default="linear",
                        choices=["linear", "geometric", "cosine"])

    # DDPM-specific (pspace mode)
    parser.add_argument("--beta-min", type=float, default=1e-4,
                        help="DDPM beta_min (pspace mode only)")
    parser.add_argument("--beta-max", type=float, default=0.02,
                        help="DDPM beta_max (pspace mode only)")

    # Flow matching-specific
    parser.add_argument("--flow-nsteps", type=int, default=128,
                        help="ODE integration steps for flow matching generation")
    parser.add_argument("--use-ot", type=str2bool, default=False,
                        help="Use OT-CFM pairing for qflow mode (default: random pairing)")
    parser.add_argument("--qflow-schedule", type=str, default="linear",
                        choices=["linear", "cosine", "power", "slerp"],
                        help="Interpolation schedule for qflow mode")
    parser.add_argument("--qflow-power", type=float, default=2.0,
                        help="Exponent for power schedule (qflow mode, --qflow-schedule=power)")
    parser.add_argument("--qflow-prior", type=str, default="rambo",
                        choices=["rambo", "gaussian", "factorized", "factorized_blur",
                                 "factorized_broad", "soft"],
                        help="Prior: rambo | gaussian | factorized | factorized_blur | factorized_broad | soft")
    parser.add_argument("--blur-eta", type=float, default=0.3,
                        help="Noise level for factorized_blur prior (default: 0.3)")
    parser.add_argument("--broad-sigma", type=float, default=0.3,
                        help="KDE bandwidth for factorized_broad prior (default: 0.3)")

    # Loss
    parser.add_argument("--loss-type", type=str, default="ism",
                        choices=["ism", "dsm", "dsm_eps", "flow_vel"],
                        help="Loss: ism | dsm | dsm_eps | flow_vel (velocity matching)")
    parser.add_argument("--time-weight-power", type=float, default=2.0,
                        help="Time sampling bias power")
    parser.add_argument("--loss-weight-power", type=float, default=1.0,
                        help="Loss weighting by time power")

    # Training
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--max_training_steps", type=int, default=-1)
    parser.add_argument("--accumulate_grad_batches", type=int, default=2)
    parser.add_argument("--gradient_clip_val", type=float, default=1.0,
                        help="Gradient clipping value (norm)")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_nodes", type=int, default=1)

    # Model
    parser.add_argument("--model_size", type=str, default="micro")
    parser.add_argument("--attn_drop", type=float, default=0.0)
    parser.add_argument("--mlp_drop", type=float, default=0.0)
    parser.add_argument("--feature_drop", type=float, default=0.1)

    # Optimizer / Scheduler
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--b1", type=float, default=0.95)
    parser.add_argument("--b2", type=float, default=0.99)
    parser.add_argument("--optimizer_type", type=str, default="lion")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--use_amp", type=str2bool, default=False)
    parser.add_argument("--use_one_cycle", type=str2bool, default=False)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--total_steps", type=int, default=500000)
    parser.add_argument("--use_int", type=str2bool, default=True)

    # Validation
    parser.add_argument("--save_top_k", type=int, default=5)

    # Logging
    parser.add_argument("--use_wandb", type=str2bool, default=True)
    parser.add_argument("--wandb_project", type=str, default="phasespace-diffusion")
    parser.add_argument("--wandb_entity", type=str,
        default="ibra-shark-university-of-toronto",
        help="Weights & Biases team name",
    )
    parser.add_argument("--wandb_tag", type=str,
        default="ibra-shark-university-of-toronto",
        help="Weights & Biases team name",
    )

    parser.add_argument("--data-stem", type=str, default="",
                        help="Data file stem (e.g. SARGE_N10_xi40_1M) for naming/tracking")

    args = parser.parse_args()

    # Validate mode-specific required args
    if args.diffusion_mode == "qspace" and not args.precomputed_dir:
        parser.error("--precomputed-dir is required for qspace mode")
    if args.diffusion_mode == "pspace" and not args.data_path:
        parser.error("--data-path is required for pspace mode")
    if args.diffusion_mode == "flow" and not args.data_path:
        parser.error("--data-path is required for flow mode")
    if args.diffusion_mode == "flow":
        args.loss_type = "flow_vel"
    if args.diffusion_mode == "qflow" and not args.data_path:
        parser.error("--data-path is required for qflow mode")
    if args.diffusion_mode == "qflow":
        args.loss_type = "flow_vel"

    # Derive data_stem
    if not args.data_stem:
        if args.diffusion_mode in ("pspace", "flow", "qflow") and args.data_path:
            args.data_stem = os.path.splitext(os.path.basename(args.data_path))[0]
        elif args.precomputed_dir:
            dirname = os.path.basename(args.precomputed_dir.rstrip("/"))
            parts = dirname.split("_T")
            args.data_stem = parts[0] if parts else dirname

    if args.model_size == "micro":
        model_params = {
            "num_transformers": 3,
            "num_transformers_head": 2,
            "num_tokens": 4,
            "num_heads": 4,
            "K": 9,
            "base_dim": 32,
            "mlp_ratio": 2,
        }
    else:
        model_params = get_model_parameters(args.model_size)
        model_params["K"] = 9

    if args.seed is not None:
        seed_everything(args.seed, workers=True)

    prior_suffix = f"_{args.qflow_prior}" if args.diffusion_mode == "qflow" else ""
    save_tag = (
        f"_{args.diffusion_mode}{prior_suffix}_{args.model_size}_{args.loss_type}_N{args.n_particles}"
        f"_T{args.t_steps}_{args.data_stem}_{os.getenv('USER')}"
    )

    if args.run_dir is not None:
        run_dir = args.run_dir
        last_ckpt = os.path.join(run_dir, "checkpoints", "last.ckpt")
        resume_ckpt = last_ckpt if os.path.exists(last_ckpt) else None
        if rank_zero_only.rank == 0:
            os.makedirs(run_dir, exist_ok=True)
    else:
        resume_ckpt = args.ckpt
        out_dir_save_tag = os.path.join(args.outdir, save_tag)
        version = get_version_number(out_dir_save_tag)
        run_name = f"v{version}{save_tag}"
        run_dir = os.path.join(out_dir_save_tag, run_name)
        if rank_zero_only.rank == 0:
            os.makedirs(args.outdir, exist_ok=True)
            os.makedirs(run_dir, exist_ok=True)

    run_name = os.path.basename(run_dir)
    print(f"Run directory: {run_dir}")

    if args.diffusion_mode == "pspace":
        from omnilearn_lightning.ddpm import build_ddpm_schedule
        from omnilearn_lightning.pspace_dataloader import PSpaceDataModule

        schedule = build_ddpm_schedule(
            t_steps=args.t_steps,
            beta_min=args.beta_min,
            beta_max=args.beta_max,
            schedule_type=args.schedule_type,
        )
        data_module = PSpaceDataModule(
            data_path=args.data_path,
            schedule=schedule,
            n_train=args.n_train,
            n_val=args.n_val,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            time_weight_power=args.time_weight_power,
        )
    elif args.diffusion_mode == "flow":
        from omnilearn_lightning.flow_dataloader import FlowDataModule

        data_module = FlowDataModule(
            data_path=args.data_path,
            n_train=args.n_train,
            n_val=args.n_val,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    elif args.diffusion_mode == "qflow":
        from omnilearn_lightning.qflow_dataloader import QFlowDataModule

        data_module = QFlowDataModule(
            data_path=args.data_path,
            n_train=args.n_train,
            n_val=args.n_val,
            n_particles=args.n_particles,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_ot=args.use_ot,
            qflow_schedule=args.qflow_schedule,
            qflow_power=args.qflow_power,
            qflow_prior=args.qflow_prior,
            blur_eta=args.blur_eta,
            broad_sigma=args.broad_sigma,
        )
    else:
        data_module = QSpaceDataModule(
            precomputed_dir=args.precomputed_dir,
            n_train=args.n_train,
            n_val=args.n_val,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            time_weight_power=args.time_weight_power,
        )

    model = PETLightning(
        loss_type=args.loss_type,
        diffusion_mode=args.diffusion_mode,
        t_steps=args.t_steps,
        gamma_min=args.gamma_min,
        gamma_max=args.gamma_max,
        t_gaus=args.t_gaus,
        gamma_gaus=args.gamma_gaus,
        schedule_type=args.schedule_type,
        n_particles=args.n_particles,
        time_weight_power=args.time_weight_power,
        loss_weight_power=args.loss_weight_power,
        beta_min=args.beta_min,
        beta_max=args.beta_max,
        attn_drop=args.attn_drop,
        mlp_drop=args.mlp_drop,
        feature_drop=args.feature_drop,
        lr=args.lr,
        b1=args.b1,
        b2=args.b2,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        total_steps=args.total_steps,
        use_amp=args.use_amp,
        use_one_cycle=args.use_one_cycle,
        model_params=model_params,
        optimizer_type=args.optimizer_type,
        use_int=args.use_int,
        flow_nsteps=args.flow_nsteps,
        qflow_prior=args.qflow_prior,
        blur_eta=args.blur_eta,
        broad_sigma=args.broad_sigma,
        seed=args.seed if args.seed is not None else -1,
        precomputed_dir=args.precomputed_dir or "",
        data_stem=args.data_stem,
    )


    if args.diffusion_mode == "flow":
        data_module.setup("fit")
        model.set_flow_prior_stats(
            data_module.prior_stats["means"],
            data_module.prior_stats["stds"],
        )

    if args.diffusion_mode == "qflow":
        data_module.setup("fit")
        model.set_qflow_norm_stats(
            data_module.norm_stats["means"],
            data_module.norm_stats["stds"],
        )
        model.set_qflow_prior_stats(
            data_module.prior_stats["means"],
            data_module.prior_stats["stds"],
        )
      
        if args.qflow_prior in ("factorized", "factorized_blur", "factorized_broad"):
            model.set_sorted_q_norms(data_module.sorted_q_norms)
    if rank_zero_only.rank == 0:
        print("Model initialized.")
        print(model)

    # --- Loggers ---
    loggers = [CSVLogger(save_dir=run_dir, name=None, version="")]

    if args.use_wandb:
        hparams = {
            k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
            for k, v in vars(args).items()
        }
        hparams.update({"run_dir": run_dir, "run_name": run_name})
        if "SLURM_JOB_ID" in os.environ:
            hparams["slurm_job_id"] = os.environ["SLURM_JOB_ID"]

        wandb_kwargs = dict(
            project=args.wandb_project,
            name=run_name,
            tags=args.wandb_tag,
            save_dir=args.outdir,
        )
        if args.wandb_entity is not None:
            wandb_kwargs["entity"] = args.wandb_entity

        wandb_logger = WandbLogger(**wandb_kwargs)
        wandb_logger.log_hyperparams(hparams)
        loggers.append(wandb_logger)


    ckpt_val = ModelCheckpoint(
        filename=f"{save_tag}-{{epoch:06d}}-{{step:06d}}-{{val_loss:.4f}}",
        monitor="val_loss",
        mode="min",
        save_top_k=args.save_top_k,
        save_last=True,
        save_on_train_epoch_end=False,
        verbose=True,
    )

    lr_monitor = LearningRateMonitor(logging_interval="step")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=args.patience,
        mode="min",
        verbose=True,
    )

    callbacks = [ckpt_val, lr_monitor, early_stop]

    strategy = DDPStrategy(find_unused_parameters=True, gradient_as_bucket_view=True)

    trainer = Trainer(
        max_epochs=args.epoch,
        max_steps=args.max_training_steps,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=torch.cuda.device_count() if torch.cuda.is_available() else 1,
        precision=16 if args.use_amp else 32,
        callbacks=callbacks,
        default_root_dir=run_dir,
        logger=loggers,
        strategy=strategy,
        gradient_clip_val=args.gradient_clip_val,
        gradient_clip_algorithm="norm",
        accumulate_grad_batches=args.accumulate_grad_batches,
        num_nodes=args.num_nodes,
        enable_progress_bar=(args.num_nodes == 1),
    )

    trainer.fit(model, data_module, ckpt_path=resume_ckpt)
    print("Training complete!")
    print(f"Best model checkpoint: {ckpt_val.best_model_path}")


if __name__ == "__main__":
    main()
