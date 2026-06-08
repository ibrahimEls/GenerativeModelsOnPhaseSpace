# PhaseSpaceDiffusion

Code used to produce the SARGE samples in [arXiv:2604.02415](https://arxiv.org/pdf/2604.02415).

![tau distribution](assets/tau_dist.png)

## Setup

Create a virtual environment and install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running interactively

1. Activate the environment:

   ```bash
   source .venv/bin/activate
   ```

2. Run a training script, like [slurm_scripts/train.sh](slurm_scripts/train.sh).
   These scripts default to a multi-GPU `srun` launch; for an interactive
   (single-node) run, comment out the `srun ... python3 ...` block and
   **uncomment the plain `python3 train_lightning.py ...` block** (the
   "Non-srun version"), then:

   ```bash
   bash slurm_scripts/train.sh
   ```

### Training scripts

Each script trains the same model under a different generative type
(set via `--diffusion-mode`):

- [train.sh](slurm_scripts/train.sh) `qspace`: phase-space diffusion in q-space (the SARGE setup).
- [train_pspace.sh](slurm_scripts/train_pspace.sh) `pspace`: standard DDPM diffusion in raw phase space.
- [train_flow.sh](slurm_scripts/train_flow.sh) `flow`: flow matching in phase space.
- [train_qflow.sh](slurm_scripts/train_qflow.sh) `qflow`: flow matching in q-space (with optional blur/broadening priors).

## Generating interactively

1. Activate the environment:

   ```bash
   source .venv/bin/activate
   ```

2. Run a generation script, like [slurm_scripts/generate.sh](slurm_scripts/generate.sh).

   ```bash
   bash slurm_scripts/generate.sh
   ```

### Generation scripts

- [generate.sh](slurm_scripts/generate.sh): sample from a q-space (`qspace`) model checkpoint.
- [generate_pspace.sh](slurm_scripts/generate_pspace.sh): sample from a raw phase-space (`pspace`) model checkpoint.

## Authors

- Zachary Bogorad
- Ibrahim Elsharkawy
- Yonatan Kahn
- Andrew J. Larkoski
- Noam Levi
