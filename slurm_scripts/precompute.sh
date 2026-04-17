#!/bin/bash
#SBATCH --account=aip-yfkahn
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --time=2:00:00

# print this file content (so we have the job configuration saved in the logs)
cat $0

# ------- User-specific paths --------
REPO_DIR="/home/ibrahime/projects/aip-yfkahn/ibrahime/PhaseSpaceDiffusion/"
DATA_FILE="/home/ibrahime/projects/aip-yfkahn/shared/SARGE_N10_xi30_1M.pt"
DATASETS_DIR="/home/ibrahime/projects/aip-yfkahn/ibrahime/PhaseSpaceDiffusion/datasets/"
# ------------------------------------

# Diffusion schedule
T_STEPS=5000
GAMMA_MIN=0.001
GAMMA_MAX=0.005
T_GAUS=100
GAMMA_GAUS=0.0001
SCHEDULE_TYPE="linear"

# Data augmentation
FLUFF_MULT=1
SEED=42

# Checkpoint config
N_CHECKPOINTS=100
CHUNK_SIZE=10000

cd "$REPO_DIR/scripts"
source /home/ibrahime/torchvenv/bin/activate
export PYTHONPATH="$REPO_DIR:$PYTHONPATH"

python3 precompute_forward.py \
  --data-file=$DATA_FILE \
  --output-dir=$DATASETS_DIR \
  --t-steps=$T_STEPS \
  --gamma-min=$GAMMA_MIN \
  --gamma-max=$GAMMA_MAX \
  --t-gaus=$T_GAUS \
  --gamma-gaus=$GAMMA_GAUS \
  --schedule-type=$SCHEDULE_TYPE \
  --fluff-mult=$FLUFF_MULT \
  --seed=$SEED \
  --n-checkpoints=$N_CHECKPOINTS \
  --chunk-size=$CHUNK_SIZE
