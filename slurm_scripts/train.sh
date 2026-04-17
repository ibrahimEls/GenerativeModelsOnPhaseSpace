#!/bin/bash
#SBATCH --account=aip-yfkahn
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --ntasks-per-node=4
#SBATCH --nodes=1
#SBATCH --time=6:00:00

# print this file content (so we have the job configuration saved in the logs)
cat $0

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# ------- User-specific paths --------
REPO_DIR="/home/ibrahime/projects/aip-yfkahn/ibrahime/PhaseSpaceDiffusion/"
OUTPUT_DIR="/home/ibrahime/projects/aip-yfkahn/ibrahime/PhaseSpaceDiffusion/TrainedModels/"
DATA_FILE="/home/ibrahime/projects/aip-yfkahn/shared/SARGE_N10_xi30_1M.pt"
DATASETS_DIR="/home/ibrahime/projects/aip-yfkahn/ibrahime/PhaseSpaceDiffusion/datasets/"
# ------------------------------------

# Diffusion mode
DIFFUSION_MODE="qspace"

# Data
N_TRAIN=900_000
N_VAL=10_000
N_PARTICLES=10
FLUFF_MULT=1
BATCHSIZE=1024
NUM_WORKERS=7

# Diffusion schedule
T_STEPS=5000
GAMMA_MIN=0.001
GAMMA_MAX=0.005
T_GAUS=100
GAMMA_GAUS=0.0001
SCHEDULE_TYPE="linear"

# Loss
LOSS_TYPE="dsm_eps"
TIME_WEIGHT_POWER=2.0
LOSS_WEIGHT_POWER=1.0

# Training
MODEL_SIZE="small"
NUM_EPOCHS=1000
NUM_NODES=1
DEVICES=4
LR=1e-3
OPTIMIZER="lion"
WEIGHT_DECAY=0.01
WARMUP_STEPS=1000
TOTAL_STEPS=500000
USE_AMP=""
USE_ONE_CYCLE="y"
GRAD_ACC=1
PATIENCE=1000
SAVE_TOP_K=5

# Logging
USE_WANDB=true
WANDB_PROJECT="phasespace-diffusion"

cd "$REPO_DIR/scripts"
source /home/ibrahime/torchvenv/bin/activate
export PYTHONPATH="$REPO_DIR:$PYTHONPATH"

# Derive precomputed directory name
DATA_STEM=$(basename "$DATA_FILE" .pt)
PRECOMPUTED_DIR="${DATASETS_DIR}/${DATA_STEM}_T${T_STEPS}_tgaus${T_GAUS}_fluff${FLUFF_MULT}"

# --- Non-srun version (for interactive / single-GPU) ---
# python3 train_lightning.py \
#   --outdir=$OUTPUT_DIR \
#   --diffusion-mode=$DIFFUSION_MODE \
#   --precomputed-dir=$PRECOMPUTED_DIR \
#   --data-path=$DATA_FILE \
#   --n-train=$N_TRAIN \
#   --n-val=$N_VAL \
#   --n-particles=$N_PARTICLES \
#   --batch_size=$BATCHSIZE \
#   --num_workers=$NUM_WORKERS \
#   --t-steps=$T_STEPS \
#   --gamma-min=$GAMMA_MIN \
#   --gamma-max=$GAMMA_MAX \
#   --t-gaus=$T_GAUS \
#   --gamma-gaus=$GAMMA_GAUS \
#   --schedule-type=$SCHEDULE_TYPE \
#   --loss-type=$LOSS_TYPE \
#   --time-weight-power=$TIME_WEIGHT_POWER \
#   --loss-weight-power=$LOSS_WEIGHT_POWER \
#   --model_size=$MODEL_SIZE \
#   --epoch=$NUM_EPOCHS \
#   --num_nodes=1 \
#   --lr=$LR \
#   --optimizer_type=$OPTIMIZER \
#   --weight_decay=$WEIGHT_DECAY \
#   --warmup_steps=$WARMUP_STEPS \
#   --total_steps=$TOTAL_STEPS \
#   --use_one_cycle=$USE_ONE_CYCLE \
#   --accumulate_grad_batches=$GRAD_ACC \
#   --patience=$PATIENCE \
#   --save_top_k=$SAVE_TOP_K \
#   --use_wandb=$USE_WANDB \
#   --wandb_project=$WANDB_PROJECT

srun --gpus-per-node 4 --export=ALL python3 train_lightning.py \
  --outdir=$OUTPUT_DIR \
  --diffusion-mode=$DIFFUSION_MODE \
  --precomputed-dir=$PRECOMPUTED_DIR \
  --data-path=$DATA_FILE \
  --n-train=$N_TRAIN \
  --n-val=$N_VAL \
  --n-particles=$N_PARTICLES \
  --batch_size=$BATCHSIZE \
  --num_workers=$NUM_WORKERS \
  --t-steps=$T_STEPS \
  --gamma-min=$GAMMA_MIN \
  --gamma-max=$GAMMA_MAX \
  --t-gaus=$T_GAUS \
  --gamma-gaus=$GAMMA_GAUS \
  --schedule-type=$SCHEDULE_TYPE \
  --loss-type=$LOSS_TYPE \
  --time-weight-power=$TIME_WEIGHT_POWER \
  --loss-weight-power=$LOSS_WEIGHT_POWER \
  --model_size=$MODEL_SIZE \
  --epoch=$NUM_EPOCHS \
  --num_nodes=$NUM_NODES \
  --lr=$LR \
  --optimizer_type=$OPTIMIZER \
  --weight_decay=$WEIGHT_DECAY \
  --warmup_steps=$WARMUP_STEPS \
  --total_steps=$TOTAL_STEPS \
  --use_one_cycle=$USE_ONE_CYCLE \
  --accumulate_grad_batches=$GRAD_ACC \
  --patience=$PATIENCE \
  --save_top_k=$SAVE_TOP_K \
  --use_wandb=$USE_WANDB \
  --wandb_project=$WANDB_PROJECT
