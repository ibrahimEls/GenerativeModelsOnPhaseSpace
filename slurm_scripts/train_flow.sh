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
DATA_PATH="/home/ibrahime/projects/aip-yfkahn/shared/SARGE_N10_xi30_1M.pt"
# ------------------------------------

# Diffusion mode
DIFFUSION_MODE="flow"

# Data
N_TRAIN=900_000
N_VAL=10_000
N_PARTICLES=10
BATCHSIZE=1024
NUM_WORKERS=7

# Flow matching: no schedule needed, t_steps is placeholder
T_STEPS=1
LOSS_TYPE="flow_vel"
FLOW_NSTEPS=128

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

srun --gpus-per-node 4 --export=ALL python3 train_lightning.py \
  --outdir=$OUTPUT_DIR \
  --diffusion-mode=$DIFFUSION_MODE \
  --data-path=$DATA_PATH \
  --n-train=$N_TRAIN \
  --n-val=$N_VAL \
  --n-particles=$N_PARTICLES \
  --batch_size=$BATCHSIZE \
  --num_workers=$NUM_WORKERS \
  --t-steps=$T_STEPS \
  --loss-type=$LOSS_TYPE \
  --flow-nsteps=$FLOW_NSTEPS \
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
