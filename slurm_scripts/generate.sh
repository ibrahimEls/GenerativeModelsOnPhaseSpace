#!/bin/bash
#SBATCH --account=aip-yfkahn
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --time=4:00:00

# print this file content (so we have the job configuration saved in the logs)
cat $0

# ------- User-specific paths --------
REPO_DIR="/home/ibrahime/projects/aip-yfkahn/ibrahime/PhaseSpaceDiffusion/"

CHECKPOINT="/home/ibrahime/projects/aip-yfkahn/ibrahime/PhaseSpaceDiffusion/TrainedModels/_small_dsm_eps_N10_T5000_ibrahime/v3_small_dsm_eps_N10_T5000_ibrahime/checkpoints/last.ckpt"
CHECKPOINT= "/home/ibrahime/projects/aip-yfkahn/ibrahime/PhaseSpaceDiffusion/TrainedModels/_small_dsm_eps_N10_T5000_SARGE_N10_xi30_1M_ibrahime/v0_small_dsm_eps_N10_T5000_SARGE_N10_xi30_1M_ibrahime/checkpoints/last.ckpt"
#CHECKPOINT= "/home/ibrahime/projects/aip-yfkahn/ibrahime/PhaseSpaceDiffusion/TrainedModels/_small_dsm_eps_N10_T5000_SARGE_N10_xi40_1M_ibrahime/v0_small_dsm_eps_N10_T5000_SARGE_N10_xi40_1M_ibrahime/checkpoints/last.ckpt"

SAVE_PATH="/home/ibrahime/projects/aip-yfkahn/shared/gen_events/generated_dsm_eps_N10_100000_xi30.pt"
# ------------------------------------

# Generation
N_SAMPLES=100_000
BATCH_SIZE=5000
SEED=42

cd "$REPO_DIR/scripts"
source /home/ibrahime/torchvenv/bin/activate
export PYTHONPATH="$REPO_DIR:$PYTHONPATH"

python3 generate_samples.py \
  --checkpoint=$CHECKPOINT \
  --save-path=$SAVE_PATH \
  --n-samples=$N_SAMPLES \
  --batch-size=$BATCH_SIZE \
  --seed=$SEED
