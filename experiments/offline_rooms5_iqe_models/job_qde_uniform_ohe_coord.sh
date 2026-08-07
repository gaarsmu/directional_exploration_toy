#!/bin/bash
#SBATCH --job-name=offline_qde_uniform_ohe_coord
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=v100:1
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/offline_rooms5_iqe_models/slurm-qde-uniform-ohe-coord-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/offline_rooms5_iqe_models/slurm-qde-uniform-ohe-coord-%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
source activate cleanrl

python experiments/offline_rooms5_iqe_models/train_offline_gridworld_iqe.py \
  --observation-types one_hot coord \
  --training-modes qde_uniform matrix_qde_uniform \
  --num-updates 500000 \
  --loss-report-interval 5000 \
  --eval-interval 50000
