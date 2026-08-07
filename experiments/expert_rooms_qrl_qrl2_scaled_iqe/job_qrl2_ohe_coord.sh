#!/bin/bash
#SBATCH --job-name=scaled_qrl2_oc
#SBATCH --time=47:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gpus=v100:1
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/expert_rooms_qrl_qrl2_scaled_iqe/slurm-qrl2-ohe-coord-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/expert_rooms_qrl_qrl2_scaled_iqe/slurm-qrl2-ohe-coord-%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd /scratch/work/mustafa3/directional_exploration_toy
ml mamba
source activate cleanrl

run_size() {
  local room_size="$1"
  local encoding_dim="$2"
  python train_expert_gridworld_qrl.py \
    --algorithm qrl2 \
    --room-sizes "${room_size}" \
    --observation-types coord ohe \
    --dataset-dir datasets/gridworld_rooms_expert \
    --output-dir experiments/expert_rooms_qrl_qrl2_scaled_iqe/results \
    --encoding-dim "${encoding_dim}" \
    --iqe-dim-per-component 4 \
    --num-updates 500000 \
    --batch-size 128 \
    --num-future-samples 4 \
    --loss-report-interval 5000 \
    --eval-interval 50000
}

run_size 3 16
run_size 5 32
run_size 7 64
