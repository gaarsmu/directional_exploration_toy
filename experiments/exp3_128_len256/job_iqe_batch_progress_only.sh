#!/bin/bash
#SBATCH --job-name=iqebatch_128_l256
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gpus=v100:1
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp3_128_len256/slurm-iqe-batch-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp3_128_len256/slurm-iqe-batch-%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
source activate cleanrl

nvidia-smi || true
python run_batch_experiments.py experiments/exp3_128_len256 \
  --include '*iqe_batch_random_progress*' \
  --include '*iqe_batch_covariance_progress*'
python plot_batch_coverage.py experiments/exp3_128_len256
