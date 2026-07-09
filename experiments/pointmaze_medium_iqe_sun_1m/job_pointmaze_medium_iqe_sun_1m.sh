#!/bin/bash
#SBATCH --job-name=pm_med_iqe_sun
#SBATCH --time=24:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=32
#SBATCH --gpus=v100:2
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/pointmaze_medium_iqe_sun_1m/slurm-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/pointmaze_medium_iqe_sun_1m/slurm-%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
set +u
source activate ogbench_torch
set -u

nvidia-smi || true
python run_batch_experiments.py experiments/pointmaze_medium_iqe_sun_1m
python plot_batch_coverage.py experiments/pointmaze_medium_iqe_sun_1m
