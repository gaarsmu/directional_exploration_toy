#!/bin/bash
#SBATCH --job-name=grid9_sun_iqe
#SBATCH --time=24:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=32
#SBATCH --gpus=v100:2
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/grid_nine_rooms_sun_vs_iqe/slurm-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/grid_nine_rooms_sun_vs_iqe/slurm-%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
source activate cleanrl

nvidia-smi || true
python run_batch_experiments.py experiments/grid_nine_rooms_sun_vs_iqe
python plot_batch_coverage.py experiments/grid_nine_rooms_sun_vs_iqe
