#!/bin/bash
#SBATCH --job-name=exp5_r7_ohe_sun
#SBATCH --time=24:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=32
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp5_rooms7_ohe/slurm-sun-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp5_rooms7_ohe/slurm-sun-%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
source activate cleanrl

python run_batch_experiments.py experiments/exp5_rooms7_ohe \
  --include 'sun_tabular_gridworld_sun_ohe_seed*'
python plot_batch_coverage.py experiments/exp5_rooms7_ohe
