#!/bin/bash
#SBATCH --job-name=exp5_r3_bev_gpu
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gpus=v100:2
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp5_rooms3_bev/slurm-gpu-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp5_rooms3_bev/slurm-gpu-%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
source activate cleanrl

python run_batch_experiments.py experiments/exp5_rooms3_bev
python plot_batch_coverage.py experiments/exp5_rooms3_bev
