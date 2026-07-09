#!/bin/bash
#SBATCH --job-name=test_iqe_matrix
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=v100:1
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/test_rooms5_ohe_iqe_matrix_future/slurm-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/test_rooms5_ohe_iqe_matrix_future/slurm-%j.err

set -euo pipefail

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
source activate cleanrl

python run_batch_experiments.py experiments/test_rooms5_ohe_iqe_matrix_future
python plot_batch_coverage.py experiments/test_rooms5_ohe_iqe_matrix_future
