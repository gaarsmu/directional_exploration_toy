#!/bin/bash
#SBATCH --job-name=exp6_td_iqe_v2
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gpus=v100:1
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp6_rooms5_ohe_iqe_training_modes/slurm-td-iqe-v2-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp6_rooms5_ohe_iqe_training_modes/slurm-td-iqe-v2-%j.err

set -euo pipefail

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
source activate cleanrl

python run_batch_experiments.py experiments/exp6_rooms5_ohe_iqe_training_modes --include '*td_iqe_v2*'
python plot_batch_coverage.py experiments/exp6_rooms5_ohe_iqe_training_modes
