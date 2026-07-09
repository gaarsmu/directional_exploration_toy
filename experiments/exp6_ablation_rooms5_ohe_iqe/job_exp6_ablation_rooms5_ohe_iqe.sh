#!/bin/bash
#SBATCH --job-name=exp6_r5_ablate
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gpus=v100:2
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp6_ablation_rooms5_ohe_iqe/slurm-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp6_ablation_rooms5_ohe_iqe/slurm-%j.err

set -euo pipefail

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
source activate cleanrl

python run_batch_experiments.py experiments/exp6_ablation_rooms5_ohe_iqe
python plot_batch_coverage.py experiments/exp6_ablation_rooms5_ohe_iqe
