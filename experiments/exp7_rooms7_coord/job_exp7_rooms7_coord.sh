#!/bin/bash
#SBATCH --job-name=exp7_r7_coord
#SBATCH --time=24:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
#SBATCH --gpus=v100:2
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp7_rooms7_coord/slurm-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/exp7_rooms7_coord/slurm-%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
source activate cleanrl

plot_results() {
  python plot_batch_coverage.py experiments/exp7_rooms7_coord || true
}
trap plot_results EXIT

python run_batch_experiments.py experiments/exp7_rooms7_coord
plot_results
