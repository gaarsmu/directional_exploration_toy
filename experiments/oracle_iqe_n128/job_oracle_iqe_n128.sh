#!/bin/bash
#SBATCH --job-name=oracle_iqe_n128
#SBATCH --time=08:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=v100:1
#SBATCH --output=/scratch/work/mustafa3/directional_exploration_toy/experiments/oracle_iqe_n128/slurm-%j.out
#SBATCH --error=/scratch/work/mustafa3/directional_exploration_toy/experiments/oracle_iqe_n128/slurm-%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

cd /scratch/work/mustafa3/directional_exploration_toy

ml mamba
source activate cleanrl

python train_true_q_mrn.py \
  --n 128 \
  --n-envs 16 \
  --num-updates 20000 \
  --batch-size 1024 \
  --n-eval 1000 \
  --value-architecture iqe \
  --encoding-dim 16 \
  --iqe-dim-per-component 4 \
  --iqe-reduction maxmean \
  --encoding-layer-norm \
  --representation-l2-weight 0 \
  --eval-dir experiments/oracle_iqe_n128
