#!/usr/bin/env bash
# Runs Notebooks/gan.ipynb top to bottom on an ORCA GPU node and saves the executed copy (with all outputs)
# as Notebooks/gan_executed.ipynb. Submit from the repo root:   sbatch scripts/orca_gan_job.sh
# Watch progress:   squeue -u $USER      and      tail -f logs/gan_<jobid>.out
#SBATCH --job-name=gan
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/gan_%j.out
#SBATCH --error=logs/gan_%j.err
set -euo pipefail

module load python/3.12.12-gcc-13.4.0
source ~/venvs/dl-gan/bin/activate
nvidia-smi

# Full settings for a fast GPU (the notebook's defaults are sized for a Colab T4)
export EXP_EPOCHS=${EXP_EPOCHS:-60}
export FINAL_EPOCHS=${FINAL_EPOCHS:-200}
export RUN_ALL_EXPERIMENTS=${RUN_ALL_EXPERIMENTS:-1}
export GAN_SPECIES=${GAN_SPECIES:-jaguar}   # used by Section 9, since a batch job can't answer input()

cd "$SLURM_SUBMIT_DIR/Notebooks"
jupyter nbconvert --to notebook --execute gan.ipynb --output gan_executed.ipynb \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
echo "Done: Notebooks/gan_executed.ipynb, outputs in outputs/gan/"
