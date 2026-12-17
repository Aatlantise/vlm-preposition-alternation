#!/usr/bin/env bash
#SBATCH --job-name="vlm-cloze-l4"
#SBATCH --output="%x.o%j"
#SBATCH --time=12:00:00
#SBATCH --gres=gpu
#SBATCH --partition=spot
#SBATCH --mem=0
#SBATCH --mail-user=jm3743@georgetown.edu
#SBATCH --mail-type=END,FAIL

# Models up to 8B, on a 24 GB L4.
# Submit from the repo root: sbatch scripts/submit_l4.sh
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}" || exit 1
exec bash scripts/run_all.sh l4
