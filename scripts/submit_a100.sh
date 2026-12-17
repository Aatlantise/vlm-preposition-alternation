#!/usr/bin/env bash
#SBATCH --job-name="vlm-cloze-a100"
#SBATCH --output="%x.o%j"
#SBATCH --time=8:00:00
#SBATCH --gres=gpu:7g.94gb:1
#SBATCH --mincpus=4
#SBATCH --mem=64G
#SBATCH --mail-user=jm3743@georgetown.edu
#SBATCH --mail-type=END,FAIL

# 11B-32B models, on a 94 GB slice (the 32B ones have about 65 GB of weights).
# Submit from the repo root: sbatch scripts/submit_a100.sh
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}" || exit 1
exec bash scripts/run_all.sh a100
