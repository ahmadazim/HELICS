#!/usr/bin/env bash
#SBATCH --job-name=helics_job
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

set -euo pipefail

# Submit with local cluster choices outside git, for example:
# sbatch --partition <partition> --account <account> scripts/slurm_template.sh scripts/conditional_usit_train.sh

mkdir -p logs
TARGET_SCRIPT="${1:?Usage: sbatch scripts/slurm_template.sh scripts/<workflow>.sh}"
shift
bash "${TARGET_SCRIPT}" "$@"
