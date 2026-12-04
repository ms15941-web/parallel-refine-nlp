#!/bin/bash
# Copy-draft sanity: reuses v2 drafters/drafts; trains a short refiner to copy the draft.
# From repo root: bash slurm/submit_sanity_copy.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
mkdir -p logs results
C="--drafts drafts_v2.pt --drafterA drafterA2 --drafterB drafterB2 --ctc --upsample 2"
j=$(sbatch --parsable -J sanity_copy --time=1:00:00 slurm/run.sbatch \
  sanity_copy_draft.py --name sanity_copy_draft $C --steps 5000 --eval_every 1000 --warmup 500)
echo "sanity_copy=$j" | tee logs/sanity_copy_jobs.txt
echo "Watch: tail -f logs/sanity_copy-*.out  (or the slurm out for job $j)"
echo "Result JSON: results/sanity_copy_draft.json"
