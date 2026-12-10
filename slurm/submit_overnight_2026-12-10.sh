#!/bin/bash
# Submits the five Paper C paper-grade reruns set up on 2026-12-10 (commit ff7b76f). Run it, don't sbatch it:
#   bash slurm/submit_overnight_2026-12-10.sh
# Each study keeps its own submit script and resources (sizing in each header and in slurm/README.md):
#   landscape_paper           CPU, 2 cores, 2 GB, 15 min     Fig. 2 objective shapes, K = 200
#   landscape_paper_sinkhorn  2 GPUs, 2 cores, 4 GB, 4 h     Fig. 2 Sinkhorn curve, K = 20
#   smearing_paper            CPU, 36 cores, 57 GB, 40 min   vertex smearing section
#   capacity_paired           1 GPU, 2 cores, 6 GB, 35 min   Fig. 4, all four estimators on the same draws
#   paper_angle_fnd           CPU, 4 cores, 2 GB, 15 min     direction section, |sin| vs parabola
# Total GPUs: 3. Submissions are spaced 1 s apart (FASRC: 0.5-1 s).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/slurm_logs
for s in landscape_paper landscape_paper_sinkhorn smearing_paper capacity_paired paper_angle_fnd; do
    printf '%-26s ' "$s"
    sbatch --parsable "slurm/$s.sh"
    sleep 1
done
echo "Check in the morning with: sacct -u $USER -S today --format=JobID,JobName%26,State,Elapsed,MaxRSS"
