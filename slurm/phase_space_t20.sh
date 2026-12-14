#!/bin/bash
# phase_space_t20 (configs/phase_space_t20.yaml): Paper C Fig. 2 candidate with three panels. EMD and FND
# with Fig. 3's settings (20N templates; FND |sin| fit + parabola on shared loss curves) over phase_space_fine's
# grid: 12 pitches (0.5-150 mm) x 15 N, theta_true = 0, K = 200; EMD/FND at N <= 100k (FND 1-150 mm), centroids
# at every N. A 2-task array, one GPU per task: task i runs shard i/2 of the grid (run.py --shard, seeds of the
# full grid, checked equal to an unsharded run 2026-12-13), and phase_space_t20_merge.sh joins the shards.
# Submit both from the repo root (the merge waits for the array):
#   JID=$(sbatch --parsable slurm/phase_space_t20.sh) && sbatch --dependency=afterok:$JID slurm/phase_space_t20_merge.sh
#
# TIMED 2026-12-13 (interactive gpu_test 2314301, A100 MIG 3g.20gb, 4 cores, holygpu7c26105), K = 2, --jobs 4,
#   N <= 100k only (the N = 200k/500k points run centroids only: seconds):
#   run 79.3 s, 315.5 s of task time summed over 156 tasks; longest task 31.8 s (N = 100k at 0.5-3 mm:
#   EMD with a 2M-event template, plus FND at G = 450 at 1 mm). sacct step MaxRSS 3.95 GB; CPU 2.8 cores
#   busy of 4 during the run (user 224 s / 79 s; workers wait on the GPU).
# Model: phase_space_fine's measured full/K = 2 ratio at N = 5k-100k on a MIG slice was 66-120; take 110:
#   315.5 x 110 = 34,700 worker-s, ~17,350 per shard (shards alternate down the list sorted by N, so each
#   gets two of the four slowest points). 6 workers on a full A100: per-task slowdown assumed 1.3x
#   (phase_space_fine: 1.9x at 12 workers; unmeasured at 6) -> 17,350 x 1.3 / 6 = 63 min. The floor is the
#   slowest task, 31.8 x 110 x 1.3 = 76 min, started in the first wave -> ~80 min x 1.25 (extrapolation from
#   K = 2) = 100 min -> -t 01:45:00. (One GPU with 4 workers: ~3.1 h.)
# Cores: 6 workers at ~0.7 core each (2.8 of 4 measured) = 4.2 -> -c 5, --jobs 6 (GPU-bound workers).
# Memory: 3.95 GB at 4 workers = ~0.75 main + ~0.8 per worker -> 0.75 + 6 x 0.8 = 5.55 x 1.15 = 6.4 -> 7G.
# MEASURED 2026-12-13/14 (array 2316849, full A100-80GB, holygpu8a27103, 6 workers): task 0 33:44, task 1
#   37:33 (2.8x faster than the model above: the K = 2 x 110 extrapolation and the 1.3x slowdown were both
#   high); TotalCPU 2:45 / 3:03 h = 4.9 of 5 cores busy; MaxRSS 6.84 / 6.45 GB (98% of the 7G request).
#   Requests now 1.15x measured: -t 00:45:00 (was 01:45:00), --mem=8G (was 7G); -c 5 kept.
#   Merge (job 2316850): 45 s, MaxRSS 0.14 GB as sampled; 2G kept, since the event pool loads at start-up.
# Resume: a shard whose results/studies/phase_space_t20_shard<i>of2/logs/config.yaml exists resumes, so
#   resubmitting after a timeout only reruns the missing tasks (resubmit one task with --array=<i>).
# Partition: iaifi_gpu, 1 GPU per task, 2 GPUs (budget 2-3). Disk: ~20 MB of trials in total.
#SBATCH -J phase_space_t20
#SBATCH -p iaifi_gpu
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH -c 5
#SBATCH --mem=8G
#SBATCH -t 00:45:00
#SBATCH -o results/slurm_logs/%x-%A_%a.out
#SBATCH --mail-type=END,FAIL
# Mail goes to the address on your cluster account; add --mail-user=<address> on the sbatch line to override.
set -eo pipefail          # no -u yet: ~/.bashrc and conda's activate scripts use unset variables
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc >/dev/null 2>&1 || true
conda activate ldm
set -u
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
nvidia-smi -L
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA: emd_sliced_t20 has device: cuda'"
JOBS=${JOBS:-6}
I=$SLURM_ARRAY_TASK_ID; NSH=2
SAVED=results/studies/phase_space_t20_shard${I}of${NSH}/logs/config.yaml
if [ -f "$SAVED" ]; then
    MODE=resume; RESUME=--resume
else
    MODE=fresh;  RESUME=
fi
echo "=== phase_space_t20 shard $I/$NSH  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
python run.py configs/phase_space_t20.yaml --shard "$I/$NSH" --jobs "$JOBS" --no-plot $RESUME
echo "=== done $(date)   (check usage afterwards with: seff ${SLURM_ARRAY_JOB_ID}_${I})"
