#!/bin/bash
# paper_angle: the headline angle study (configs/paper_angle.yaml): centroid x2, full-circle FND, sliced EMD
# split-half and 20N template (continuous, and cell-hop from 50 mm up) at theta_true = 0-45 deg in 5-deg steps,
# pitch 150 / 50 / 5 mm, N = 300 and 3000, K = 500, same samples. 60 tasks. CPU only.
# Submit from the repo root:
#   sbatch slurm/paper_angle.sh
# Resume: if results/studies/paper_angle/logs/config.yaml exists, the script passes --resume, so it runs
#   only the grid points missing from trials.csv and a resubmission never wipes finished work. Otherwise it
#   starts a fresh run. To start over on purpose, move the old folder aside first (by hand).
#
# Done (2026-11-28): the resumed job 64537940 finished the 30 N = 3000 tasks in 28:42 (run 27.7 min),
#   MaxRSS 7.80 GiB, so the 41 min / 10G below had 1.4x / 1.3x headroom. The task times beat the model:
#   817-860 s at 150/50 mm and 741-752 s at 5 mm, against 927 / 900 / 800 s (slurm/README.md).
#
# Status (2026-11-28): the first submission, job 64386735 (40 workers, -t 23 min, holy8a30310), hit TIMEOUT
#   at 23:11. All 30 N = 300 tasks finished (135-320 s each; their rows are in trials.csv). None of the 30
#   N = 3000 tasks finished: each ran 1361 s without completing 500 trials, so > 2.67 s per trial.
#   What remains is 30 tasks, N = 3000, K = 500. run.py orders them by -N (stable), so in task order:
#   10 x 150 mm, 10 x 50 mm, 10 x 5 mm (imap_unordered, chunksize 1).
#
# Requests = 1.25 x MEASURED (sizing 2026-11-28):
#   Cost per N = 3000 trial (all 7 methods; no emd_exact at N = 3000) rises with workers per node:
#     16 workers: 1.8 s at 150/50 mm, 1.6 s at 5 mm, plus 27 s one-off setup per worker
#        (interactive job 64536612, holy8a24101, Xeon 8480CL: run.py ... --N 3000 --K 10 --jobs 16;
#        results/slurm_logs/paper_angle_timing_interactive.out. First wave 44.5-45.7 s per K = 10 task,
#        second wave 5 mm 16.1-16.4 s, 50 mm 17.7-17.9 s, so setup = 45.4 - 17.8 = 27 s.)
#     28 workers: ~1.9 s (paper_main, job 63825859: 400-408 s per K = 200 task at 150/50 mm).
#     40 (then 30) workers: > 2.67 s (job 64386735 above).
#   Probably memory-bandwidth contention from the sliced-EMD sorts of 60k-event templates.
#   (The old header's K = 2 one-core base x 1.2 load factor was wrong here; it is replaced by these.)
# Workers: 15, two waves, simulated with imap_unordered in task order:
#   wave 1: 10 x 150 mm + 5 x 50 mm, 27 + 500 x 1.8 = 927 s
#   wave 2:  5 x 50 mm (900 s) + 10 x 5 mm (800 s)       -> tasks done at 927 + 900 = 1827 s
#   16 workers gives the same 1827 s (the 16th worker idles in wave 2), so 15 saves a core; the load is
#   below the measured 16, so 1.8 s per trial is if anything high.
#   Option (b), 30 workers in one wave: 27 + 500 x r. r = 1.9-2.2 is interpolated (17.4-20.7 min total),
#   but job 64386735 ran its 30 N = 3k tasks for 1361 s (about 12 min at 40 busy workers, then 11 min at 30)
#   without finishing one, which needs r > 2.67 on average; with r = 2.2 at 30 workers the 40-worker phase
#   would have had to exceed ~3.3 s. So r at 30 is not trustworthy, and a timeout there loses all 30 tasks.
#   (b) requested ~26 min x 30 cores = 13 core-h vs (a) 41 min x 15 = 10.3 core-h. Chose (a): measured at
#   this load, fewer core-hours, easier to schedule, and the 15 wave-1 tasks survive a timeout via --resume.
# Time: 26 s start-up and event load (measured in 64386735) + 1827 s tasks + 90 s summary/plots over the
#   full 60-task trials.csv (1-1.5 min) = 1943 s = 32.4 min x 1.25 = 40.5 -> 41 min.
#   Breaks even at 2.32 s per trial (29% above measured); if the job still times out, the finished tasks are
#   kept in trials.csv and the same sbatch line resumes the rest.
# Memory: step MaxRSS 7.95 GiB (8339412K) for main + 16 workers at N = 3000 (64536612 step 0), x 1.25 = 9.9
#   -> 10G. (15 workers need a bit less. Cross-check: 64386735 peaked at 17.0 GiB (17774416K) on 40 workers;
#   the two fit ~1.9 GiB main + 0.38 GiB per worker -> 7.6 GiB for 15.) Workers' memory does not grow with K.
# Disk: trials.csv ends at ~20-30 MB (10.5 MB after the N = 300 half), untracked.
#SBATCH -J paper_angle
# Partition: sapphire only (the timings are Sapphire Rapids). If sapphire queues long:
#   sbatch -p sapphire,shared -t 00:53:00 slurm/paper_angle.sh
#   (assumes shared's untimed Cascade Lake cores are <= 1.3x slower; a timeout there now only costs the
#   unfinished tasks, since the next submission resumes)
#SBATCH -p sapphire
#SBATCH -c 15
#SBATCH --mem=10G
#SBATCH -t 00:41:00
#SBATCH -o results/slurm_logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# Mail goes to the address on your cluster account; add --mail-user=<address> on the sbatch line to override.

set -eo pipefail          # no -u yet: ~/.bashrc and conda's activate scripts use unset variables
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc >/dev/null 2>&1 || true
conda activate ldm
set -u
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
export CUDA_VISIBLE_DEVICES=""
JOBS=${JOBS:-$SLURM_CPUS_PER_TASK}
SAVED=results/studies/paper_angle/logs/config.yaml
if [ -f "$SAVED" ]; then
    MODE=resume; RESUME=--resume
else
    MODE=fresh;  RESUME=
fi
echo "=== paper_angle  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
if [ "$MODE" = resume ]; then
    echo "    ($SAVED exists: running only the grid points missing from trials.csv)"
else
    echo "    (no $SAVED: fresh run of all 60 grid points)"
fi
python run.py configs/paper_angle.yaml --jobs "$JOBS" $RESUME     # $RESUME unquoted: empty when fresh
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
