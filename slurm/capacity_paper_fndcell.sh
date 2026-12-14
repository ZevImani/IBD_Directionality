#!/bin/bash
# capacity_paper_fndcell: cell-hop FND (fnd discrete: true, 20N template; parabola, plus the |sin| fit for
# comparison, on shared loss curves) on capacity_paper's draws, for a like-for-like Paper C Fig. 4,
# exposure figure and comparison table (configs/capacity_paper_fndcell.yaml). 150 and 50 mm (FND), plus
# the cell centroid at every point as the draw check. 60 tasks, K = 200, theta_true 0/30,
# N = 100-10k and n_total = 1k-100k. CPU only.
# Submit from the repo root:
#   sbatch slurm/capacity_paper_fndcell.sh
# The script passes --resume when logs/config.yaml exists and equals the config (a timed-out run);
# otherwise it runs fresh, which replaces the study folder. Before a fresh run it keeps the previous
# trials.csv as $PREV below (results/slurm_logs/, gitignored).
#
# History: run 1 (job 1709174, 2026-12-11) had only fnd_sine_disc_t20. 2026-12-13: fnd_parab_disc_t20
# added, since the full-circle |sin| fit biases the cell-hop FND by -0.85 deg at 150 mm, theta_true = 30
# (FINDINGS issue 14); the paper figures use the |sin| fit (fnd_sine_disc_t20) since 2026-12-13.
#
# Steps:
#   1. preflight (~20 s): selftest_emd check 2 (cloud-in-cell templates; quarter-turn templates of the
#      cell-hop FND == direct) and check 3 for fnd_{sine,parab}_disc_t5 + centroid_disc (injection
#      recovery at 150/50 mm). Any FAIL stops the job before the run.
#   2. the run.
#   3. draw check: centroid_disc at 150/50 mm must equal capacity_paper's trial for trial (same draws),
#      and fnd_sine_disc_t20 must equal run 1's ($PREV). A mismatch stops the job before plotting.
#   4. paper figures, png + pdf, into each study's plots/:
#      capacity_paper/plots/{capacity_pitch_cell,exposure_pitch_cell}   (Fig. 4, Fig. 5; cell-hop FND, parabola)
#      landscape_paper/plots/landscape_shapes                           (Fig. 1 without the index-paired curve)
#      smearing_paper/plots/smearing                                    (Fig. S4)
#
# SIZING (measured, job 1709174, 2026-12-11): 24.5 min wall, 1.48 CPU-h on 4 cores (3.6 busy), MaxRSS
#   2.33 GB. Rerun with the parabola (job 2141507, 2026-12-13): 23.4 min wall, 1.41 CPU-h (90% of 4 cores),
#   MaxRSS 2.21 GB; the parabola reuses the sine method's loss curves, so it costs nothing extra.
#   The two dx = 50 mm, n_total = 1e5 tasks (R = 1.4M) take ~22 min each and set the wall time,
#   so more workers would not help. -t and --mem at ~1.15x measured; a timeout loses nothing (resubmit:
#   --resume keeps finished grid points).
#SBATCH -J capacity_paper_fndcell
#SBATCH -p sapphire,shared
#SBATCH -c 4
#SBATCH --mem=3G
#SBATCH -t 00:30:00
#SBATCH -o results/slurm_logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -eo pipefail          # no -u yet: ~/.bashrc and conda's activate scripts use unset variables
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc >/dev/null 2>&1 || true
conda activate ldm
set -u
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
JOBS=${JOBS:-$SLURM_CPUS_PER_TASK}
SAVED=results/studies/capacity_paper_fndcell/logs/config.yaml
PREV=results/slurm_logs/capacity_paper_fndcell_trials_20261211.csv     # run 1 (job 1709174), sine only
if [ -f "$SAVED" ] && python -c 'import sys, yaml; a, b = (yaml.safe_load(open(f)) for f in sys.argv[1:]); sys.exit(a != b)' \
        "$SAVED" configs/capacity_paper_fndcell.yaml; then
    MODE=resume; RESUME=--resume
else
    MODE=fresh; RESUME=
    T=results/studies/capacity_paper_fndcell/logs/trials.csv
    if [ -f "$T" ] && [ ! -f "$PREV" ]; then cp -p "$T" "$PREV"; echo "kept the previous trials as $PREV"; fi
fi
echo "=== capacity_paper_fndcell  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"

echo "=== 1. preflight $(date)"
python - <<'EOF'
import sys
import numpy as np
from dirreco import selftest_emd as st
from dirreco.data import load_events
rng = np.random.default_rng(1)
ev = load_events(max_events=3_000_000)
ok = st.check_cic(ev, rng)
ok &= st.check_recovery(ev, rng, only={"fnd_sine_disc_t5", "fnd_parab_disc_t5", "centroid_disc"})
print("PREFLIGHT", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
EOF

echo "=== 2. run $(date)"
python run.py configs/capacity_paper_fndcell.yaml --jobs "$JOBS" $RESUME --no-plot    # $RESUME unquoted: empty when fresh

echo "=== 3. draw check $(date)"
python - <<'EOF'
import sys
import pandas as pd
from dirreco import results
key = ["pitch_mm", "sweep_var", "N", "theta_true", "trial"]
a, b = (results.load_run(s).trials for s in ("capacity_paper", "capacity_paper_fndcell"))
a, b = (t[(t.method == "centroid_disc") & (t.pitch_mm >= 50)].set_index(key)["theta_hat"] for t in (a, b))
m = pd.concat([a.rename("old"), b.rename("new")], axis=1)
bad = int((m["old"] != m["new"]).sum())
print(f"centroid_disc at 150/50 mm: {len(m)} trials, {m['new'].notna().sum()} in the new run, {bad} differ", flush=True)
ok = bad == 0 and m.notna().all().all()
prev = "results/slurm_logs/capacity_paper_fndcell_trials_20261211.csv"    # = $PREV
try:
    p = pd.read_csv(prev)
except FileNotFoundError:
    print(f"no {prev}: reproduction check skipped", flush=True)
else:
    t = results.load_run("capacity_paper_fndcell").trials
    a, b = (x[x.method == "fnd_sine_disc_t20"].set_index(key)["theta_hat"] for x in (p, t))
    r = pd.concat([a.rename("old"), b.rename("new")], axis=1)
    bad2 = int((r["old"] != r["new"]).sum())
    print(f"fnd_sine_disc_t20 vs run 1: {len(r)} trials, {bad2} differ", flush=True)
    ok &= bad2 == 0 and r.notna().all().all()
sys.exit(0 if ok else 1)
EOF

echo "=== 4. plots $(date)"
python plot.py capacity_paper_fndcell --format png
python plot.py capacity_paper --figure capacity_pitch_cell --format png,pdf
python plot.py capacity_paper --figure exposure_pitch_cell --format png,pdf
python plot.py landscape_paper --figure landscape_shapes --format png,pdf
python plot.py smearing_paper --figure smearing --format png,pdf
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
