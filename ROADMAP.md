# Paper C roadmap

Living goal tracker, maintained by `/emd-manage` (`.claude/skills/emd-manage/SKILL.md`). Findings live in the READMEs; this file tracks what's done, what's next, and what's blocked.

**Last /emd-manage pass:** 2026-11-26 (first pass: reviews of emd_crlb and the LDM closure, a four-area audit, and paper_main prepared).

## Pillars
1. **Estimators, continuous vs cell readout**: centroid, FND, EMD/OT and CNN compared against the CRLB.
2. **Pitch dependence**: everything versus Δx, with per-pitch bounds.
3. **All angles**: performance is flat in θ_true and in lattice orientation.
4. **LDM generator**: generated IBD events keep the properties the analysis relies on (closure).

## Running / waiting on
- Nothing running as of 2026-11-26. **Ready for the user to submit** (commands in `slurm/paper_main.sh`, `cnn/README.md` and `ldm/submit_eval.sh`; sizing in `slurm/README.md`):
  1. `sbatch slurm/paper_main.sh`. It was timed on 2026-11-26 (job 63819397): 39.7 min expected on 28 cores, 0:51 requested.
  2. CNN: a 2-minute `cnn.benchmark` for 5 mm on an A100, then `p150_cont` and `p150_disc` (0:40 each), then `p5_cont` (provisional 6:30).
  3. LDM: ancestral regeneration, `N=2000000 SAMPLE_ARGS="--ddim-steps 0 --seed 1" bash ldm/submit_eval.sh logs/2026-11-17T00-25-22_ibd-ddpm/checkpoints/epoch=000137.ckpt e137_ddpm`. The checkpoint path is relative to `ldm/`.

## Next up
### Pillar 1
- [x] **Review `emd_crlb`** (2026-11-26, commit `22b58c2`; README open issue 8). Split-half EMD reaches η ≈ ½ of the CRLB (Θ/Θ_centroid = 1.29–1.48, about √2). With a 20N template it reaches η ≈ 0.9–1.0, the same as the centroid (Θ ratio 1.00–1.035), in both readouts. So "W1 saturates the CRLB" holds only for the large-template estimator, and EMD never beats the centroid.
- [ ] **FND at fine pitch** (README open issue 6). The audit (2026-11-26) found:
  - In `emd_compare`, FND's "σ ≈ 8° floor" at 5 and 1 mm is mostly the ±15° window: θ̂ is nearly uniform on it (median |θ̂| 5.8–9.3°, std 7.0–9.6°). The true error is likely larger. `ldm_closure` uses a ±30° window and also shows σ ≈ 8.7° at 5 mm.
  - Leads: `FND.loss` is an unnormalised count-histogram norm, and at fine pitch the grid is only 450 mm wide. Rotated events that leave the grid are dropped, so the in-grid count depends on φ. There are also integer-loss ties at low occupancy.
  - `paper_main` runs FND full-circle, which will show the real behaviour. Then run a `landscape` of FND at 1 and 5 mm and try a normalised loss as a diagnostic. A normalised loss is a numerical change.
- [ ] **Paper-quality reruns**: `capacity_exposure`, `scaling`, `fnd_refine`, `smearing` and `phase_space` are at K = 5–25, some with ±15° windows. `paper_main` replaces most of them. Decide which still need their own rerun after it lands.
- [ ] **Headline study `configs/paper_main.yaml`**: config written (commit `fa53a1e`), Slurm script provisional (`3b8f966`). Not run yet. The CNN goes in its own study (`cnn_capacity`), because it needs the 2M-event holdout cap.

### Pillar 2
- [~] Per-pitch bounds in every figure: `capacity`, `methods` and `scaling` now draw the CRLB of each method's readout (commit `3f1b87c`). Still open:
  - the tracked PNGs update only when each study is re-plotted;
  - `summary.csv` `eta` is still computed against `theta0`, about 3% high;
  - the draft still uses Θ0 = 129.58.
- [ ] `phase_space` was run at K = 5; rerun it, unless `paper_main` covers it.
- [ ] **Headline pitch figure** (from `paper_main`): efficiency η vs Δx at fixed N for every shortlisted method, in both readouts, with a companion plot against exposure n_total. It needs a new `@figure` that reads `crlb.csv` (cell-hop exists only at ≥ 50 mm).
- [ ] `capacity`, `scaling` and `phase3d` show only the first θ_true. Add a `theta` option like `crlb()` has, so `paper_main`'s 30° rows can be shown.

### Pillar 3
- [ ] Rerun `angle_sweep` with the new CCW convention to check FND's 1–2° bias (README open issue 4).
- [ ] **Headline angle study `configs/paper_angle.yaml`**: θ_true from 0 to 45° in 5° steps, `same_samples: true`, pitches 150/50/5 mm, every shortlisted method, K ≥ 500. Report σ(θ) and bias(θ) relative to `centroid_cont`, as `cnn_angle` does. EMD shortlist: `emd_sliced` + `ref_mult: 20` and split-half.
- [ ] CRLB vs angle at 100 and 150 mm (`python -m dirreco.fisher --pitches 100,150 --theta 0,5,...,45`). Only 50 mm is done.
- [x] `cnn_angle` at 50 mm, 0–45° (2026-11-25).

### Pillar 4
- [x] DDIM t=999 outlier fix plus `test_sampler.py` (commit `2c1e5fc`).
- [x] **Review closures** (2026-11-26, `ldm/README.md`). After the |r| cut, σ_gen/σ_real is 0.96–1.05 for every method, pitch and N, all within 1.5σ. The +0.3° centroid bias offset is consistent with pool noise: 1.9 / 1.6 / 0.9σ at 5 / 50 / 150 mm, once each pool's own direction error is included (`closure.py` now prints this, commit `df569e5`).
- [x] Ancestral sampler tested (`test_ancestral`, commit `09995c5`). With the exact denoiser: mean 0.000 mm, std −0.26%. The t = 999 error response is 1.01× that of a chain starting at 998, so no guard is needed.
- [ ] **Ancestral regeneration `e137_ddpm`** (decision 2026-11-26: option A) plus its closure. If any events lie beyond the real max |r|, run `submit_cut_closure.sh e137_ddpm`.
- [ ] Rewrite the draft's LDM section. It describes θ/pitch conditioning, but the model is an unconditional EventMLP on r. The new text should cover:
  - the architecture: 6 residual blocks of width 512, FiLM time conditioning, about 6M parameters;
  - the noise schedule (cosine, T = 1000) and the scaling x = r/50 mm;
  - the y-flip symmetry, and the vertex being uniform and independent of r;
  - the t = 999 sampler finding;
  - a table of `evaluate.py` metrics next to the real-vs-real baseline;
  - the closure figure.
- [ ] Pick which generator applications go in the paper (memory note `ldm-application-ideas`; also `ldm/README.md`).
- [ ] **Cell-hop mismatch** (`ldm/samples/e137_fix_cut/eval/report.txt`): χ²/ndf is 1.51 at 150 mm (p ≈ 0.07) and 1.27 at 5 mm (about 3σ), while the 2D 5 mm-bin χ² of r is 1.02. So the misfit is in the hop histogram, which also depends on vertex phase.
  - Check whether the real vertex phase is uniform (KS of v mod pitch).
  - Rerun `cell_hops` with real vertices plus generated r.
  - φ_xy KS p = 0.028.
- [ ] **CRLB computed from the generated pool vs the real pool**, per pitch, continuous and cell-hop. This needs a `--data DIR` option in `dirreco/fisher.py`.
- [ ] **Extend the closure** (`configs/ldm_closure.yaml`): add `emd_sliced` with `discrete: true` and the CNN, and go up to the largest N any chosen application uses.

### Paper draft sync
- [ ] Regenerate the draft's figures from `plot.py`. The current ones are Oct-2026 PDFs from the pre-refactor pipeline.
- [ ] Abstract: it claims Δx ∈ [1 µm, 200 mm], but the studies cover 0.5–150 mm. It also opens with two leftover questions.
- [ ] The "Algorithmic Capacity vs. Operational Exposure" section has the same paragraph twice (draft lines 521 and 524).
- [ ] **Abstract and Conclusions: replace "W1 saturates the CRLB"** with the `emd_crlb` result. W1 reaches the bound only with a near-noiseless template, where it equals the centroid. The two-sample W1 sits at η ≈ ½.

## Decisions (user)
- **Made 2026-11-26:**
  - EMD headline = `emd_sliced` + `ref_mult: 20` (continuous and cell-hop), with split-half as the two-sample reference and `emd_exact` as a small-N check.
  - CNN: train 5 mm (`p5_cont`) and 150 mm (`p150_cont`, `p150_disc`) ResNets. The CoordConv port is not planned.
  - LDM paper samples: option A, ancestral regeneration with `--seed 1`.
- **Still needed:**
  - `cnn/checkpoints/p50_e20` (553 MB, used by nothing): keep or delete? Finished runs' `last.pt` files could also be stripped of optimizer state to halve each directory.
  - Is K = 200 enough for `paper_main`'s headline efficiency figure (σ_err ≈ 5% in Θ, ±10% in η per point)? K = 500 would cost about 2.5× the compute.

## Verification owed (compute node)
- [x] `selftest_emd`: ALL PASS (2026-11-26, job 63819397, `354e6f9`), including check 1's cached template sort (difference exactly 0). `emd_sliced_t20` at N = 10k now takes 4.3 s per estimate.
- [x] Smoke without the geomloss methods (Sinkhorn ×3, `mmd_energy`), 1 core, job 63819397: all 12 methods run, and θ_true = 30° is recovered with the right sign. `theta0` matches `crlb.csv`.
- [ ] Full smoke including the geomloss methods on a GPU node. Nothing this pass touched them, so this is low priority. The CNN gating (`c70ea5d`) is exercised by the first `cnn_capacity` run.
- [x] `paper_main` K = 2 timing: 430 s on one core. The model held, and `slurm/paper_main.sh` is no longer provisional.
- [ ] `seff` on the first `paper_main` job: its memory (28G) is still modelled.

## Housekeeping
- [x] First `/emd-manage audit` pass (2026-11-26): dirreco, cnn, ldm and pipeline. Fixes applied in commits `be1bb4b`–`e29216e`.
- [x] `slurm/emd_crlb.sh` resized to 0:51/24G from job 63795499 (commit `3b8f966`). `reproduce_cpu.sh` and `crlb.sh` were resized too.
- [ ] `run.py --resume`: a run that times out loses everything. Seeds are per task, so resuming from `trials.csv` would be exact.
- [ ] Perf, not done: the discrete `HopLattice` and its 32 × S² argsort are rebuilt per zoom stage. FND's dense O(G²) loss could use only occupied bins (bit-exact for integer counts). Both matter only if cell-hop EMD or FND at 1 mm turns out to be the bottleneck.
- [ ] `ldm/submit_sample.sh` duplicates `submit_eval.sh`'s generation stage without the `test_sampler.py` guard. Drop it or add the guard.
