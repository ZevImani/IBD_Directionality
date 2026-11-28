# Paper C roadmap

Living goal tracker, maintained by `/emd-manage` (`.claude/skills/emd-manage/SKILL.md`). Findings live in the READMEs; this file tracks what's done, what's next, and what's blocked.

**Last /emd-manage pass:** 2026-11-28 (`FND fine pitch`: FND options `bin_mm`/`width_mm`/`normalise`, studies `fnd_bins` + `fnd_landscape`, README issue 6 diagnosed; commits `30f36ca`, `d0b3b24`). Earlier 2026-11-28: `jobs` (read paper_main, CNN training and LDM regeneration; wrote `cnn_capacity.sh`, `crlb_angle.sh`). Previous: 2026-11-26 (first pass: reviews of emd_crlb and the LDM closure, a four-area audit, and paper_main prepared).

## Pillars
1. **Estimators, continuous vs cell readout**: centroid, FND, EMD/OT and CNN compared against the CRLB.
2. **Pitch dependence**: everything versus Δx, with per-pitch bounds.
3. **All angles**: performance is flat in θ_true and in lattice orientation.
4. **LDM generator**: generated IBD events keep the properties the analysis relies on (closure).

## Running / waiting on
- **Running (submitted 2026-11-28):** `cnn_capacity` (job 64372883, iaifi_gpu) and `crlb_angle` (job 64372939, sapphire). When they finish:
  - commit `results/studies/cnn_capacity/` (plots + logs) and `results/crlb/crlb_angle.*`, which the job is rewriting in the working tree now;
  - resize `slurm/cnn_capacity.sh` from `sacct -j 64372883 --format=Elapsed,MaxRSS` (its sizing was modelled).

## Next up
### Pillar 1
- [x] **Review `emd_crlb`** (2026-11-26, commit `22b58c2`; README open issue 8). Split-half EMD reaches η ≈ ½ of the CRLB (Θ/Θ_centroid = 1.29–1.48, about √2). With a 20N template it reaches η ≈ 0.9–1.0, the same as the centroid (Θ ratio 1.00–1.035), in both readouts. So "W1 saturates the CRLB" holds only for the large-template estimator, and EMD never beats the centroid.
- [x] **FND at fine pitch** (README open issue 6; diagnosed 2026-11-28, commits `30f36ca`, `d0b3b24`, interactive job 64375235). It is the histogram bin, not a bug.
  - In `fnd_bins` (K = 200, full circle, pitch 1/5/10/50 mm), only the FND bin is varied while the sample stays fixed. (Θ_centroid/Θ_FND)² depends on the bin alone. The best bin is about 50 mm, which gives η_rel ≈ 0.2 at every pitch. With bin = pitch, η_rel is 0.01 at 1 mm.
  - `fnd_landscape` shows the mechanism: the mean L(φ) is fine, but single trials at fine bins are Poisson coincidence noise. `normalise` changes nothing, and neither does a 900 mm grid at 1–5 mm.
  - The +94° bias at 1 mm, N = 100 comes from `np.argmin` breaking ties toward the scan start.
  - The angle study is unblocked as far as FND goes. Its FND entry should follow the decision below.
- [ ] **Tie-aware argmin** in `ScanMethod` (`dirreco/methods/template.py`: `refine_min` and the two `argmin` calls in `estimate`). Take the centre of the tied set. This is a numerical change for FND wherever ties occur (low N, fine pitch). It needs reruns of `paper_main` (FND rows), `angle_sweep`, `emd_compare`, `scaling`, `capacity_exposure`, `cnn_p50_check`, `cnn_capacity` and `smoke`, or a check that no trial in them ties. It is worth doing only if FND at bin = pitch stays in the paper below about 10 mm.
- [ ] **Paper-quality reruns**: `capacity_exposure`, `scaling`, `fnd_refine`, `smearing` and `phase_space` are at K = 5–25, some with ±15° windows. `paper_main` replaces most of them. It has landed (`d6698e7`), so decide which still need their own rerun.
- [x] **Headline study `paper_main`** ran at K = 200 (2026-11-26, job 63825859, 39:13 on 28 cores, MaxRSS 14.76 GiB; results committed in `d6698e7`). `emd_sliced_t20` matches the centroid at η ≈ 0.9–1.1 in continuous readout, in line with `emd_crlb`. Split-half `emd_sliced` and `emd_exact` sit at η ≈ 0.4–0.6. In cell-hop readout at 100–150 mm, `emd_sliced_disc_t20` stays near `centroid_disc` (η 0.53–0.67 vs 0.56–0.71). The findings still have to be written into `README.md`.
- [ ] **`cnn_capacity`**: all five checkpoints exist (2026-11-26; validation p5_cont 0.98–0.99× centroid, p150_disc about 1.0×, p150_cont 1.05–1.09×). The script is ready (`slurm/cnn_capacity.sh`). Done = `results/studies/cnn_capacity/` summary plus `capacity_cont`/`capacity_disc` at K = 200.

### Pillar 2
- [~] Per-pitch bounds in every figure: `capacity`, `methods` and `scaling` now draw the CRLB of each method's readout (commit `3f1b87c`). Still open:
  - the tracked PNGs update only when each study is re-plotted;
  - `summary.csv` `eta` is still computed against `theta0`, about 3% high;
  - the draft still uses Θ0 = 129.58;
  - in `paper_main`, `centroid_cont`'s Θ pulls against `theta0` have mean −0.04 and sd 1.16 over 70 points, min −3.0 (50 mm N = 1k and 100 mm N = 300 are about 13% below the bound). This is slightly overdispersed. Check whether `Theta_err` underestimates the scatter before any per-point η is quoted.
- [ ] `phase_space` was run at K = 5; rerun it, unless `paper_main` covers it.
- [ ] **Headline pitch figure** (from `paper_main`, whose data now exists at K = 200; decision 2026-11-28: K = 200 is enough, so plot ratios to the centroid or pool θ_true = 0/30 to tame the ±10% per-point η scatter): efficiency η vs Δx at fixed N for every shortlisted method, in both readouts, with a companion plot against exposure n_total. It needs a new `@figure` that reads `crlb.csv` (cell-hop exists only at ≥ 50 mm).
- [ ] `capacity`, `scaling` and `phase3d` show only the first θ_true. Add a `theta` option like `crlb()` has, so `paper_main`'s 30° rows can be shown.

### Pillar 3
- [ ] Rerun `angle_sweep` with the new CCW convention to check FND's 1–2° bias (README open issue 4).
- [ ] **Headline angle study `configs/paper_angle.yaml`**: θ_true from 0 to 45° in 5° steps, `same_samples: true`, pitches 150/50/5 mm, every shortlisted method, K ≥ 500. Report σ(θ) and bias(θ) relative to `centroid_cont`, as `cnn_angle` does. EMD shortlist: `emd_sliced` + `ref_mult: 20` and split-half.
- [ ] CRLB vs angle at 100 and 150 mm. Only 50 mm is done. Script ready: `sbatch slurm/crlb_angle.sh` (2026-11-28, `3217cde`).
- [x] `cnn_angle` at 50 mm, 0–45° (2026-11-25).

### Pillar 4
- [x] DDIM t=999 outlier fix plus `test_sampler.py` (commit `2c1e5fc`).
- [x] **Review closures** (2026-11-26, `ldm/README.md`). After the |r| cut, σ_gen/σ_real is 0.96–1.05 for every method, pitch and N, all within 1.5σ. The +0.3° centroid bias offset is consistent with pool noise: 1.9 / 1.6 / 0.9σ at 5 / 50 / 150 mm, once each pool's own direction error is included (`closure.py` now prints this, commit `df569e5`).
- [x] Ancestral sampler tested (`test_ancestral`, commit `09995c5`). With the exact denoiser: mean 0.000 mm, std −0.26%. The t = 999 error response is 1.01× that of a chain starting at 998, so no guard is needed.
- [x] **Ancestral regeneration `e137_ddpm`** (2026-11-26, jobs 63825910 + 63825923; results committed in `e9e86fd`). In the closure, σ_gen/σ_real is 0.93–1.08 and every bias pull is ≤ 2.0 (Σpull² = 47.5 for 36 correlated points). **0 generated events lie beyond the real max |r|, so no cut-closure is needed.** In `evaluate.py` (`ldm/samples/e137_ddpm/eval/report.txt`), classifier AUC = 0.5013 and θ0 gen/real = 1.002–1.009. Cell-hop χ²/ndf is still 1.33–1.49 at 50–150 mm against the real baseline's 0.80–1.25 (see the cell-hop item below), and std_x/std_y pulls are −4.0/−3.2 (0.4% narrow). Still to do: write this into `ldm/README.md`.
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
- **Made 2026-11-28:**
  - `paper_main` stays at K = 200, with no K = 500 rerun. The headline η figure should use ratios or pooled θ_true to handle the ±10% per-point scatter.
  - Keep `cnn/checkpoints/p50_e20`; the checkpoints are not stripped.
- **Still needed:**
  - **FND in the paper** (now unblocked; README issue 6). Options:
    - (a) report FND as defined (bin = pitch) at every pitch, with issue 6's explanation: "a histogram estimator loses resolution as Δx shrinks";
    - (b) also show FND with a fixed 50 mm bin (`bin_mm: 50`) as a best case, at most η ≈ 0.2 of the centroid;
    - (c) drop FND below about 25 mm.
    The answer decides whether the tie-aware argmin matters and what FND entries `paper_angle` gets.

## Verification owed (compute node)
- [x] `selftest_emd`: ALL PASS (2026-11-26, job 63819397, `354e6f9`), including check 1's cached template sort (difference exactly 0). `emd_sliced_t20` at N = 10k now takes 4.3 s per estimate.
- [x] Smoke without the geomloss methods (Sinkhorn ×3, `mmd_energy`), 1 core, job 63819397: all 12 methods run, and θ_true = 30° is recovered with the right sign. `theta0` matches `crlb.csv`.
- [ ] Full smoke including the geomloss methods on a GPU node. Nothing this pass touched them, so this is low priority. The CNN gating (`c70ea5d`) is exercised by the first `cnn_capacity` run.
- [x] `paper_main` K = 2 timing: 430 s on one core. The model held, and `slurm/paper_main.sh` is no longer provisional.
- [x] `paper_main` usage (job 63825859): 39:13 wall, MaxRSS 14.76 GiB, so `--mem` went from 28G to 19G (`a7fb5cc`).
- [ ] `cnn_capacity.sh` sizing is modelled: resize from `sacct` after its first run.

## Housekeeping
- [x] First `/emd-manage audit` pass (2026-11-26): dirreco, cnn, ldm and pipeline. Fixes applied in commits `be1bb4b`–`e29216e`.
- [x] `slurm/emd_crlb.sh` resized to 0:51/24G from job 63795499 (commit `3b8f966`). `reproduce_cpu.sh` and `crlb.sh` were resized too.
- [ ] `run.py --resume`: a run that times out loses everything. Seeds are per task, so resuming from `trials.csv` would be exact.
- [ ] Perf, not done: the discrete `HopLattice` and its 32 × S² argsort are rebuilt per zoom stage. FND's dense O(G²) loss could use only occupied bins (bit-exact for integer counts). Both matter only if cell-hop EMD or FND at 1 mm turns out to be the bottleneck.
- [ ] `ldm/submit_sample.sh` duplicates `submit_eval.sh`'s generation stage without the `test_sampler.py` guard. Drop it or add the guard.
