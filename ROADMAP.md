# Paper C roadmap

Living goal tracker, maintained by `/emd-manage` (`.claude/skills/emd-manage/SKILL.md`). Findings live in the READMEs; this file tracks what's done, what's next, and what's blocked.

**Last /emd-manage pass:** 2026-12-01 (`jobs`, sixth: `scan_window` landed after resume job 65171119; findings in README issues 11 and 12 (`28db577`), usage recorded (`e218a08`). Nothing is left to run on Slurm.) Fifth `jobs` pass 2026-12-01 ( `scan_window` job 65105639 timed out at 41 min with 20 of 27 grid points; `slurm/scan_window.sh` now resumes the 7 lost N = 1k tasks (`c371785`); committed the slurm-planner partition rule (`5fd64b6`).) Fourth `jobs` pass 2026-11-29: landed `paper_angle` (flat in θ; `24130a5`, `aad7d48`), fixed the pooled-angle bootstrap CIs (`cea467a`), and added the headline pitch figures (`207c62a`). LDM decision: closure only. Third `jobs` pass 2026-11-28: `paper_angle` timed out half done. Added `run.py --resume` (`ce69319`, verified bit-identical) and resized `slurm/paper_angle.sh` from a measured timing (`9b96aae`). Tracked `fnd_landscape`'s landscape.csv (`7b7d0fd`).) Second `jobs` pass 2026-11-28: landed `crlb_angle` and `cnn_capacity` (`2e67bcb`, `737de5c`), resized their scripts, wrote `configs/paper_angle.yaml` + `slurm/paper_angle.sh` (`5000a53`, `0a68fec`), and retired the exploratory studies (`eb224a5`). Earlier 2026-11-28: `FND fine pitch` (`30f36ca`, `d0b3b24`, tie-aware argmin `a16cfaa`, `paper_main_fnd` rerun) and the first `jobs` pass. Previous: 2026-11-26 (first pass: reviews of emd_crlb and the LDM closure, a four-area audit, and paper_main prepared).

## Pillars
1. **Estimators, continuous vs cell readout**: centroid, FND, EMD/OT and CNN compared against the CRLB.
2. **Pitch dependence**: everything versus Δx, with per-pitch bounds.
3. **All angles**: performance is flat in θ_true and in lattice orientation.
4. **LDM generator**: generated IBD events keep the properties the analysis relies on (closure).

## Running / waiting on
- Nothing on Slurm for this project (2026-12-01). Job 65096616 (`submit_ldm_photons.sh`) belongs to `~/latent-diffusion`, not here.
- Done 2026-12-01: `scan_window` (job 65105639 timed out at 20/27; resume job 65171119, 41:56, MaxRSS 5.44 GiB against 53 min / 10G; `28db577`, `e218a08`).
- Done 2026-11-28: `paper_angle` (jobs 64386735 + 64537940 resumed, `24130a5`; 28:42, MaxRSS 7.80 GiB against 41 min / 10G), `crlb_angle` (job 64372939, `2e67bcb`) and `cnn_capacity` (job 64372883, `737de5c`; rerun on interactive 64386842, `690bb04`).

## Max's review (2026-11-29; `emails/ZEV_PAPER_C_RESULTS_REVIEW_2026-11-29.md`)
Max audited commit `a67cb2e`. He confirmed the summary ratios, the CNN capacity numbers and the index-pairing diagnosis, and asked for the items below. Proposed schedule (Max): presentation-ready draft Nov 30 – Dec 1, rough draft to circulate Dec 4, integrated draft Dec 11. The Frontiers deadline is Dec 28–29; confirm in the portal.
- [ ] **Reply to Max**: accept or adjust the schedule, the meetings (Mon/Tue 3 PM HST), and a Zoom time.
- [ ] **Share artifacts** (outside git, e.g. a tarball on a shared drive): every `results/studies/*/logs/trials.csv`; `ldm/samples/e137_ddpm/eval/{report.txt,metrics.json}` and the sample metadata; CNN checkpoint training configs/hparams (not necessarily the weights); the commit → run mapping.
- [x] **Scan-window replay** (**done 2026-12-01**, `28db577`, README issue 12: the low-N edge is the window. Against the centroid clipped to ±15°, windowed `emd_sliced` is 1.10–1.44× worse in RMSE; it beats the unclipped centroid only at N = 100, 5–50 mm, θ_true inside the window (0.77–0.86). At θ_true = 25° the window pins θ̂ with a −10 to −15° bias. Full circle: `emd_sliced`/centroid 1.31–1.51, the split-half √2; `mmd_energy` ≈ `emd_sliced`.) New study, e.g. `configs/scan_window.yaml`; GPU node because MMD/Sinkhorn use geomloss). **2026-11-30:** `configs/scan_window.yaml` and `@figure scan_window` (σ, bias, RMSE, the fraction at or beyond ±15° and the outlier rate, with the ±15°-clipped centroid computed post hoc) are in. K = 200 ran in jobs 65105639 + 65171119. This tests whether `emd_compare`'s low-N "advantage over the centroid" comes from its truth-centred ±15° window. Design:
  - The same samples for every method. Each scan method runs twice: with a fixed `scan: [-15, 15, 1]` and with a full-circle zoom (as in `paper_main`).
  - Methods: `emd_sliced` (mean), `emd_sliced_max`, `mmd_energy`, `mmd_gaussian50`, `mmd_laplacian50`, and the centroids.
  - θ_true 0, 10 and 25°, with the window fixed at ±15°, not moved with the truth. N 100/300/1000, pitch 150/50/5 mm, K = 200 (cut if the timing says so).
  - Report σ, bias, RMSE, the boundary-hit rate (θ̂ at ±15°) and the outlier rate. Include a window-clipped centroid as the fair comparator (post hoc from `trials.csv`).
- [x] **Solver equivalence** (**done 2026-12-01**, `28db577`, README issue 11: in `scan_window`, exact/sliced 1.00–1.10, Sinkhorn/sliced 1.01–1.12, Sinkhorn/exact 1.00–1.09; sliced is never significantly worse. Sinkhorn is ~8% worse than both at 5 and 50 mm, N = 1k (CI above 1), not investigated: maybe the ε-scaling 0.9 or the 1 mm blur. 2026-11-30: paired exact/sliced from `paper_main` done, README issue 11: 0.99–1.03 at N = 1k, exact 1–11% worse at N ≤ 300; `emd_exact_full` + `emd_sinkhorn_full` added to `scan_window`, results pending) (Max: "show or cite that simplex, Sinkhorn and sliced are equally good"). Paired `emd_exact`/`emd_sliced` ratios at N ≤ 1000 already exist in `paper_main`'s `trials.csv` (full circle, K = 200), so they need no new compute. Add `emd_sinkhorn` at full circle, in the replay study or a small separate one. Cite: sliced W1 is a metric but differs from W1 (Bonnotte 2013; Nadjahi et al. 2020).
- [x] **Wording fixes** (READMEs now; draft later). Done in the READMEs 2026-11-30. Figure legends still show the config key `emd_paired`: renaming the method would break the saved runs and legacy readers, so the draft caption should say "index-paired proxy". The draft side is still open:
  - Name `emd_paired` the "index-paired proxy" (a fixed coupling, an upper bound on empirical OT) in labels and docs. List which old figures/tables used it.
  - "Never beats the centroid" → "no significant advantage over the centroid on the tested grid".
  - Cell-readout EMD exists only at pitch ≥ 50 mm in `paper_main`, so "every pitch, both readouts" is wrong.
  - CNN: qualify "no extra bias / flat in angle" with the 0.1–0.15° orientation bias (`cnn/README.md`). There is no 5 mm cell model. Call it ResNet-50, distinct from Max's CoordConv MTCNN.
  - DDPM closure: θ = 0 only, ±30° scan, usable fraction −1.4% at 150 mm. Width −0.4% (pulls −4.0/−3.2), cell-hop χ²/ndf 1.33–1.49, 50 mm p = 0.003. "<1%" refers to θ0 gen/real, not to every closure point. AUC is evidence for one classifier only.
  - Keep the centroid's Θ0 separate from the Fisher bound (`results/crlb/crlb.csv`). State N_ref with every EMD efficiency.
  - `paper_main`'s FND rows are stale; the plots take FND from `paper_main_fnd`. Say so where the CSV is cited.
- [ ] Max's legacy `run_production_exposure_suite_v3_0.py` uses a 90 × 90 grid at 5 mm, but the draft's Table I says 89 × 89. That's on the draft side; mention it in the reply, no code needed here.

## Next up
### Pillar 1
- [x] **Review `emd_crlb`** (2026-11-26, commit `22b58c2`; README open issue 8). Split-half EMD reaches η ≈ ½ of the CRLB (Θ/Θ_centroid = 1.29–1.48, about √2). With a 20N template it reaches η ≈ 0.9–1.0, the same as the centroid (Θ ratio 1.00–1.035), in both readouts. So "W1 saturates the CRLB" holds only for the large-template estimator, and EMD never beats the centroid.
- [x] **FND at fine pitch** (README open issue 6; diagnosed 2026-11-28, commits `30f36ca`, `d0b3b24`, interactive job 64375235). It is the histogram bin, not a bug.
  - In `fnd_bins` (K = 200, full circle, pitch 1/5/10/50 mm), only the FND bin is varied while the sample stays fixed. (Θ_centroid/Θ_FND)² depends on the bin alone. The best bin is about 50 mm, which gives η_rel ≈ 0.2 at every pitch. With bin = pitch, η_rel is 0.01 at 1 mm.
  - `fnd_landscape` shows the mechanism: the mean L(φ) is fine, but single trials at fine bins are Poisson coincidence noise. `normalise` changes nothing, and neither does a 900 mm grid at 1–5 mm.
  - The +94° bias at 1 mm, N = 100 comes from `np.argmin` breaking ties toward the scan start.
  - The angle study is unblocked as far as FND goes. Its FND entry should follow the decision below.
- [x] **Tie-aware argmin** (2026-11-28, commit `a16cfaa`; FND rerun `paper_main_fnd`, job 64375235). Tied minima resolve to the centre of the tied run. FND's bias at 1 mm, N = 100 went from +94° to −1°, and its efficiency is unchanged. EMD is unchanged, since its losses never tie.
  - **Still stale (predate the fix): the FND rows** of `paper_main` (use `paper_main_fnd`), `angle_sweep`, `emd_compare`, `scaling`, `capacity_exposure` and `cnn_p50_check`, and **`cnn_capacity` (job 64372883, running now)**. Its FND rows at N ≤ 1k need a rerun before they are quoted; the CNN and centroid rows are fine.
  - The headline pitch figure should take FND from `paper_main_fnd`.
- [x] **Paper-quality reruns: none.** Decision 2026-11-28: the K = 5–25 studies (and the stale-FND ones) are retired as exploratory, with no reruns (README Studies note, `eb224a5`).
- [x] **Headline study `paper_main`** ran at K = 200 (2026-11-26, job 63825859, 39:13 on 28 cores, MaxRSS 14.76 GiB; results committed in `d6698e7`). `emd_sliced_t20` matches the centroid at η ≈ 0.9–1.1 in continuous readout, in line with `emd_crlb`. Split-half `emd_sliced` and `emd_exact` sit at η ≈ 0.4–0.6. In cell-hop readout at 100–150 mm, `emd_sliced_disc_t20` stays near `centroid_disc` (η 0.53–0.67 vs 0.56–0.71). Findings written into README issue 10 (2026-11-29, `207c62a`).
- [x] **`cnn_capacity`** ran at K = 200 (2026-11-28, job 64372883, `737de5c`; `cnn/README.md`). CNN/centroid Θ: cell readout 1.006 (150 mm), 0.988 (50); exact positions 1.073 (150), 1.039 (50), 0.975 (5 mm, about at the CRLB). No CNN-specific bias. Rerun after the tie fix on interactive job 64386842 (`690bb04`): centroid rows bit-identical, CNN within 10⁻⁴, FND updated. **Done.** Earlier: all five checkpoints exist (2026-11-26; validation p5_cont 0.98–0.99× centroid, p150_disc about 1.0×, p150_cont 1.05–1.09×). The script is ready (`slurm/cnn_capacity.sh`). Done = `results/studies/cnn_capacity/` summary plus `capacity_cont`/`capacity_disc` at K = 200.

### Pillar 2
- [~] Per-pitch bounds in every figure: `capacity`, `methods` and `scaling` now draw the CRLB of each method's readout (commit `3f1b87c`). Still open:
  - the tracked PNGs update only when each study is re-plotted;
  - `summary.csv` `eta` is still computed against `theta0`, about 3% high;
  - the draft still uses Θ0 = 129.58;
  - in `paper_main`, `centroid_cont`'s Θ pulls against `theta0` have mean −0.04 and sd 1.16 over 70 points, min −3.0 (50 mm N = 1k and 100 mm N = 300 are about 13% below the bound). **Mostly explained (2026-11-29):** with `same_samples` the θ = 0 and 30° rows are the same events (identical residuals for continuous readout), so there are only 35 independent points, and sd 1.16 ± 0.14 is consistent with 1. Quote ratios, not per-point η (README issue 10).
- [x] `phase_space` (K = 5): retired, not rerun (decision 2026-11-28).
- [x] **Headline pitch figure** (2026-11-29, `207c62a`; README issue 10): `@figure pitch` in three views (`paper_main/plots/pitch_eta.png`, `pitch_ratio.png`, `pitch_exposure.png`) at N = 100/1k/10k, both readouts, FND from `paper_main_fnd`. **Pooling θ_true does not tame the scatter** (decision 2026-11-28 assumed it would): `paper_main` uses `same_samples`, so the two angles share their events. The paired ratio to the centroid is the clean view: `emd_sliced(_disc)_t20` is 0.97–1.07 at every pitch, split-half 1.2–1.6, FND 1.7 (150 mm) to 6–11.5 (1 mm). The pooled-angle CIs were too narrow by √n_angles until `cea467a`.
  - Still open: which view(s) the paper uses, and the draft caption.
- [ ] `capacity`, `scaling` and `phase3d` show only the first θ_true. Add a `theta` option like `crlb()` has, so `paper_main`'s 30° rows can be shown.

### Pillar 3
- [x] `angle_sweep`: retired (2026-11-28). FND's 1–2° bias (README open issue 4) will be checked in `paper_angle`, which includes FND at 0–45°.
- [x] **Headline angle study `paper_angle`** (2026-11-28, jobs 64386735 + 64537940, K = 500; `24130a5`, README issue 9). All 14 cell-readout σ(θ) curves are consistent with flat (paired-bootstrap GLS χ²/9 = 6.4–15.5, p = 0.08–0.69). Continuous rows are identical across θ by construction (same samples + rotation equivariance), so they show equivariance, not measured isotropy. |bias| ≤ 0.72°, every pull ≤ 2.7. FND's old 1–2° bias (issue 4) is not reproduced: |bias| ≤ 0.41°.
- [x] CRLB vs angle at 100 and 150 mm (2026-11-28, job 64372939, `2e67bcb`). The cell-hop CRLB is flat: 125.97–126.07 at 100 mm and 116.84–117.06 at 150 mm (≤ 0.2%).
- [x] `cnn_angle` at 50 mm, 0–45° (2026-11-25).

### Pillar 4
- [x] DDIM t=999 outlier fix plus `test_sampler.py` (commit `2c1e5fc`).
- [x] **Review closures** (2026-11-26, `ldm/README.md`). After the |r| cut, σ_gen/σ_real is 0.96–1.05 for every method, pitch and N, all within 1.5σ. The +0.3° centroid bias offset is consistent with pool noise: 1.9 / 1.6 / 0.9σ at 5 / 50 / 150 mm, once each pool's own direction error is included (`closure.py` now prints this, commit `df569e5`).
- [x] Ancestral sampler tested (`test_ancestral`, commit `09995c5`). With the exact denoiser: mean 0.000 mm, std −0.26%. The t = 999 error response is 1.01× that of a chain starting at 998, so no guard is needed.
- [x] **Ancestral regeneration `e137_ddpm`** (2026-11-26, jobs 63825910 + 63825923; results committed in `e9e86fd`). In the closure, σ_gen/σ_real is 0.93–1.08 and every bias pull is ≤ 2.0 (Σpull² = 47.5 for 36 correlated points). **0 generated events lie beyond the real max |r|, so no cut-closure is needed.** In `evaluate.py` (`ldm/samples/e137_ddpm/eval/report.txt`), classifier AUC = 0.5013 and θ0 gen/real = 1.002–1.009. Cell-hop χ²/ndf is still 1.33–1.49 at 50–150 mm against the real baseline's 0.80–1.25 (see the cell-hop item below), and std_x/std_y pulls are −4.0/−3.2 (0.4% narrow). Written into `ldm/README.md` 2026-11-29, with the marginals figure (`ldm/figures/marginals_e137_ddpm.png`).
- [x] Rewrite the draft's LDM section (2026-12-11: new §2.7 in zev_draft with the architecture, split, sampler, `evaluate.py` numbers and the closure; the conditioning text was already gone). Was: it describes θ/pitch conditioning, but the model is an unconditional EventMLP on r. The new text should cover:
  - the architecture: 6 residual blocks of width 512, FiLM time conditioning, about 6M parameters;
  - the noise schedule (cosine, T = 1000) and the scaling x = r/50 mm;
  - the y-flip symmetry, and the vertex being uniform and independent of r;
  - the t = 999 sampler finding;
  - a table of `evaluate.py` metrics next to the real-vs-real baseline;
  - the closure figure.
- [x] Pick which generator applications go in the paper. **Decision 2026-11-29: closure only.** The generator is presented as validated (closure + `evaluate.py`), with no downstream use in the paper.
- [x] **Cell-hop mismatch: diagnosed 2026-11-29 (login-node probe, 1M events per sample, `e137_ddpm`). The cause is the 0.4% width deficit, not the vertices.** Details in `ldm/README.md`.
  - The real vertex phase is uniform: KS of v_x mod pitch has p = 0.96 / 1.0 / 0.12 at 50 / 100 / 150 mm. Real r with uniform vertices gives 1.29 / 1.43 / 0.76, against 1.25 / 1.02 / 0.80 with its own vertices, which is within single-draw noise.
  - Generated r with *real* vertices doesn't help (χ²/ndf 1.39 / 1.80 / 1.22).
  - Scaling generated r by 1.004 brings χ²/ndf to 1.36 / 1.18 / 0.98, at baseline for 100 and 150 mm. Scaling by 1.008 makes it worse again. The generator has 1.0 / 0.5 / 0.35% too many zero-hop events.
  - Only 50 mm is significant (p = 0.003). At ndf 19–29 the sd of χ²/ndf is 0.26–0.32, so the 100 and 150 mm values are about 1σ.
  - About 0.26 points of the 0.4% are the ancestral sampler's own exact-denoiser bias (`test_sampler.py`); DDIM-1000's is 0.12%. No action under closure-only: θ₀ gen/real = 1.002–1.009 and the closure passes.
- [ ] (Optional under closure-only) **CRLB computed from the generated pool vs the real pool**, per pitch, continuous and cell-hop. This needs a `--data DIR` option in `dirreco/fisher.py`.
- [x] ~~Extend the closure~~: not needed (closure-only decision 2026-11-29). The existing closure covers the paper's use.

### Paper draft sync
- [ ] Regenerate the draft's figures from `plot.py`. The current ones are Oct-2026 PDFs from the pre-refactor pipeline.
- [ ] Abstract: it claims Δx ∈ [1 µm, 200 mm], but the studies cover 0.5–150 mm. It also opens with two leftover questions.
- [ ] The "Algorithmic Capacity vs. Operational Exposure" section has the same paragraph twice (draft lines 521 and 524).
- [ ] **Abstract and Conclusions: replace "W1 saturates the CRLB"** with the `emd_crlb` result. W1 reaches the bound only with a near-noiseless template, where it equals the centroid. The two-sample W1 sits at η ≈ ½.
- [x] FND refinement at paper grade (`fnd_refinement`, 2026-12-09, job 683355) and the matched cell-hop comparison rerun in our pipeline (`cellhop_matched`, `kind: cellhop`, 2026-12-09, job 697917); results in README issue 6.
- [ ] Results that still use parabolic FND need a rerun with `refine: sine` or a cut: occupancy scaling, the direction sweep, smearing, the generated-event checks, the dense MTCNN benchmark, and the cell-hop off-grid check (θ_true 20.25°, 137.5°, −178.5°; a `cellhop_matched` variant, minutes on CPU).
- [x] Landscape figure at paper grade: `landscape_paper` (K = 200, job 892273) + `landscape_paper_sinkhorn` (K = 20, job 892277, 1 h 22 min on 2 A100s), done 2026-12-10; README issue 13.
  - [x] Fig. 2 with Sinkhorn overlaid: `landscape_paper/plots/landscape_all.png` (`landscape` figure, `sources:`), 2026-12-10; PDF in `IBD_PaperC/figures/zev/landscape_paper_landscape_all.pdf`.
  - [x] Fig. 4 remake: `capacity_paired/plots/capacity_pitch.png` (`methods` figure, `by_pitch: col`, `fallback:`), 2026-12-10; PDF in `IBD_PaperC/figures/zev/capacity_paired_capacity_pitch.pdf`.
- [x] Paper-grade reruns done 2026-12-10 (jobs 892281/892284/892286; README issue 13): `smearing_paper`, `capacity_paired`, `paper_angle_fnd`. FND shows no θ_true mod 1° dependence at K = 500; Max's 5 mm alternation is consistent with K = 10 noise.
  - [ ] Put the new numbers and figures into the draft via `/paper`. Done 2026-12-10: objective-shapes figure; capacity figure, exposure figure and comparison table from `capacity_paper` (FND 20N template, print size), with their Results text. Left: smearing section, direction section. Done 2026-12-11: different-cell selection renamed paper-wide; numerical CRLB described in §2.2.
  - [x] **Fig. 4 like for like (Zev, 2026-12-11; done 2026-12-11, job 1709174, README issue 14).** `fnd discrete: true` (cell-hop histogram, cloud-in-cell templates) run as `capacity_paper_fndcell` on `capacity_paper`'s draws; `centroid_disc` identical on 8000/8000 trials. Cell-hop FND / cell centroid: 1.05–1.11 at 150 mm, 1.06–1.29 at 50 mm; EMD and CNN within ~5% of the centroid. Fig. 4 (`capacity_pitch_cell`, ratio row widened to 0.90–1.60 on 2026-12-13) and the exposure figure (`exposure_pitch_cell`) redrawn. Next: swap both figures and the comparison table's FND column into the draft via `/paper`.
  - [x] Cell-hop FND bias at 150 mm, θ_true = 30°: **the full-circle |sin| fit** (diagnosed 2026-12-13, interactive 2137635). Fixed by `fnd_parab_disc_t20`, rerun 2026-12-13 (job 2141507; centroid_disc 8000/8000 and fnd_sine_disc_t20 8000/8000 reproduced): paired offset vs the centroid −0.04 to −0.26° at N ≥ 230 (was −0.74 to −0.92°); σ 1–7% wider than the |sin| fit, RMSE 1.49 vs 1.74° at N = 10⁴. Parabola / cell centroid: 1.10–1.15 at 150 mm, 1.07–1.30 at 50 mm (README issue 14). Figs. 1, 4, 5, S4 redrawn. Next: swap Figs. 4/5 and the table's FND column into the draft via `/paper`, quoting the parabola's numbers.
- [x] Panel labels (A), (B), ... on multi-panel figures: `plot.py` adds them by default (`_panel_labels`, 2026-12-09).
- [x] Sliced-W1 slice-count check, continuous readout (`emd_slices`, 2026-12-09): 32 = 180 to 0.1%, 8 within 1.6% (README EMD notes).
- [x] The same check on cell-hop readout (`emd_slices_cellhop`, 2026-12-10, job 832404): 8 and 32 projections match 180 within 0.4%, every 95% interval contains 1 (README EMD notes).
- [ ] Optional: √r-weighted centroid at K = 200 (full-pool moments put it 1.7% below the centroid, 2026-12-09).
- [ ] Paired CNN vs FND on cell-hop readout: evaluate Max's six cell-hop checkpoints on the `cellhop_matched` draws (seed 16), or ask Max to run `fnd_sine` on his.

## Decisions (user)
- **Made 2026-11-26:**
  - EMD headline = `emd_sliced` + `ref_mult: 20` (continuous and cell-hop), with split-half as the two-sample reference and `emd_exact` as a small-N check.
  - CNN: train 5 mm (`p5_cont`) and 150 mm (`p150_cont`, `p150_disc`) ResNets. The CoordConv port is not planned.
  - LDM paper samples: option A, ancestral regeneration with `--seed 1`.
- **Made 2026-11-28:**
  - `paper_main` stays at K = 200, with no K = 500 rerun. The headline η figure should use ratios or pooled θ_true to handle the ±10% per-point scatter.
  - Keep `cnn/checkpoints/p50_e20`; the checkpoints are not stripped.
  - **FND is reported as defined (bin = pitch) at every pitch**, with README issue 6's explanation. There is no 50 mm-bin variant and no cut below 25 mm.
  - Retire the K = 5–25 exploratory studies, with no reruns. `paper_angle` scope: N = 300/3000, no `emd_exact`.
- **Made 2026-11-29:**
  - LDM in the paper: closure only, with no downstream application (no closure extension, no score-CRLB).
- **Made 2026-12-09 (Zev):** FND uses the published |sin| fit (`refine: sine`) instead of the 3-point parabola everywhere in the paper.
- **Still needed:**
  - Schedule with Max (proposed Dec 4 rough / Dec 11 integrated). (The scan-window scope question is settled: it ran at full scope, K = 200.)
  - Whether to chase the Sinkhorn ~8% gap at 5–50 mm, N = 1k (a small GPU check with scaling 0.95–0.99), or just report it.
  - Which pitch view(s) the paper uses: `pitch_ratio` (recommended, paired), `pitch_eta`, and/or `pitch_exposure`.
## Verification owed (compute node)
- [x] `selftest_emd`: ALL PASS (2026-11-26, job 63819397, `354e6f9`), including check 1's cached template sort (difference exactly 0). `emd_sliced_t20` at N = 10k now takes 4.3 s per estimate.
- [x] Smoke without the geomloss methods (Sinkhorn ×3, `mmd_energy`), 1 core, job 63819397: all 12 methods run, and θ_true = 30° is recovered with the right sign. `theta0` matches `crlb.csv`.
- [x] Full smoke including the geomloss methods on a GPU node (2026-11-28, job 64375235, after the tie fix): all 16 methods run, and θ_true = 30° is recovered with the right sign. The CNN gating (`c70ea5d`) is still exercised only by the first `cnn_capacity` run.
- [x] `paper_main` K = 2 timing: 430 s on one core. The model held, and `slurm/paper_main.sh` is no longer provisional.
- [x] `paper_main` usage (job 63825859): 39:13 wall, MaxRSS 14.76 GiB, so `--mem` went from 28G to 19G (`a7fb5cc`).
- [x] `cnn_capacity.sh` resized from job 64372883 (4:19, 4.72 GiB → 6 min / 6G; `0a68fec`). `crlb_angle.sh` → 1600M.
- [x] `paper_angle.sh` confirmed by the resumed job 64537940 (28:42, 7.80 GiB; 1.6 s per trial at 15 workers; `aad7d48`). Was: sized from a measured timing (interactive 64536612: 1.8 s per trial at 16 workers, MaxRSS 7.95 GiB). Confirm it with `sacct` on the resumed job. The cost per trial depends on load, so recheck it if a shared sapphire node runs slower.
- [ ] `summary.csv` `bias` is the circular mean of the residuals, which is undefined when θ̂ is nearly uniform (FND at 5 mm, N ≤ 100: +43° at N = 30, while the wrapped linear mean is +5°). Consider a flag or NaN when the mean resultant length R is small, so such rows aren't quoted.

## Housekeeping
- [x] First `/emd-manage audit` pass (2026-11-26): dirreco, cnn, ldm and pipeline. Fixes applied in commits `be1bb4b`–`e29216e`.
- [x] `slurm/emd_crlb.sh` resized to 0:51/24G from job 63795499 (commit `3b8f966`). `reproduce_cpu.sh` and `crlb.sh` were resized too.
- [x] `run.py --resume` (2026-11-28, `ce69319`): keeps the grid points already in `trials.csv` and runs the rest, with the same seeds. Verified bit-identical on interactive job 64536612 (`paper_angle` at K = 2: half stripped plus a partial task, resumed). The first version's truncation guard re-serialised rows through pandas, which moved 2 values by 1 ulp; it now cuts the file as text.
- [ ] Perf, not done: the discrete `HopLattice` and its 32 × S² argsort are rebuilt per zoom stage. FND's dense O(G²) loss could use only occupied bins (bit-exact for integer counts). Both matter only if cell-hop EMD or FND at 1 mm turns out to be the bottleneck.
- [ ] `ldm/submit_sample.sh` duplicates `submit_eval.sh`'s generation stage without the `test_sampler.py` guard. Drop it or add the guard.
- [ ] **Before the repo goes public** (anyone besides Max sees it; Zev, 2026-12-08): remove the Claude files from GitHub: `CLAUDE.md`, `ROADMAP.md` and `.claude/` (agents, skills, settings). Use `git rm --cached` and add them to `.gitignore`; consider scrubbing history. The paper notes (`paper/`) and the `/paper` skill are already gitignored.
