#!/usr/bin/env python
"""Compare one dirreco study run on real events and on generated events (the closure test).

    python ldm/closure.py ldm_closure ldm_closure_gen          (from emd_paper/; run names or dirs)

Prints, per pitch / N / method, sigma_gen / sigma_real with its error, the real and generated biases and their difference, plus
the pool-level eff and theta0 ratios, and writes <gen run>/plots/closure.{png,pdf}. A generator that
is good enough for the paper gives sigma ratios consistent with 1 everywhere (pull |z| < 2-3) and
gen - real biases consistent with 0 (the error includes each pool's own direction offset).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from closure_compare import KEYS, ratios  # noqa: E402
from dirreco.results import load_run  # noqa: E402


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    real, gen = load_run(sys.argv[1]), load_run(sys.argv[2])
    m = ratios(real, gen).reset_index()
    if m.empty:
        sys.exit("no common (pitch, N, theta_true, method) grid points")

    print(f"real: {real.dir}\ngen:  {gen.dir}\n")
    pools = m.groupby("pitch_mm")[["eff_r", "eff_g", "theta0_r", "theta0_g"]].first()
    print("pool level (usable fraction, theta0):")
    for p, r in pools.iterrows():
        print(f"  pitch {p:5g}: eff gen/real {r.eff_g / r.eff_r:.4f}   theta0 gen/real {r.theta0_g / r.theta0_r:.4f}")
    print(f"\n{'pitch':>6s} {'N':>6s} {'method':15s} {'sig_real':>9s} {'sig_gen':>9s} {'ratio':>14s} {'pull':>5s}"
          f" {'bias_real':>9s} {'bias_gen':>9s} {'gen-real':>14s} {'pull':>5s}")
    for _, r in m.sort_values(KEYS).iterrows():
        print(f"{r.pitch_mm:6g} {r.N:6d} {r.method:15s} {r.sigma_r:9.3f} {r.sigma_g:9.3f} "
              f"{r.ratio:7.3f}+-{r.ratio_err:.3f} {r.pull:5.1f} {r.bias_r:+9.3f} {r.bias_g:+9.3f} "
              f"{r.dbias:+7.3f}+-{r.dbias_err:.3f} {r.dpull:5.1f}")
    print("\ngen-real bias error = trial terms sigma/sqrt(K), plus for reference-free methods (centroid, CNN)"
          "\nboth pools' own direction offsets Theta/sqrt(eff * n_pool), which every N of one pool shares.")
    chi2 = float((m["pull"] ** 2).sum())
    print(f"\nsum pull^2 = {chi2:.1f} for {len(m)} points "
          f"(points share trials across methods, so this is only indicative)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dirreco.plots import FAMILY_COLORS, _panel_labels, mlabel, plabel
    pitches = sorted(m["pitch_mm"].unique(), reverse=True)
    fig, axes = plt.subplots(1, len(pitches), figsize=(2.4 * len(pitches), 2.6), sharey=True, squeeze=False)
    for ax, p in zip(axes[0], pitches):
        sub = m[m["pitch_mm"] == p]
        methods = sorted(sub["method"].unique())
        for j, meth in enumerate(methods):
            s = sub[sub["method"] == meth].sort_values("N")
            x = s["N"] * (1 + 0.08 * (j - (len(methods) - 1) / 2))
            fam = "emd" if meth.startswith("emd") else meth.split("_")[0]
            c = FAMILY_COLORS.get(fam, "#7f7f7f")
            hollow = meth.endswith("_cont")   # continuous centroid: hollow, cell centroid: filled
            ax.errorbar(x, s["ratio"], s["ratio_err"], fmt="o", ms=3.5, capsize=1.5, lw=1, color=c,
                        mfc="white" if hollow else c, label=mlabel(meth))
        ax.axhline(1, color="k", lw=0.7)
        ax.set_xscale("log")
        ax.set_xlabel(r"usable events $N$", fontsize=8)
        ax.set_title(plabel(p), fontsize=9)
        ax.tick_params(labelsize=7)
    axes[0, 0].set_ylabel(r"$\sigma_\theta$ generated / simulated", fontsize=8)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig._panel_fontsize = 9
    _panel_labels(fig)
    out = gen.plot_dir / "closure.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"Wrote {out} and {out.with_suffix('.pdf').name}")


if __name__ == "__main__":
    main()
