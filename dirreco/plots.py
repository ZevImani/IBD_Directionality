"""Plotting layer: every figure is a function of a Run (summary / trials / landscape).

Register a new figure with

    @figure("my_fig")
    def my_fig(run, some_option=1):
        fig, ax = plt.subplots()
        ...
        return fig

and list it in a config's `plots:` section ({figure: my_fig, some_option: 2}).
"""
import inspect

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .data import wrap  # noqa: E402

plt.rcParams.update({"font.size": 11, "font.family": "serif", "axes.linewidth": 1.1,
                     "axes.grid": True, "grid.alpha": 0.35, "grid.linestyle": "--",
                     "legend.framealpha": 0.92, "savefig.dpi": 300})

FIGURES = {}
LEGACY_THETA0 = 129.58  # Max's single hard-coded constant (50 mm cut); used only if theta0 is missing

# Fixed colour per pitch (entity), never re-ordered by what a figure happens to contain.
PITCH_COLORS = {150: "#2a78d6", 50: "#eb6834", 5: "#1baf7a", 25: "#eda100", 10: "#e87ba4",
                1: "#008300", 100: "#6250d6", 0.5: "#e34948"}
STYLES = [("o", "-"), ("^", "--"), ("D", "-."), ("v", (0, (5, 1, 1, 1))), ("P", (0, (3, 1)))]


def figure(name):
    def deco(fn):
        FIGURES[name] = fn
        return fn
    return deco


def pcolor(p):
    return PITCH_COLORS.get(float(p) if float(p) % 1 else int(p), "#7f7f7f")


def plabel(p):
    return rf"$\Delta x = {p:g}$ mm"


# Display names for figure text; config keys stay the identifiers in every CSV. Unknown keys
# are shown as they are. "cell" = cell-hop readout, "continuous" = exact displacements.
# "EMD" = sliced W1 template matching (the paper's name, Zev 2026-12-09/13); exact W1 keeps its name.
METHOD_LABELS = {
    "centroid_cont": "centroid (continuous)", "centroid_disc": "centroid (cell)",
    "fnd_parab": "FND (parabola)", "fnd_sine": r"FND ($|\sin|$ fit)",
    "fnd_sine_t20": r"FND ($|\sin|$ fit, 20$N$ template)",
    "fnd_sine_disc_t20": r"FND ($|\sin|$ fit, cell, 20$N$ template)",
    "fnd_parab_disc_t20": r"FND (parabola, cell, 20$N$ template)",
    "fnd": "FND", "fnd_norm": "FND, normalised", "fnd_w900": "FND, 900 mm grid",
    "emd_sliced": r"EMD (continuous, split-half)",
    "emd_sliced_t20": r"EMD (continuous, 20$N$ template)",
    "emd_sliced_disc": r"EMD (cell, split-half)",
    "emd_sliced_disc_t20": r"EMD (cell, 20$N$ template)",
    "emd_exact": r"exact $W_1$ (continuous, split-half)",
    "emd_exact_disc": r"exact $W_1$ (cell, split-half)",
    "emd_exact_disc_t20": r"exact $W_1$ (cell, 20$N$ template)",
    "emd_paired": "index-paired proxy", "emd_sinkhorn": r"Sinkhorn $W_1$", "image_l2": r"image $L_2$",
    "cnn_cont": "CNN (continuous)", "cnn_disc": "CNN (cell)",
}
# scan_window estimators, keyed by the name without the _w15 / _full search suffix
SCAN_LABELS = {"emd_sliced": r"sliced $W_1$", "emd_sliced_max": r"max-sliced $W_1$",
               "mmd_energy": "MMD, energy kernel", "mmd_gaussian50": "MMD, Gaussian 50 mm",
               "mmd_laplacian50": "MMD, Laplacian 50 mm", "emd_exact": r"exact $W_1$",
               "emd_sinkhorn": r"Sinkhorn $W_1$"}


def mlabel(m, short=False):
    """Display name of method key m; short=True drops the parenthesised qualifiers."""
    if m in METHOD_LABELS:
        lab = METHOD_LABELS[m]
    else:
        base = m[:-5] if m.endswith("_full") else m[:-4] if m.endswith("_w15") else None
        lab = SCAN_LABELS.get(base, m) + (r" ($\pm15^\circ$ window)" if m.endswith("_w15") else "") \
            if base else m
    return lab.split(" (")[0] if short else lab


def _summary_with(run, s, sources):
    """run.summary s with method m's rows taken from study sources[m] (e.g. fnd_parab from
    paper_main_fnd, rerun after the tie fix)."""
    import pandas as pd
    from . import results
    for m, study in (sources or {}).items():
        o = results.load_run(study).summary
        s = pd.concat([s[s.method != m], o[o.method == m]], ignore_index=True)
    return s


def _with_sources(run, sources):
    """A copy of run whose method m comes from study sources[m]: its trials, summary rows and
    config entry (so style and readout follow it). For methods rerun on the same draws (same seed
    and sweep), so paired ratios stay paired: trial k is the same events in both studies."""
    if not sources:
        return run
    import copy
    import pandas as pd
    from . import results
    out = copy.copy(run)
    cfg, meths = dict(run.config or {}), dict((run.config or {}).get("methods", {}))
    tr, su = run.trials, run.summary
    for m, study in sources.items():
        o = results.load_run(study)
        meths[m] = o.config["methods"][m]
        if tr is not None and o.trials is not None:
            tr = pd.concat([tr[tr.method != m], o.trials[o.trials.method == m]], ignore_index=True)
        su = pd.concat([su[su.method != m], o.summary[o.summary.method == m]], ignore_index=True)
    cfg["methods"] = meths
    out.config, out.trials, out.summary = cfg, tr, su
    return out


def _methods(s, methods, exclude=()):
    if methods:
        return [m for m in methods if m in set(s["method"])]
    return [m for m in dict.fromkeys(s["method"]) if m not in exclude]


def _pitches(s):
    return sorted(s["pitch_mm"].unique(), reverse=True)


def _has(s, col):
    return col in s and s[col].notna().any()


_CRLB = None


def _crlb_bound(p, readout):
    """(Theta bound, label) for pitch p and a method's readout, from results/crlb/crlb.csv
    (python -m dirreco.fisher): the cell-hop CRLB for the discrete readout where the pool resolves
    it (>= 50 mm), else the continuous CRLB, which also bounds cell readout (binning only loses
    information), just more loosely. (nan, None) if the pitch is not tabulated."""
    global _CRLB
    if _CRLB is None:
        import pandas as pd
        from .data import REPO
        path = REPO / "results" / "crlb" / "crlb.csv"
        _CRLB = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["pitch_mm"])
    r = _CRLB[np.isclose(_CRLB["pitch_mm"].astype(float), float(p))]
    if r.empty:
        return np.nan, None
    if readout == "discrete" and np.isfinite(r["crlb_disc"].iloc[0]):
        return float(r["crlb_disc"].iloc[0]), "cell-hop CRLB"
    return float(r["crlb_cont"].iloc[0]), "continuous CRLB"


def _pitch_legend(ax, pitches, extra=(), **kw):
    h = [Line2D([], [], color=pcolor(p), lw=2, label=plabel(p)) for p in pitches] + list(extra)
    ax.legend(handles=h, fontsize=8.5, **kw)


# ----------------------------------------------------------------------------- figures
@figure("capacity")
def capacity(run, methods=None, ref="centroid_disc", x="N", sources=None):
    """sigma_theta vs N_usable (x='N') or vs total exposure (x='n_total'); one panel per
    method, reference method dotted, dashed: the per-pitch CRLB of the method's readout
    (_crlb_bound; theta0 where the pitch has no CRLB, the legacy constant for legacy tables).
    Only the first theta_true is shown. sources: {method: study} takes that method's rows from
    another run (_summary_with)."""
    s = _summary_with(run, run.summary, sources)
    if (s["sweep_var"] == x).any():
        s = s[s["sweep_var"] == x]
    s = s[s["theta_true"] == s["theta_true"].iloc[0]]
    ms = _methods(s, methods, exclude=(ref,))
    engine_run = _has(s, "theta0")
    readout = {m: _method_style(run, m)[1] for m in ms} if engine_run else {}
    bound_labels = set()
    ncol = min(4, len(ms))
    nrow = int(np.ceil(len(ms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.6 * ncol, 4.8 * nrow), sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat[len(ms):]:
        ax.set_visible(False)
    for ax, m in zip(axes.flat, ms):
        for p in _pitches(s):
            c = pcolor(p)
            sub = s[(s.pitch_mm == p) & (s.method == m)].sort_values(x)
            if sub.empty:
                continue
            ax.errorbar(sub[x], sub["sigma"], yerr=sub["sigma_err"], fmt="o-", color=c, ms=5, lw=1.8, capsize=2)
            r = s[(s.pitch_mm == p) & (s.method == ref)].sort_values(x)
            if ref and not r.empty:
                ax.plot(r[x], r["sigma"], "s:", color=c, ms=3.5, lw=1.2, alpha=0.8)
            if engine_run:
                cb, lab = _crlb_bound(p, readout[m])
                if not np.isfinite(cb):
                    cb, lab = sub["theta0"], r"$\Theta_{0,\rm cut}$"
                bound_labels.add(lab)
                ax.plot(sub[x], cb / np.sqrt(sub["N"]), "--", color=c, lw=1, alpha=0.7)
        if not _has(s, "theta0") and x == "N":
            xs = np.logspace(np.log10(s[x].min()), np.log10(s[x].max()), 50)
            ax.plot(xs, LEGACY_THETA0 / np.sqrt(xs), "k--", lw=1.2)
        ax.axhline(1.0, color="gray", ls=":", lw=1.2)
        ax.set(xscale="log", yscale="log", title=mlabel(m),
               xlabel=r"usable events $N$" if x == "N" else r"total events $n_{\rm total} = N/\epsilon$")
    for row in axes:
        row[0].set_ylabel(r"$\sigma_\theta$ [deg]")
    bound = (" / ".join(sorted(bound_labels)) + r" $/\sqrt{N}$ (per pitch, method's readout)" if engine_run
             else rf"$\Theta_0 = {LEGACY_THETA0}$ (legacy constant)")
    extra = [Line2D([], [], color="k", marker="o", lw=1.8, label="method"),
             Line2D([], [], color="k", marker="s", ls=":", ms=3.5, lw=1.2, label=f"{mlabel(ref)} (ref)"),
             Line2D([], [], color="k", ls="--", lw=1, label=bound)]
    _pitch_legend(axes.flat[len(ms) - 1], _pitches(s), extra, loc="upper right")
    fig.tight_layout()
    return fig


@figure("exposure")
def exposure(run, methods=None, ref="centroid_disc", sources=None):
    return capacity(run, methods=methods, ref=ref, x="n_total", sources=sources)


# ----------------------------------------------------------------------------- method comparison
# Colour = method family (entity, fixed), line style = readout. Slots 1-3 of the reference
# palette validate for all pairs; later families only matter when several are plotted at once.
FAMILY_COLORS = {"centroid": "#2a78d6", "cnn": "#eb6834", "fnd": "#1baf7a", "emd": "#eda100",
                 "image_l2": "#e87ba4"}
READOUT_STYLE = {"discrete": dict(ls="-", mfc=None), "continuous": dict(ls="--", mfc="white")}
FAMILY_MARKERS = {"centroid": "s", "cnn": "o", "fnd": "^", "emd": "D", "image_l2": "v"}


def _method_style(run, label):
    """(family, readout) of a method from its config entry; a CNN's readout is read from the
    args.json saved next to its checkpoint (cnn/train.py)."""
    import json
    from .data import REPO
    spec = dict(run.config.get("methods", {}).get(label) or {})
    typ = spec.get("type", label)
    family = "emd" if typ.startswith("emd") else typ if typ in FAMILY_COLORS else "other"
    readout = "discrete" if spec.get("discrete") else "continuous"
    if typ == "cnn":
        ck = spec.get("checkpoint")
        ck = ck if isinstance(ck, str) else (ck or [None])[0]
        try:
            args = json.load(open((REPO / ck).parent / "args.json"))
            readout = args.get("representation", "continuous")
        except (OSError, TypeError, ValueError):
            readout = "discrete" if "disc" in label else "continuous"
    return family, readout


def _paired_sigmas(t, methods, ref, n_boot, rng):
    """t: trials at one (pitch, N), all theta_true. Residuals are centred per (theta_true, method)
    so angles pool, then sigma (ddof=1) per method and sigma/sigma_ref, each with a 95% interval
    from a paired bootstrap that resamples trial indices, keeping each trial's rows at every angle
    together. With sweep.same_samples the angles reuse the same events (continuous-readout
    residuals are then identical across angles), so resampling (angle, trial) rows independently
    would make the intervals too narrow by up to sqrt(n_angles). K counts the finite residuals."""
    import pandas as pd
    t = t.copy()
    t["res"] = wrap(t["theta_hat"] - t["theta_true"])
    t["res"] -= t.groupby(["theta_true", "method"])["res"].transform("mean")
    w = t.pivot_table(index=["theta_true", "trial"], columns="method", values="res")
    ths, trs = np.unique(t["theta_true"]), np.unique(t["trial"])
    w = w.reindex(pd.MultiIndex.from_product([ths, trs], names=["theta_true", "trial"]))
    idx = rng.integers(0, len(trs), (n_boot, len(trs)))

    def cube(m):  # (n_angles, n_trials)
        return w[m].to_numpy().reshape(len(ths), len(trs))

    def sig(x):  # x: (n_angles, n_trials) or (n_angles, n_boot, n_trials), NaN = missing
        x = np.moveaxis(x, 0, -2)
        x = x.reshape(*x.shape[:-2], -1)
        n = np.sum(np.isfinite(x), axis=-1)
        return np.sqrt(np.nansum(x ** 2, axis=-1) / np.maximum(n - 1, 1))
    out = {}
    r = cube(ref) if ref in w else None
    for m in methods:
        if m not in w:
            continue
        x = cube(m)
        sb = sig(x[:, idx])
        row = dict(sigma=sig(x), sigma_lo=np.percentile(sb, 2.5), sigma_hi=np.percentile(sb, 97.5),
                   K=int(np.isfinite(x).sum()))
        if r is not None:
            ok = np.isfinite(x) & np.isfinite(r)
            xo, ro = np.where(ok, x, np.nan), np.where(ok, r, np.nan)
            rb = sig(xo[:, idx]) / sig(ro[:, idx])
            row.update(ratio=sig(xo) / sig(ro), ratio_lo=np.percentile(rb, 2.5), ratio_hi=np.percentile(rb, 97.5))
        out[m] = row
    return out


@figure("methods")
def methods_compare(run, methods=None, ref="centroid_disc", ratio_range=(0.85, 1.15), n_boot=1000,
                    fallback=None, panels=("sigma", "theta", "ratio"), by_pitch="row", size=None,
                    legend="panel", sources=None):
    """All methods on one set of axes, one row per pitch: sigma_theta vs N (log-log), Theta =
    sigma*sqrt(N) vs N (flat = ideal 1/sqrt(N) scaling, lower = fewer events needed), and
    sigma / sigma_ref with paired-bootstrap 95% intervals. Trials are pooled over theta_true.
    Grey lines: the CRLB of each readout shown (solid cell-hop, dotted continuous; _crlb_bound).
    Colour = method family, solid = detector-cell readout, dashed = exact displacements.
    Methods whose ratio falls outside ratio_range are named in the ratio panel instead of plotted.
    fallback: {method: substitute} drawn at pitches where the method has no trials (e.g. the cell-hop
    EMD and CNN have none at 5 mm, so their continuous versions stand in). panels: which of "sigma",
    "theta", "ratio" to draw. by_pitch: "row" (one row per pitch) or "col" (one column per pitch,
    one row per panel: the compact paper layout). size: [width, height] in inches, drawn at print
    size with 8 pt text (the Frontiers text width is 7.0 in); legend: "panel" (one per pitch) or
    "top" (one shared legend above the panels). sources: {method: study} takes that method from a
    rerun on the same draws (_with_sources)."""
    run = _with_sources(run, sources)
    with plt.rc_context(_PRINT_RC if size else {}):
        return _methods_compare(run, methods, ref, ratio_range, n_boot, fallback, panels, by_pitch,
                                size, legend)


# Text sizes for figures drawn at their printed size (size=[w, h] in inches).
_PRINT_RC = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
             "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.8,
             "grid.linewidth": 0.5}


def _methods_compare(run, methods, ref, ratio_range, n_boot, fallback, panels, by_pitch, size, legend):
    import pandas as pd
    t = run.trials
    if t is None:
        raise ValueError("needs trials (per-trial estimates); legacy tables have none")
    if "sweep_var" in t and (t["sweep_var"] == "N").any():
        t = t[t["sweep_var"] == "N"]
    fallback = fallback or {}
    ms_all = _methods(run.summary, methods)
    pitches = sorted(t["pitch_mm"].unique(), reverse=True)
    rng = np.random.default_rng(0)
    styles = {m: _method_style(run, m) for m in ms_all + [v for v in fallback.values() if v]}
    npan = len(panels)
    sc = 0.6 if size else 1.0                    # marker / line scale at print size
    if by_pitch == "col":
        fig, axs = plt.subplots(npan, len(pitches), figsize=size or (5.4 * len(pitches), 4.4 * npan),
                                squeeze=False)
        grid = [axs[:, i] for i in range(len(pitches))]
    else:
        fig, axs = plt.subplots(len(pitches), npan, figsize=(16 * npan / 3, 4.6 * len(pitches)), squeeze=False)
        grid = list(axs)
    for axrow, p in zip(grid, pitches):
        tp = t[t.pitch_mm == p]
        have = set(tp["method"])
        ms = [m if m in have else fallback.get(m) for m in ms_all]
        ms = [m for m in dict.fromkeys(ms) if m in have]
        P = dict(zip(panels, axrow))

        class _Off:  # absent panel: swallow the drawing calls
            def __getattr__(self, _):
                return lambda *a, **k: None
        row = [P.get("sigma", _Off()), P.get("theta", _Off()), P.get("ratio", _Off())]
        stats = pd.DataFrame([dict(N=N, method=m, **v) for N, g in tp.groupby("N")
                              for m, v in _paired_sigmas(g, ms, ref, n_boot, rng).items()])
        theta0 = run.summary.loc[run.summary.pitch_mm == p, "theta0"].median() \
            if _has(run.summary, "theta0") else None
        bounds = {}                                   # label -> Theta bound, one per readout shown
        for ro in dict.fromkeys(styles[m][1] for m in ms):
            cb, lab = _crlb_bound(p, ro)
            if np.isfinite(cb):
                bounds[lab] = cb
        if not bounds and theta0 is not None and np.isfinite(theta0):
            bounds[r"$\Theta_{0,\rm cut}$"] = theta0
        off_scale, theta_span = [], []
        twin = {}   # methods sharing family and readout (e.g. FND parabola vs |sin| fit) get ":" and "v"
        for m in ms:
            d = stats[stats.method == m].sort_values("N")
            if d.empty:
                continue
            fam, readout = styles[m]
            c = FAMILY_COLORS.get(fam, "#52514e")
            st = READOUT_STYLE[readout]
            dup = twin.setdefault((fam, readout), m) != m
            kw = dict(color=c, ls=":" if dup else st["ls"], marker="v" if dup else FAMILY_MARKERS.get(fam, "o"),
                      ms=6 * sc, lw=2 * sc,
                      mfc=st["mfc"] or c, mew=1.6 * sc, label=mlabel(m))
            sq = np.sqrt(d["N"])
            row[0].plot(d["N"], d["sigma"], **kw)
            lo, hi = ratio_range
            in_range = m == ref or "ratio" not in d or d["ratio"].between(lo, hi).any()
            if in_range:  # Theta and ratio panels zoom on the competitive methods
                row[1].errorbar(d["N"], d["sigma"] * sq, yerr=[(d["sigma"] - d["sigma_lo"]) * sq,
                                (d["sigma_hi"] - d["sigma"]) * sq], capsize=3 * sc, **kw)
                theta_span += [(d["sigma_lo"] * sq).min(), (d["sigma_hi"] * sq).max()]
                if m != ref and "ratio" in d:
                    row[2].errorbar(d["N"], d["ratio"], yerr=[d["ratio"] - d["ratio_lo"], d["ratio_hi"] - d["ratio"]],
                                    capsize=3 * sc, **kw)
                    for N, r in zip(d["N"], d["ratio"]):  # single points past the range: arrow + value at the edge
                        if not lo <= r <= hi:
                            up = r > hi
                            row[2].annotate(f"{r:.2f}", xy=(N, hi if up else lo), xycoords="data",
                                            xytext=(0, -9 if up else 9), textcoords="offset points",
                                            ha="center", va="top" if up else "bottom", color=c,
                                            fontsize=6.5 if size else 8,
                                            arrowprops=dict(arrowstyle="->", color=c, lw=0.8 * sc))
            else:
                off_scale.append((m, (d["sigma"] * sq).min(), (d["sigma"] * sq).max(),
                                  d["ratio"].min(), d["ratio"].max()))
        Ns = np.array(sorted(tp["N"].unique()), float)
        for lab, cb in bounds.items():
            ls = "-" if lab.startswith("cell") else ":"
            row[0].plot(Ns, cb / np.sqrt(Ns), color="#52514e", ls=ls, lw=1.2 * sc, label=lab + r" $/\sqrt{N}$")
            row[1].axhline(cb, color="#52514e", ls=ls, lw=1.2 * sc, label=lab)
        row[2].axhline(1.0, color="#52514e", lw=1.2 * sc)
        row[2].set_ylim(*ratio_range)
        if theta_span:
            a, b = min(theta_span + list(bounds.values())), max(theta_span + list(bounds.values()))
            row[1].set_ylim(a - 0.08 * (b - a), b + 0.08 * (b - a))
        for m, t_lo, t_hi, r_lo, r_hi in off_scale:
            for ax, txt in ((row[1], f"{t_lo:.0f}-{t_hi:.0f}"), (row[2], f"{r_lo:.2f}-{r_hi:.2f}")):
                ax.text(0.02, 0.03, f"off scale: {mlabel(m)} {txt}", transform=ax.transAxes,
                        fontsize=7 if size else 8.5, color="#52514e")
        K = int(stats["K"].min()) if not stats.empty else 0
        title = (plabel(p) if size else f"{plabel(p)}, K = {tp['trial'].nunique()} per N" if by_pitch == "col"
                 else f"angular error ($\\Delta x = {p:g}$ mm, K = {K} per N)")
        row[0].set(xscale="log", yscale="log", ylabel=r"$\sigma_\theta$ [deg]", title=title)
        row[1].set(xscale="log", ylabel=r"$\Theta = \sigma_\theta\sqrt{N}$ [deg]",
                   title=r"$\Theta$: lower = fewer events needed")
        row[2].set(xscale="log", ylabel=r"$\sigma_\theta$ / $\sigma_\theta$ of " + mlabel(ref),
                   title=f"ratio to {mlabel(ref)} (95% CI)" if by_pitch == "row" else "")
        for ax in P.values():
            ax.set_xlabel(r"usable events $N$")
        if legend == "panel":
            row[0].legend(fontsize=8.5, loc="upper right")
    if size and by_pitch == "col":                # print layout: y labels on the left column only
        for ax in axs[:, 1:].flat:
            ax.set_ylabel("")
        if "ratio" in panels:
            axs[list(panels).index("ratio"), 0].set_ylabel(r"$\sigma_\theta$ / " + mlabel(ref))
    if legend == "top":                           # one legend for all pitches, above the panels
        seen = {}
        for ax in fig.axes:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(lab, h)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.legend(seen.values(), seen.keys(), loc="lower center", bbox_to_anchor=(0.5, 0.97),
                   ncol=4, frameon=False, handlelength=2.6, columnspacing=1.2)
    else:
        fig.tight_layout()
    if size:
        fig._panel_fontsize = 9
    return fig


@figure("exposure_pitch")
def exposure_pitch(run, methods=None, fallback=None, x="n_total", n_boot=1000, size=(7.0, 5.0), ncol=2,
                   sources=None):
    """sigma_theta vs incident events n_inc = N/eps (x='n_total'; x='N' gives usable events), one
    panel per method, pitches overlaid in their colours. Each pitch also gets its Cramer-Rao bound
    Theta_CRLB / sqrt(eps n_inc) for the readout that method uses there (_crlb_bound: cell-hop
    where resolved, else continuous), thin and dotted, so a panel shows how close each pitch comes
    to its own limit. sigma is pooled over theta_true (residuals centred per angle) with a 95%
    bootstrap over trials (_paired_sigmas). fallback: {method: substitute} where a method has no
    trials at a pitch (e.g. cell-hop EMD/CNN at 5 mm -> their continuous versions, drawn dashed).
    Drawn at print size (size in inches, 8 pt text). sources: as in `methods`."""
    run = _with_sources(run, sources)
    with plt.rc_context(_PRINT_RC):
        t = run.trials
        if t is None:
            raise ValueError("needs trials (per-trial estimates)")
        if "sweep_var" in t:
            t = t[t["sweep_var"] == x]
        if t.empty:
            raise ValueError(f"no trials with sweep_var == {x!r} (sweep the config over n_total)")
        fallback = fallback or {}
        ms = _methods(t, methods)
        pitches = sorted(t["pitch_mm"].unique(), reverse=True)
        rng = np.random.default_rng(0)
        nrow = int(np.ceil(len(ms) / ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize=size, sharex=True, sharey=True, squeeze=False)
        for ax in axs.flat[len(ms):]:
            ax.set_visible(False)
        xs_all = []
        for ax, m in zip(axs.flat, ms):
            for p in pitches:
                tp = t[t.pitch_mm == p]
                mm = m if m in set(tp["method"]) else fallback.get(m)
                if mm not in set(tp["method"]):
                    continue
                fam, ro = _method_style(run, mm)
                st = READOUT_STYLE[ro]
                rows = []
                for xv, g in tp.groupby(x):
                    v = _paired_sigmas(g, [mm], None, n_boot, rng).get(mm)
                    if v and np.isfinite(v["sigma"]):
                        rows.append(dict(x=xv, N=g["N"].iloc[0], **v))
                if not rows:
                    continue
                d = sorted(rows, key=lambda r: r["x"])
                X = np.array([r["x"] for r in d], float)
                S = np.array([r["sigma"] for r in d])
                lo = S - np.array([r["sigma_lo"] for r in d])
                hi = np.array([r["sigma_hi"] for r in d]) - S
                c = pcolor(p)
                ax.errorbar(X, S, yerr=[lo, hi], color=c, ls=st["ls"], marker=FAMILY_MARKERS.get(fam, "o"),
                            ms=3.6, lw=1.2, mfc=st["mfc"] or c, mew=1.0, capsize=1.8)
                cb, _ = _crlb_bound(p, ro)
                if np.isfinite(cb):
                    Nn = np.array([r["N"] for r in d], float)
                    ax.plot(X, cb / np.sqrt(Nn), color=c, ls=":", lw=1.0)
                xs_all += list(X)
            ax.set(xscale="log", yscale="log", title=mlabel(m, short=True))
        for ax in axs[-1]:
            ax.set_xlabel(r"incident events $n_{\rm inc} = N/\epsilon$" if x == "n_total" else r"usable events $N$")
        for ax in axs[:, 0]:
            ax.set_ylabel(r"$\sigma_\theta$ [deg]")
        h = [Line2D([], [], color=pcolor(p), lw=1.6, label=plabel(p)) for p in pitches]
        h += [Line2D([], [], color="#52514e", lw=1.2, label="cell readout"),
              Line2D([], [], color="#52514e", lw=1.2, ls="--", mfc="white", label="continuous readout"),
              Line2D([], [], color="#52514e", lw=1.0, ls=":", label=r"CRLB$/\sqrt{\epsilon\, n_{\rm inc}}$")]
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=6, frameon=False,
                   handlelength=2.4, columnspacing=1.0)
        fig._panel_fontsize = 9
        return fig


def _err_or_band(ax, x, y, lo, hi, band, dup, kw):
    """Error bars, or (band) a line with a shaded lo..hi band. A second method of the same family
    and readout (dup) gets a lighter fill with an outlined edge, so overlapping bands stay apart."""
    if not band:
        ax.errorbar(x, y, yerr=[y - lo, hi - y], **kw)
        return
    c = kw["color"]
    ax.plot(x, y, color=c, ls=kw["ls"], lw=kw["lw"], label=kw["label"])
    ax.fill_between(x, lo, hi, color=c, alpha=0.10 if dup else 0.25, lw=0)
    if dup:
        for e in (lo, hi):
            ax.plot(x, e, color=c, ls=":", lw=0.8)


@figure("angle")
def angle(run, methods=None, n_boot=1000, band=None, N=None, panels=("theta", "ratio", "bias"), size=None,
          legend="panel"):
    """Orientation dependence: everything vs theta_true, one row per (pitch, N).
    Theta (95% CI); sigma / sigma of the centroid with the same readout (paired 95% CI); and the
    mean residual minus that centroid's, per trial (paired). Since the cell lattice repeats every
    90 deg and is mirror-symmetric, 0-45 deg covers every orientation. If results/crlb/crlb_angle.csv
    exists (python -m dirreco.fisher --theta ...), the cell-hop and continuous CRLB are drawn too.
    band: shaded 95% bands instead of error bars; default (None) when there are more than 20 angles.
    N: only these event counts (list); panels: which of "theta", "ratio", "bias" to draw, as columns.
    size: [width, height] in inches, drawn at print size with 8 pt text; legend: "panel" or "top"
    (one shared legend above the panels). A full-circle sweep gets x ticks at the lattice axes."""
    with plt.rc_context(_PRINT_RC if size else {}):
        return _angle(run, methods, n_boot, band, N, panels, size, legend)


def _angle(run, methods, n_boot, band, N_keep, panels, size, legend):
    import pandas as pd
    from .data import REPO
    t = run.trials
    if t is None:
        raise ValueError("needs trials (per-trial estimates); legacy tables have none")
    ms = _methods(run.summary, methods)
    styles = {m: _method_style(run, m) for m in ms}
    refs = {ro: m for m, (fam, ro) in styles.items() if fam == "centroid"}
    crlb_path = REPO / "results" / "crlb" / "crlb_angle.csv"
    crlb = pd.read_csv(crlb_path) if crlb_path.exists() else None
    rng = np.random.default_rng(0)
    keys = sorted({(p, N) for p, N in zip(t["pitch_mm"], t["N"])}, key=lambda k: (-k[0], k[1]))
    if N_keep is not None:
        keys = [k for k in keys if k[1] in set(N_keep)]
    if band is None:
        band = t["theta_true"].nunique() > 20
    panels = list(panels)
    sc = 0.6 if size else 1.0                    # line scale at print size
    fig, axes = plt.subplots(len(keys), len(panels), figsize=size or (16 * len(panels) / 3, 4.4 * len(keys)),
                             squeeze=False, sharex=bool(size))
    full = t["theta_true"].max() - t["theta_true"].min() > 90
    for axrow, (p, N) in zip(axes, keys):
        row = {k: axrow[panels.index(k)] if k in panels else None for k in ("theta", "ratio", "bias")}
        tp = t[(t.pitch_mm == p) & (t.N == N)].copy()
        tp["res"] = wrap(tp["theta_hat"] - tp["theta_true"])
        res = tp.pivot_table(index=["theta_true", "trial"], columns="method", values="res")
        rows = []
        for th, g in tp.groupby("theta_true"):
            for ro, ref in refs.items():
                group = [m for m in ms if styles[m][1] == ro]
                for m, v in _paired_sigmas(g, group, ref, n_boot, rng).items():
                    d = (res.loc[th, m] - res.loc[th, ref]).dropna()
                    rows.append(dict(theta=th, method=m, ref=ref, bias=d.mean(),
                                     bias_se=d.std(ddof=1) / np.sqrt(max(len(d), 1)), **v))
        st = pd.DataFrame(rows)
        sq = np.sqrt(N)
        seen = {}   # methods sharing family and readout (e.g. FND parabola vs |sin| fit) get ":" and "v"
        for m in ms:
            d = st[st.method == m].sort_values("theta")
            if d.empty:
                continue
            fam, ro = styles[m]
            c = FAMILY_COLORS.get(fam, "#52514e")
            sty = READOUT_STYLE[ro]
            dup = seen.setdefault((fam, ro), m) != m
            kw = dict(color=c, ls=":" if dup else sty["ls"], marker="v" if dup else FAMILY_MARKERS.get(fam, "o"),
                      ms=6 * sc, lw=2 * sc, mfc=sty["mfc"] or c, mew=1.6 * sc, capsize=3 * sc, label=mlabel(m))
            x = d["theta"].values
            if row["theta"] is not None:
                _err_or_band(row["theta"], x, d["sigma"].values * sq, d["sigma_lo"].values * sq,
                             d["sigma_hi"].values * sq, band, dup, kw)
            if fam != "centroid":
                if row["ratio"] is not None:
                    _err_or_band(row["ratio"], x, d["ratio"].values, d["ratio_lo"].values, d["ratio_hi"].values,
                                 band, dup, kw)
                if row["bias"] is not None:
                    b, e = d["bias"].values, 1.96 * d["bias_se"].values
                    _err_or_band(row["bias"], x, b, b - e, b + e, band, dup, kw)
        if crlb is not None and row["theta"] is not None:
            cb = crlb[crlb.pitch_mm == p].sort_values("theta")
            if not cb.empty:   # only over the sampled theta range, so a sub-degree sweep keeps its x axis
                x = np.linspace(st["theta"].min(), st["theta"].max(), 400)
                xo = np.mod(x, 90.0)
                xo = np.minimum(xo, 90.0 - xo)   # crlb_angle.csv spans the octant 0-45; fold by lattice symmetry
                row["theta"].plot(x, np.interp(xo, cb["theta"], cb["crlb_disc"]), color="#52514e", ls="-",
                                  lw=1.2 * sc, label="CRLB cell-hop")
                row["theta"].plot(x, np.interp(xo, cb["theta"], cb["crlb_cont"]), color="#52514e", ls=":",
                                  lw=1.2 * sc, label="CRLB continuous")
        K = int(st["K"].min()) if not st.empty else 0
        head = f"$\\Delta x = {p:g}$ mm, $N = {N:g}$" + ("" if size else f", K = {K}")
        if row["theta"] is not None:
            row["theta"].set(ylabel=r"$\Theta = \sigma_\theta\sqrt{N}$ [deg]", title=head)
        if row["ratio"] is not None:
            row["ratio"].axhline(1.0, color="#52514e", lw=1.2 * sc)
            row["ratio"].set(ylabel=r"$\sigma_\theta$ / $\sigma_\theta$ of same-readout centroid",
                             title=head if size else "ratio to centroid (paired 95% CI)")
        if row["bias"] is not None:
            row["bias"].axhline(0.0, color="#52514e", lw=1.2 * sc)
            row["bias"].set(ylabel=r"mean $\hat\theta$ − centroid's [deg]" if size else "mean residual − centroid's [deg]",
                            title=head if size else "relative bias (paired 95% CI)")
        for ax in axrow:
            if full:                              # ticks at the lattice axes, minor at the diagonals
                ax.set_xticks(np.arange(0, 361, 90))
                ax.set_xticks(np.arange(45, 361, 90), minor=True)
                ax.grid(True, which="minor", axis="x", ls=":", lw=0.5, alpha=0.6)
            if legend == "panel":
                ax.legend(fontsize=8, loc="best")
    xlab = (r"$\theta_{\rm true}$ [deg]" if size else
            r"$\theta_{\rm true}$ [deg] (0 = cloud along a lattice axis)")
    for ax in (axes[-1] if size else axes.ravel()):
        ax.set_xlabel(xlab)
    if size and "bias" in panels:                 # print: one bias scale, so the pitches compare at a glance
        col = axes[:, panels.index("bias")]
        lo, hi = min(a.get_ylim()[0] for a in col), max(a.get_ylim()[1] for a in col)
        for a in col:
            a.set_ylim(lo, hi)
    if legend == "top":                           # one legend for all panels, above them
        seen = {}
        for ax in axes.ravel():
            for h, lab in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(lab, h)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.legend(seen.values(), seen.keys(), loc="lower center", bbox_to_anchor=(0.5, 0.92),
                   ncol=3, frameon=False, handlelength=2.6, columnspacing=1.2)
    else:
        fig.tight_layout()
    if size:
        fig._panel_fontsize = 9
    return fig


@figure("scaling")
def scaling(run, methods=None, ref="centroid_disc"):
    """(a) sigma_theta vs occupancy rho = N/G^2; (b) Theta = sigma sqrt(N) vs rho, with the
    per-pitch CRLB of ref's readout (_crlb_bound; theta0 where none). First theta_true only."""
    s = run.summary
    s = s[s["theta_true"] == s["theta_true"].iloc[0]]
    ms = _methods(s, methods)
    if ref and ref not in ms and ref in set(s.method):
        ms = [ref] + ms
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(ms)}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4))
    for p in _pitches(s):
        for m in ms:
            sub = s[(s.pitch_mm == p) & (s.method == m)].sort_values("rho")
            if sub.empty:
                continue
            mk, ls = style[m]
            ls = ":" if m == ref else ls
            a1.plot(sub["rho"], sub["sigma"], marker=mk, ls=ls, color=pcolor(p), ms=4.5, lw=1.5)
            a2.plot(sub["rho"], sub["Theta"], marker=mk, ls=ls, color=pcolor(p), ms=4.5, lw=1.2, alpha=0.9)
        if _has(s[s.pitch_mm == p], "theta0"):
            cb, _ = _crlb_bound(p, _method_style(run, ref)[1] if ref else "continuous")
            cb = cb if np.isfinite(cb) else s[s.pitch_mm == p]["theta0"].iloc[0]
            a2.axhline(cb, color=pcolor(p), lw=1, alpha=0.6)
    if not _has(s, "theta0"):
        a2.axhline(LEGACY_THETA0, color="k", lw=1.2)
    for ax in (a1, a2):
        ax.axvline(1.0, color="k", ls="--", lw=1)
        ax.set(xscale="log", yscale="log", xlabel=r"occupancy $\rho = N/G^2$")
    a1.axhline(1.0, color="gray", ls=":", lw=1.2)
    a1.set(ylabel=r"$\sigma_\theta$ [deg]", title=r"resolution vs occupancy")
    a2.set(ylabel=r"$\Theta = \sigma_\theta\sqrt{N}$ [deg$\sqrt{\rm events}$]",
           title=r"normalized resolution (lines: CRLB)" if _has(s, "theta0")
           else r"normalized resolution (line: $\Theta_0$)")
    extra = [Line2D([], [], color="k", marker=style[m][0], ls=(":" if m == ref else style[m][1]), label=mlabel(m))
             for m in ms]
    h = [Line2D([], [], color=pcolor(p), lw=2, label=plabel(p)) for p in _pitches(s)] + extra
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles=h, loc="lower center", ncol=min(len(h), 6), fontsize=9)
    return fig


CRLB_KIND_COLORS = {"centroid": "#2a78d6", "emd_sliced": "#eb6834", "emd_exact": "#1baf7a",
                    "emd_sinkhorn": "#6250d6"}
CRLB_KIND_MARKERS = {"centroid": "s", "emd_sliced": "o", "emd_exact": "D", "emd_sinkhorn": "^"}


@figure("crlb")
def crlb(run, methods=None, theta=None, sources=None):
    """Theta = sigma*sqrt(N) vs N against the Cramer-Rao bound, like for like. One row per pitch;
    left: continuous readout (true r_xy), right: discrete (cell hops). Horizontal line: the CRLB
    of that readout (results/crlb/crlb.csv, python -m dirreco.fisher); right axis: efficiency
    eta = (CRLB/Theta)^2. Colour = estimator, solid/filled = split-half template, dashed/hollow =
    large template (ref_mult > 1). Values below the bound at small N point to bias, not skill.
    sources: {method: study} takes that method's rows from another run (_summary_with)."""
    import pandas as pd
    from .data import REPO
    s = _summary_with(run, run.summary, sources)
    th = s["theta_true"].iloc[0] if theta is None else float(theta)
    s = s[np.isclose(s["theta_true"], th)]
    ms = _methods(s, methods)
    path = REPO / "results" / "crlb" / "crlb.csv"
    bound = pd.read_csv(path) if path.exists() else None
    specs = run.config.get("methods", {})

    def kind(m):
        typ = dict(specs.get(m) or {}).get("type", m)
        return typ if typ in CRLB_KIND_COLORS else "other"

    def mult(m):
        return int(dict(specs.get(m) or {}).get("ref_mult", 1))

    readout = {m: _method_style(run, m)[1] for m in ms}
    pitches = _pitches(s)
    fig, axes = plt.subplots(len(pitches), 2, figsize=(12.5, 3.9 * len(pitches)), squeeze=False, sharex=True)
    for row, p in zip(axes, pitches):
        for ax, ro, col in ((row[0], "continuous", "crlb_cont"), (row[1], "discrete", "crlb_disc")):
            for m in [m for m in ms if readout[m] == ro]:
                sub = s[(s.pitch_mm == p) & (s.method == m)].sort_values("N")
                if sub.empty:
                    continue
                k, big = kind(m), mult(m) > 1
                c = CRLB_KIND_COLORS.get(k, "#7f7f7f")
                ax.errorbar(sub["N"], sub["Theta"], yerr=sub["Theta_err"], color=c,
                            marker=CRLB_KIND_MARKERS.get(k, "v"), ms=5, lw=1.6, capsize=2,
                            ls="--" if big else "-", mfc="white" if big else c)
            cb = np.nan
            if bound is not None:
                r = bound[np.isclose(bound.pitch_mm, p)]
                cb = float(r[col].iloc[0]) if not r.empty and col in r else np.nan
            if np.isfinite(cb):
                ax.axhline(cb, color="#52514e", lw=1.4)
                sec = ax.secondary_yaxis("right", functions=(lambda t, cb=cb: (cb / np.maximum(t, 1e-9)) ** 2,
                                                             lambda e, cb=cb: cb / np.sqrt(np.maximum(e, 1e-9))))
                sec.set_ylabel(r"$\eta = (\Theta_{\rm CRLB}/\Theta)^2$", fontsize=9)
            ax.set(xscale="log", yscale="log",
                   title=f"{plabel(p)}, {ro} readout" + ("" if np.isfinite(cb) else " (CRLB n/a)"))
            ax.set_ylabel(r"$\Theta = \sigma_\theta\sqrt{N}$ [deg$\sqrt{\rm ev}$]")
    for ax in axes[-1]:
        ax.set_xlabel(r"usable events $N$")
    h = [Line2D([], [], color=CRLB_KIND_COLORS.get(kind(m), "#7f7f7f"), marker=CRLB_KIND_MARKERS.get(kind(m), "v"),
                ls="--" if mult(m) > 1 else "-", mfc="white" if mult(m) > 1 else None, label=mlabel(m)) for m in ms]
    h.append(Line2D([], [], color="#52514e", lw=1.4, label="CRLB (readout of the column)"))
    fig.suptitle(rf"Efficiency vs the Cramer-Rao bound, $\theta_{{\rm true}} = {th:g}^\circ$", y=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 0.99))
    fig.legend(handles=h, loc="lower center", ncol=min(len(h), 5), fontsize=8.5)
    return fig


PITCH_KIND_COLORS = {"centroid": "#2a78d6", "emd_sliced": "#eb6834", "fnd": "#1baf7a",
                     "emd_exact": "#6250d6", "cnn": "#eda100"}
PITCH_KIND_MARKERS = {"centroid": "s", "emd_sliced": "o", "fnd": "^", "emd_exact": "D", "cnn": "P"}


@figure("pitch")
def pitch(run, methods=None, N=None, sources=None, per="usable", n_boot=1000):
    """Headline pitch figure: every method vs pitch at fixed N, one row per readout (continuous,
    cell), one column per N. Trials are pooled over theta_true (residuals centred per angle) with
    95% paired-bootstrap CIs over trials (_paired_sigmas). Under sweep.same_samples the angles
    reuse the same events, so pooling adds no information for continuous readout and only a
    little for cell readout; the CIs account for this.
    per='usable':   eta = (Theta_CRLB / Theta)^2 against the CRLB of the row's readout
                    (_crlb_bound; the cell row falls back to the continuous CRLB below 50 mm, where
                    the pool can't resolve the cell-hop bound, so eta there is a lower limit).
    per='ratio':    sigma / sigma of the centroid with the same readout, paired on the same trials
                    within the method's own study. This cancels the sample-to-sample scatter that
                    eta shares with the centroid (about +-10% per point at K = 200).
    per='exposure': Theta_tot = sigma * sqrt(n_total) [deg sqrt(recorded events)], lower = fewer
                    recorded events; grey: the row's CRLB / sqrt(eff). This folds in the veto loss.
    sources: {method: study} takes that method's trials from another run, e.g. fnd_parab from
    paper_main_fnd (rerun after the tie fix, different seed); its ratio uses that run's centroid.
    Colour = estimator, dashed/hollow = large template (ref_mult > 1)."""
    import pandas as pd
    from . import results
    if run.trials is None:
        raise ValueError("needs trials (per-trial estimates); legacy tables have none")
    if per not in ("usable", "ratio", "exposure"):
        raise ValueError(f"per must be 'usable', 'ratio' or 'exposure', not {per!r}")
    sources = dict(sources or {})
    runs = {m: results.load_run(src) for m, src in sources.items()}
    ms = _methods(run.summary, methods) + [m for m in sources if not methods or m in methods]
    ms = list(dict.fromkeys(ms))

    def src(m):
        return runs.get(m, run)

    def spec(m):
        return dict((src(m).config.get("methods", {}) or {}).get(m) or {})

    def kind(m):
        typ = spec(m).get("type", m)
        return typ if typ in PITCH_KIND_COLORS else "other"

    styles = {m: _method_style(src(m), m) for m in ms}

    def centroid_of(m):  # the centroid with m's readout in m's own study
        r = src(m)
        for c in r.config.get("methods", {}):
            if _method_style(r, c) == ("centroid", styles[m][1]):
                return c
        return None

    rng = np.random.default_rng(0)
    rows = []
    for m in ms:
        ref = centroid_of(m) if per == "ratio" else None
        t = src(m).trials
        if "sweep_var" in t and (t["sweep_var"] == "N").any():
            t = t[t["sweep_var"] == "N"]
        t = t[t.method.isin([m, ref])]
        for (p, n), g in t.groupby(["pitch_mm", "N"]):
            v = _paired_sigmas(g, [m], ref, n_boot, rng).get(m)
            if v and (g.method == m).any():
                rows.append(dict(method=m, pitch_mm=p, N=n, n_total=g["n_total"].iloc[0],
                                 eff=g["eff"].iloc[0], **v))
    st = pd.DataFrame(rows)
    Ns = sorted(st["N"].unique()) if N is None else [n for n in N if n in set(st["N"])]
    readouts = ("continuous", "discrete")
    fig, axes = plt.subplots(2, len(Ns), figsize=(4.4 * len(Ns), 7.6), squeeze=False, sharex=True, sharey="row")
    for i, ro in enumerate(readouts):
        for j, n in enumerate(Ns):
            ax = axes[i, j]
            d0 = st[st.N == n]
            ps = np.array(sorted(d0["pitch_mm"].unique()), float)
            if per == "exposure":
                cb = np.array([_crlb_bound(p, ro)[0] for p in ps])
                eff = d0.groupby("pitch_mm")["eff"].first().reindex(ps).to_numpy()
                ax.plot(ps, cb / np.sqrt(eff), color="#52514e", lw=1.3, ls="-" if ro == "discrete" else ":")
            else:
                ax.axhline(1.0, color="#52514e", lw=1.2)
            for m in [m for m in ms if styles[m][1] == ro]:
                d = d0[d0.method == m].sort_values("pitch_mm")
                if d.empty or (per == "ratio" and styles[m][0] == "centroid"):
                    continue
                if per == "exposure":
                    f = np.sqrt(d["n_total"].to_numpy())
                    y, lo, hi = d["sigma"] * f, d["sigma_lo"] * f, d["sigma_hi"] * f
                elif per == "ratio":
                    if "ratio" not in d:
                        continue
                    y, lo, hi = d["ratio"], d["ratio_lo"], d["ratio_hi"]
                else:
                    b = np.array([_crlb_bound(p, ro)[0] for p in d["pitch_mm"]])
                    f = np.sqrt(d["N"].to_numpy())
                    y, lo, hi = [(b / (d[c] * f)) ** 2 for c in ("sigma", "sigma_hi", "sigma_lo")]
                k, big = kind(m), int(spec(m).get("ref_mult", 1)) > 1
                c = PITCH_KIND_COLORS.get(k, "#7f7f7f")
                ax.errorbar(d["pitch_mm"], y, yerr=[y - lo, hi - y], color=c, marker=PITCH_KIND_MARKERS.get(k, "v"),
                            ms=5, lw=1.7, capsize=2, ls="--" if big else "-", mfc="white" if big else c, mew=1.4,
                            label=mlabel(m))
            ax.set(xscale="log", yscale="log")
            for axis in (ax.xaxis, ax.yaxis):  # plain numbers, not 1.7x10^0
                axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: f"{v:g}" if per == "ratio" and f"{v:.2g}"[-1] in "1235" else ""))
            if i == 0:
                ax.set_title(f"N = {n:g}")
            if j == 0:
                rl = "continuous readout" if ro == "continuous" else "cell readout"
                yl = {"usable": r"$\eta = (\Theta_{\rm CRLB}/\Theta)^2$",
                      "ratio": r"$\sigma_\theta / \sigma_\theta$(centroid, same readout)",
                      "exposure": r"$\sigma_\theta\sqrt{n_{\rm total}}$ [deg]"}[per]
                ax.set_ylabel(f"{yl}\n{rl}")
            if i == 1:
                ax.set_xlabel(r"pitch $\Delta x$ [mm]")
        h, lab = [], []
        for ax in axes[i]:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in lab:
                    h.append(hh)
                    lab.append(ll)
        if per == "ratio":
            bl = mlabel("centroid_cont" if ro == "continuous" else "centroid_disc")
        else:
            bl = ("CRLB / $\\sqrt{\\epsilon}$" if per == "exposure" else "CRLB") + \
                 (" (cell-hop $\\geq$ 50 mm, continuous below)" if ro == "discrete" else " (continuous)")
        h.append(Line2D([], [], color="#52514e", lw=1.3, ls=":" if per == "exposure" and ro == "continuous" else "-"))
        lab.append(bl)
        axes[i, -1].legend(h, lab, fontsize=7.5, loc="upper left" if per == "exposure" else "best")
    th = ", ".join(f"{x:g}" for x in sorted(run.trials["theta_true"].unique()))
    title = {"usable": "Efficiency vs pitch", "ratio": "Error relative to the centroid vs pitch",
             "exposure": "Error per recorded event vs pitch"}[per]
    fig.suptitle(title + rf" (pooled $\theta_{{\rm true}}$ = {th}$^\circ$; 95% CI)", y=1.0)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- scan window
# Fixed colour + marker per estimator (entity), whatever subset a figure shows; line style = search.
SCAN_COLORS = {"emd_sliced": "#eda100", "emd_sliced_max": "#eb6834", "mmd_energy": "#2a78d6",
               "mmd_gaussian50": "#1baf7a", "mmd_laplacian50": "#6250d6", "emd_exact": "#e87ba4",
               "emd_sinkhorn": "#008300"}
SCAN_MARKERS = {"emd_sliced": "D", "emd_sliced_max": "^", "mmd_energy": "o", "mmd_gaussian50": "v",
                "mmd_laplacian50": "P", "emd_exact": "s", "emd_sinkhorn": "X"}
SCAN_SUFFIX = {"_w15": "window", "_full": "full"}


def scan_window_stats(t, ref="centroid_cont", window=15.0):
    """Per (pitch, N, theta_true, method) statistics of the residual res = theta_hat - theta_true:
    bias (circular mean), sigma (ddof=1 about the bias, as results.summarize), rmse = sqrt(mean
    res^2) about the truth, hit = fraction with |theta_hat| >= window (a boundary hit for a
    windowed scan, an estimate outside the window otherwise) and outlier = fraction with
    |res| > 3 sigma of `ref` (unclipped) at the same grid point. Adds `ref`_clip: ref's
    estimates clipped to +-window post hoc, the comparator with the same prior as the window."""
    import pandas as pd
    from .results import _stats
    t = t[["pitch_mm", "N", "theta_true", "trial", "method", "theta_hat"]].copy()
    t["theta_hat"] = wrap(t["theta_hat"])
    c = t[t.method == ref].copy()
    c["theta_hat"] = c["theta_hat"].clip(-window, window)
    c["method"] = f"{ref}_clip"
    t = pd.concat([t, c], ignore_index=True)
    t["res"] = wrap(t["theta_hat"] - t["theta_true"])
    keys = ["pitch_mm", "N", "theta_true", "method"]
    g = t.groupby(keys)
    s = g["res"].apply(_stats).unstack()
    s["rmse"] = g["res"].apply(lambda r: float(np.sqrt(np.mean(r ** 2))))
    s["hit"] = g["theta_hat"].apply(lambda x: float(np.mean(np.abs(x) >= window - 1e-6)))
    s = s.reset_index()
    sref = s[s.method == ref].set_index(keys[:3])["sigma"]
    t = t.join(sref.rename("sig_ref"), on=keys[:3])
    out = t.assign(o=np.abs(t["res"]) > 3 * t["sig_ref"]).groupby(keys)["o"].mean().rename("outlier")
    s = s.join(out, on=keys)
    s["K"] = s["K"].astype(int)
    return s


def _scan_base(m):
    for suf in SCAN_SUFFIX:
        if m.endswith(suf):
            return m[:-len(suf)], SCAN_SUFFIX[suf]
    return m, None


@figure("scan_window")
def scan_window(run, pitch=None, methods=None, ref="centroid_cont", window=15.0):
    """Windowed (+-15 deg, *_w15, dashed) vs full-circle (*_full, solid) searches of the same
    estimator on the same samples (configs/scan_window.yaml), at one pitch; only estimators with
    both variants are drawn. Columns: theta_true;
    rows: sigma, bias, RMSE about the truth, the fraction of estimates at or beyond +-window
    (boundary hits for a window, would-be clips for the rest) and the outlier rate (|res| > 3 sigma
    of the unclipped `ref`). Black: `ref` (solid) and `ref` clipped to +-window post hoc (dashed),
    the comparator that carries the same prior as the window. Stats: scan_window_stats."""
    t = run.trials
    if t is None:
        raise ValueError("needs trials (per-trial estimates)")
    if "sweep_var" in t and (t["sweep_var"] == "N").any():
        t = t[t["sweep_var"] == "N"]
    p = float(pitch if pitch is not None else sorted(t["pitch_mm"].unique())[-1])
    t = t[np.isclose(t["pitch_mm"], p)]
    have = set(t["method"])
    both = {b for b, k in map(_scan_base, have) if k and {b + suf for suf in SCAN_SUFFIX} <= have}
    ms = [m for m in (methods or dict.fromkeys(t["method"])) if m in have and _scan_base(m)[0] in both]
    s = scan_window_stats(t[t.method.isin(ms + [ref])], ref=ref, window=window)
    ths = sorted(s["theta_true"].unique())
    rows = [("sigma", r"$\sigma_\theta$ [deg]"), ("bias", r"bias [deg]"),
            ("rmse", r"RMSE about $\theta_{\rm true}$ [deg]"),
            ("hit", rf"fraction $|\hat\theta| \geq {window:g}^\circ$"),
            ("outlier", rf"outliers: $|{{\rm res}}| > 3\sigma$(centroid)")]
    fig, axes = plt.subplots(len(rows), len(ths), figsize=(4.6 * len(ths), 3.0 * len(rows)),
                             sharex=True, sharey="row", squeeze=False)
    lines = [(m, *_scan_base(m)) for m in ms] + [(ref, "centroid", "full"), (f"{ref}_clip", "centroid", "window")]
    for j, th in enumerate(ths):
        d0 = s[s.theta_true == th]
        for i, (col, ylab) in enumerate(rows):
            ax = axes[i, j]
            for m, base, kind in lines:
                d = d0[d0.method == m].sort_values("N")
                if d.empty:
                    continue
                c = "#1f1f1f" if base == "centroid" else SCAN_COLORS.get(base, "#7f7f7f")
                mk = "s" if base == "centroid" else SCAN_MARKERS.get(base, "o")
                ax.plot(d["N"], d[col], color=c, marker=mk, ms=6, lw=2 if kind == "full" else 1.6,
                        ls="-" if kind == "full" else "--", mfc=c if kind == "full" else "white", mew=1.4)
            if col == "bias":
                ax.axhline(0, color="#52514e", lw=1)
            if col in ("hit", "outlier"):
                ax.set_ylim(-0.03, 1.03)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            if col == "sigma":  # linear: a window's sigma is 0 when every trial sits on its edge
                win = "inside" if abs(th) < window else "outside"
                ax.set_title(rf"$\theta_{{\rm true}} = {th:g}^\circ$ ({win} the $\pm{window:g}^\circ$ window)")
            if j == 0:
                ax.set_ylabel(ylab)
            if i == len(rows) - 1:
                ax.set_xlabel(r"usable events $N$")
    h = [Line2D([], [], color=SCAN_COLORS.get(b, "#7f7f7f"), marker=SCAN_MARKERS.get(b, "o"), lw=2, label=SCAN_LABELS.get(b, b))
         for b in dict.fromkeys(_scan_base(m)[0] for m in ms)]
    h += [Line2D([], [], color="#1f1f1f", marker="s", lw=2, label=mlabel(ref)),
          Line2D([], [], color="#1f1f1f", marker="s", mfc="white", ls="--", lw=1.6,
                 label=mlabel(ref) + rf" clipped to $\pm{window:g}^\circ$"),
          Line2D([], [], color="#52514e", lw=2, label="full-circle search (5° + 1° zoom)"),
          Line2D([], [], color="#52514e", lw=1.6, ls="--", label=rf"$\pm{window:g}^\circ$ window search")]
    K = int(s["K"].min())
    fig.suptitle(rf"Search window vs full circle, same samples ($\Delta x = {p:g}$ mm, K = {K})", y=0.995)
    fig.legend(handles=h, loc="upper center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, 0.975))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def solver_ratios(t, pairs, n_boot=1000, seed=0):
    """Paired sigma ratios sigma_a / sigma_b per (pitch, N) for each pair (a, b) on the same trials,
    with 95% bootstrap CIs over trials, pooled over theta_true (_paired_sigmas, as @figure pitch)."""
    import pandas as pd
    if "sweep_var" in t and (t["sweep_var"] == "N").any():
        t = t[t["sweep_var"] == "N"]
    rng = np.random.default_rng(seed)
    rows = []
    for a, b in pairs:
        tt = t[t.method.isin([a, b])]
        for (p, n), g in tt.groupby(["pitch_mm", "N"]):
            if not ((g.method == a).any() and (g.method == b).any()):
                continue
            v = _paired_sigmas(g, [a], b, n_boot, rng)[a]
            rows.append(dict(pair=f"{a} / {b}", a=a, b=b, pitch_mm=p, N=n, **v))
    return pd.DataFrame(rows)


@figure("solver")
def solver(run, pairs=(("emd_exact_full", "emd_sliced_full"), ("emd_sinkhorn_full", "emd_sliced_full")),
           study=None, n_boot=1000):
    """Solver equivalence: paired sigma ratios between transport solvers on the same samples, one
    panel per pair, vs N, one line per pitch, 95% bootstrap CIs over trials (solver_ratios).
    study: take the trials from that run instead (e.g. paper_main's emd_exact / emd_sliced)."""
    from . import results
    src = results.load_run(study) if study else run
    if src.trials is None:
        raise ValueError("needs trials (per-trial estimates)")
    st = solver_ratios(src.trials, [tuple(pr) for pr in pairs], n_boot)
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.4 * len(pairs), 4.4), squeeze=False, sharey=True)
    for ax, (a, b) in zip(axes[0], pairs):
        d0 = st[(st.a == a) & (st.b == b)]
        for p in sorted(d0["pitch_mm"].unique(), reverse=True):
            d = d0[d0.pitch_mm == p].sort_values("N")
            ax.errorbar(d["N"], d["ratio"], yerr=[d["ratio"] - d["ratio_lo"], d["ratio_hi"] - d["ratio"]],
                        color=pcolor(p), marker="o", ms=5, lw=1.8, capsize=3, label=plabel(p))
        ax.axhline(1.0, color="#52514e", lw=1.2)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set(xlabel=r"usable events $N$", title=f"{mlabel(a, short=True)} / {mlabel(b, short=True)}")
        ax.legend(fontsize=8.5)
    axes[0, 0].set_ylabel(r"$\sigma_\theta$ ratio, paired (95% CI)")
    th = ", ".join(f"{x:g}" for x in sorted(src.trials["theta_true"].unique()))
    K = int(src.trials.groupby(["pitch_mm", "N", "theta_true", "method"]).size().min())
    fig.suptitle(rf"Solver equivalence ({src.name}, K = {K}, pooled $\theta_{{\rm true}}$ = {th}$^\circ$)", y=1.02)
    fig.tight_layout()
    return fig


@figure("smearing")
def smearing(run, methods=None):
    """sigma_theta vs Gaussian position smearing, one panel per pitch, one row per N (each row
    shares its y axis). First theta_true only."""
    s = run.summary
    s = s[s["theta_true"] == s["theta_true"].iloc[0]]
    xcol = next(c for c in s.columns if c.startswith("aug_smear"))
    ms = _methods(s, methods)
    ps = _pitches(s)
    Ns = sorted(s["N"].unique())
    fig, axes = plt.subplots(len(Ns), len(ps), figsize=(6 * len(ps), 4.8 * len(Ns)), sharey="row",
                             squeeze=False)
    for arow, N in zip(axes, Ns):
        for ax, p in zip(arow, ps):
            for i, m in enumerate(ms):
                sub = s[(s.pitch_mm == p) & (s.N == N) & (s.method == m)].sort_values(xcol)
                mk, ls = STYLES[i % len(STYLES)]
                ax.errorbar(sub[xcol], sub["sigma"], yerr=sub["sigma_err"], marker=mk, ls=ls,
                            color=f"C{i}", ms=5, lw=1.8, capsize=2, label=mlabel(m))
            ax.axhline(1.0, color="gray", ls=":", lw=1.2)
            title = plabel(p) if len(Ns) == 1 else f"{plabel(p)}, N = {N:g}"
            ax.set(title=title, xlabel=r"position smearing $\sigma_{\rm smear}$ [mm]")
        arow[0].set_ylabel(r"$\sigma_\theta$ [deg]")
    axes[0][0].legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    return fig


def _pow10_axis(axis, lo, hi, minor=True):
    """An axis whose data are log10 values: major ticks at the integers labeled 10^n, minor
    ticks at log10(k 10^n), k = 2..9. Only the labels change, not the data."""
    n = np.arange(np.floor(lo), np.ceil(hi) + 1)
    axis.set_major_locator(matplotlib.ticker.FixedLocator(n))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: rf"$10^{{{v:.0f}}}$"))
    if minor:
        axis.set_minor_locator(matplotlib.ticker.FixedLocator(
            [np.log10(k) + e for e in n for k in range(2, 10)]))


def _phase_grid(run, method):
    s = run.summary
    s = s[s["theta_true"] == s["theta_true"].iloc[0]]
    return (s[s.method == method].pivot_table(index="N", columns="pitch_mm", values="sigma")
            .dropna(how="all").dropna(axis=1, how="all"))


def _phase2d_panel(ax, pv, norm, levels, cmap):
    """One sigma_theta(dx, N) map on ax from pivot pv (index N, columns pitch): colored cells with
    edges at the log midpoints, missing points white, labeled contours at `levels` (degrees),
    10^n axis labels. Contour lines are dark where the colormap is light and white where it is
    dark, so they stay visible with either orientation of the colormap."""
    x, y, S = np.log10(pv.columns.values), np.log10(pv.index.values), pv.values

    def edges(c):
        m = (c[1:] + c[:-1]) / 2
        return np.r_[2 * c[0] - m[0], m, 2 * c[-1] - m[-1]]

    ax.grid(False)
    ax.set_facecolor("white")                    # missing grid points show as white cells
    cm = plt.get_cmap(cmap)
    mesh = ax.pcolormesh(edges(x), edges(y), np.ma.masked_invalid(S), cmap=cm, norm=norm, shading="flat")
    lv = [v for v in levels if np.nanmin(S) < v < np.nanmax(S)]
    if lv:
        lum = [np.dot(cm(norm(v))[:3], (0.299, 0.587, 0.114)) for v in lv]
        cols = ["0.1" if L > 0.5 else "w" for L in lum]
        cs = ax.contour(x, y, np.log10(S), levels=np.log10(lv), colors=cols, linewidths=1.0,
                        linestyles="solid")
        ax.clabel(cs, fmt=lambda v: f"{10 ** v:g}°", fontsize=8.5)
    _pow10_axis(ax.xaxis, *edges(x)[[0, -1]]); _pow10_axis(ax.yaxis, *edges(y)[[0, -1]])
    ax.set_xlim(edges(x)[[0, -1]]); ax.set_ylim(edges(y)[[0, -1]])
    return mesh


def _phase_colorbar(fig, mesh, ax, levels, color, lo, hi):
    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    if color == "log":
        cb.set_ticks([v for v in levels if lo <= v <= hi])
        cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        cb.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    cb.set_label(r"$\sigma_\theta$ [deg], log scale" if color == "log" else r"$\sigma_\theta$ [deg]")
    return cb


def _phase_norm(S, color):
    lo, hi = np.nanmin(S), np.nanmax(S)
    return (matplotlib.colors.LogNorm(lo, hi) if color == "log" else matplotlib.colors.Normalize(0, hi)), lo, hi


@figure("phase2d")
def phase2d(run, method="centroid_disc", levels=(0.2, 0.5, 1, 2, 5, 10), color="log", cmap="viridis_r",
            title=True):
    """Map of sigma_theta(dx, N) for one method (_phase2d_panel). color: "log" (color in log sigma,
    colorbar labeled in degrees at `levels`) or "linear". cmap: reversed viridis by default, so a
    smaller (better) sigma is lighter."""
    pv = _phase_grid(run, method)
    norm, lo, hi = _phase_norm(pv.values, color)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    mesh = _phase2d_panel(ax, pv, norm, levels, cmap)
    ax.set(xlabel=r"pitch $\Delta x$ [mm]", ylabel=r"usable events $N$")
    _phase_colorbar(fig, mesh, ax, levels, color, lo, hi)
    if title:
        ax.set_title(rf"$\sigma_\theta(\Delta x, N)$: {mlabel(method)}")
    return fig


@figure("phase2d_multi")
def phase2d_multi(run, methods=("centroid_disc", "emd_sliced", "fnd_parab"), titles=None,
                  levels=(0.2, 0.5, 1, 2, 5, 10, 20), color="log", cmap="viridis_r", sources=None,
                  size=None):
    """phase2d for several methods side by side, one panel each, on the union of their
    (pitch, N) grids and one shared color scale, so equal colors mean equal sigma. Points a method
    lacks are white. sources: {method: study} takes that method's summary from another study with
    the same grid (e.g. an FND rerun). titles: panel titles (default: display names)."""
    from . import results
    pvs = []
    for m in methods:
        r = results.load_run(sources[m]) if sources and m in sources else run
        pvs.append(_phase_grid(r, m))
    cols = sorted(set().union(*[p.columns for p in pvs])); idx = sorted(set().union(*[p.index for p in pvs]))
    pvs = [p.reindex(index=idx, columns=cols) for p in pvs]
    norm, lo, hi = _phase_norm(np.concatenate([p.values.ravel() for p in pvs]), color)
    n = len(methods)
    fig, axs = plt.subplots(1, n, figsize=size or (3.6 * n + 1.0, 3.9), sharey=True, constrained_layout=True)
    axs = np.atleast_1d(axs)
    for k, (ax, m, pv) in enumerate(zip(axs, methods, pvs)):
        mesh = _phase2d_panel(ax, pv, norm, levels, cmap)
        ax.set_xlabel(r"pitch $\Delta x$ [mm]")
        ax.set_title(titles[k] if titles else mlabel(m))
    axs[0].set_ylabel(r"usable events $N$")
    _phase_colorbar(fig, mesh, list(axs), levels, color, lo, hi)
    return fig


@figure("phase3d")
def phase3d(run, method="centroid_disc", overlay=None):
    """3D surface log sigma_theta(dx, N) for one method. `overlay` draws a second method on the
    same (dx, N) grid as a red wireframe; grid points where it was skipped are left open.
    Axes hold log10 values, labeled 10^n."""
    def grid(m):
        return _phase_grid(run, m)

    pv = grid(method)
    X, Y = np.meshgrid(np.log10(pv.columns.values), np.log10(pv.index.values))
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X, Y, np.log10(pv.values), cmap="viridis", lw=0.5, edgecolors="k",
                           alpha=0.6 if overlay else 0.9)   # mplot3d does not depth-sort artists
    title = rf"$\sigma_\theta(\Delta x, N)$: {mlabel(method)}"
    if overlay:
        po = grid(overlay).reindex(index=pv.index, columns=pv.columns)
        ax.plot_wireframe(X, Y, np.log10(po.values), color="tab:red", lw=0.9)
        ax.legend(handles=[Patch(facecolor=plt.cm.viridis(0.6), edgecolor="k", label=method),
                           Line2D([], [], color="tab:red", lw=0.9, label=overlay)],
                  loc="upper left", fontsize=9)
        title = rf"$\sigma_\theta(\Delta x, N)$: {method} (surface) vs {overlay} (wireframe)"
    ax.view_init(elev=24, azim=-215)
    ax.zaxis.labelpad = 10                       # clear of the z tick labels
    ax.set(xlabel=r"$\Delta x$ [mm]", ylabel=r"$N$", zlabel=r"$\sigma_\theta$ [deg]", title=title)
    Z = np.log10(pv.values)
    for axis, v in ((ax.xaxis, X), (ax.yaxis, Y), (ax.zaxis, Z)):
        lim = (np.nanmin(v), np.nanmax(v))
        _pow10_axis(axis, *lim, minor=False)        # mplot3d draws no minor ticks
    ax.set_xlim(X.min(), X.max()); ax.set_ylim(Y.min(), Y.max())
    ax.set_zlim(np.floor(np.nanmin(Z) * 2) / 2, np.ceil(np.nanmax(Z) * 2) / 2)
    cb = fig.colorbar(surf, ax=ax, orientation="horizontal", shrink=0.55, pad=0.08, label=r"$\sigma_\theta$ [deg]")
    _pow10_axis(cb.ax.xaxis, np.nanmin(Z), np.nanmax(Z))
    return fig


@figure("phase3d_edge")
def phase3d_edge(run, method="centroid_disc", tilt=10.0):
    """Flatness check for the phase3d sheet: fit the plane log sigma = a + b log dx + c log N to
    every grid point of `method`, then show the surface nearly edge-on in orthographic projection,
    once looking along the plane's N direction (the N rows stack up; what is left is the shape in dx)
    and once along its dx direction (the dx columns stack up). The fitted plane is the red wireframe:
    a flat sheet lies on it. tilt: degrees the eye is raised above the plane (0 = exactly edge-on);
    deviations from the plane keep their full scale on the z axis at any small tilt."""
    s = run.summary
    s = s[s["theta_true"] == s["theta_true"].iloc[0]]
    pv = (s[s.method == method].pivot_table(index="N", columns="pitch_mm", values="sigma")
          .dropna(how="all").dropna(axis=1, how="all"))
    X, Y = np.meshgrid(np.log10(pv.columns.values), np.log10(pv.index.values))
    Z = np.log10(pv.values)
    ok = np.isfinite(Z)
    A = np.c_[np.ones(ok.sum()), X[ok], Y[ok]]
    (a, b, c), *_ = np.linalg.lstsq(A, Z[ok], rcond=None)
    P = a + b * X + c * Y
    rms = np.sqrt(np.mean((Z[ok] - P[ok]) ** 2))
    d = s[s.method == method]
    stat = np.median(np.log10(1 + d["sigma_err"] / d["sigma"]))
    lim = [(X.min(), X.max()), (Y.min(), Y.max()), (np.nanmin([Z, P]), np.nanmax([Z, P]))]
    box = np.array([4.0, 4.0, 3.0])
    span = np.array([hi - lo for lo, hi in lim])

    normal = np.array([-b, -c, 1.0]) * span / box             # plane normal in box units, pointing up
    normal /= np.linalg.norm(normal)

    def eye(direction):
        """(elev, azim) of a view along an in-plane data direction, raised `tilt` degrees off the
        plane, with mplot3d's per-axis box scaling (axes span `box` units)."""
        v = -np.asarray(direction, float) * box / span      # eye on the low-dx / low-N side
        v = np.cos(np.radians(tilt)) * v / np.linalg.norm(v) + np.sin(np.radians(tilt)) * normal
        return np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))), np.degrees(np.arctan2(v[1], v[0]))

    views = [((0, 1, c), "y", r"looking along $N$: the 15 $N$ rows stack up", r"$\log_{10}N$ (into the page)"),
             ((1, 0, b), "x", r"looking along $\Delta x$: the 12 pitches stack up",
              r"$\log_{10}\Delta x$ (into the page)")]
    fig = plt.figure(figsize=(13, 6.2))
    for i, (direction, hidden, label, hidden_label) in enumerate(views):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        ax.set_proj_type("ortho")
        ax.set_box_aspect(box)
        ax.plot_surface(X, Y, Z, cmap="viridis", lw=0.4, edgecolors="k", alpha=0.75)
        ax.plot_wireframe(X, Y, P, color="tab:red", lw=0.8)
        ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_zlim(*lim[2])
        ax.view_init(*eye(direction))
        ax.set(xlabel=r"$\log_{10}\Delta x$ [mm]", ylabel=r"$\log_{10}N$", zlabel=r"$\log_{10}\sigma_\theta$ [deg]")
        getattr(ax, f"set_{hidden}ticklabels")([])           # the foreshortened axis: labels would pile up
        getattr(ax, f"set_{hidden}label")(hidden_label, fontsize=9)
        ax.set_title(label, fontsize=10.5)
    fig.legend(handles=[Patch(facecolor=plt.cm.viridis(0.6), edgecolor="k", label=f"{method} (data)"),
                        Line2D([], [], color="tab:red", lw=0.9,
                               label=rf"plane fit: $\log_{{10}}\sigma_\theta = {a:.2f} {b:+.3f}\,\log_{{10}}\Delta x "
                                     rf"{c:+.3f}\,\log_{{10}}N$")],
               loc="lower center", ncol=2, fontsize=9.5)
    fig.suptitle(rf"Is the $\sigma_\theta(\Delta x, N)$ sheet flat? {method}: rms residual from the plane "
                 rf"{rms:.3f} dex (median statistical error {stat:.3f} dex)", y=0.97)
    fig.subplots_adjust(left=0.02, right=0.97, bottom=0.1, top=0.9, wspace=0.08)
    return fig


@figure("full360")
def full360(run, method="fnd_argmin", bin_deg=15.0):
    """Linearity (mean estimate vs truth) and isotropy (sigma in angular sectors)."""
    s = run.summary
    s = s[s.method == method]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 7.5), sharex=True,
                                 gridspec_kw={"height_ratios": [1.2, 1], "hspace": 0.08})
    a1.plot([-180, 180], [-180, 180], "k--", lw=1, label="identity")
    edges = np.arange(-180, 180 + bin_deg, bin_deg)
    centers = 0.5 * (edges[1:] + edges[:-1])
    for p in _pitches(s):
        sub = s[s.pitch_mm == p].sort_values("theta_true")
        t, m = sub["theta_true"].values.astype(float), sub["mean"].values.astype(float)
        jump = np.where(np.abs(np.diff(m)) > 150)[0] + 1
        a1.plot(np.insert(t, jump, np.nan), np.insert(m, jump, np.nan), color=pcolor(p), lw=1.6, label=plabel(p))
        b = np.digitize(sub["theta_true"], edges) - 1
        g = sub.groupby(b)["sigma"]
        idx = g.mean().index
        a2.errorbar(centers[idx], g.mean(), yerr=g.std() / np.sqrt(g.count()), fmt="o-",
                    color=pcolor(p), ms=4.5, capsize=3, lw=1.3)
    a1.set(ylabel=r"mean $\hat\theta$ [deg]", title=f"Full-circle response: {method}")
    a1.legend(fontsize=9, loc="upper left")
    a2.axhline(1.0, color="gray", ls=":", lw=1.2)
    a2.set(xlabel=r"$\theta_{\rm true}$ [deg]", ylabel=rf"$\sigma_\theta$ [deg] ({bin_deg:g}° sectors)",
           xlim=(-185, 185))
    return fig


@figure("pair")
def pair(run, a="fnd_parab", b="fnd_sine", N=None):
    """Per-trial estimates of two methods on the same samples: scatter + |difference|."""
    t = run.trials
    if t is None:
        raise ValueError("pair figure needs per-trial data (trials.csv)")
    N = N or (10000 if (t.N == 10000).any() else t.N.max())
    t = t[t.N == N]
    keys = [c for c in ("pitch_mm", "N", "theta_true", "trial") if c in t]
    w = t.pivot_table(index=keys, columns="method", values="theta_hat").reset_index()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    lim = np.nanmax(np.abs(w[[a, b]].values)) * 1.1
    a1.plot([-lim, lim], [-lim, lim], "k--", lw=1)
    for p in _pitches(w):
        sub = w[w.pitch_mm == p]
        a1.scatter(sub[a], sub[b], s=22, color=pcolor(p), alpha=0.8, label=plabel(p))
        a2.hist(np.abs(wrap(sub[a] - sub[b])), bins=20, histtype="step", lw=1.8, color=pcolor(p), label=plabel(p))
    a1.set(xlabel=rf"$\hat\theta$ {a} [deg]", ylabel=rf"$\hat\theta$ {b} [deg]", title=f"same samples, N={N:,}")
    a2.set(xlabel=rf"$|\hat\theta_{{a}} - \hat\theta_{{b}}|$ [deg]", ylabel="trials", title=f"{a} vs {b}")
    a1.legend(fontsize=9)
    fig.tight_layout()
    return fig


@figure("landscape")
def landscape(run, methods=None, N=None, trials=0, sources=None, ties=True):
    """Min-max normalized loss L(phi) (mean +/- std over trials), one panel per pitch.
    N: which sample size to show (default: the first in the file). trials: also draw the first
    `trials` single-trial curves, each min-max normalized on its own. ties: give in the legend the
    fraction of trials whose minimum is tied (several phi share the smallest loss). sources:
    {method: study} takes that method's curves from another landscape run (e.g. emd_sinkhorn from
    landscape_paper_sinkhorn); a method with fewer trials than the others gets "K = n" in its label."""
    import pandas as pd
    from . import results
    L = run.landscape
    if L is None:
        raise ValueError("landscape figure needs landscape.csv (config kind: landscape)")
    for m, study in (sources or {}).items():
        o = results.load_run(study).landscape
        L = pd.concat([L[L.method != m], o[o.method == m]], ignore_index=True)
    N = int(L["N"].iloc[0]) if N is None else int(N)
    L = L[L.N == N]
    ms = _methods(L, methods)
    ps = _pitches(L)
    kmax = L.groupby("method")["trial"].nunique().max()
    fig, axes = plt.subplots(1, len(ps), figsize=(6.2 * len(ps), 4.8), sharey=True, squeeze=False)
    for ax, p in zip(axes[0], ps):
        for i, m in enumerate(ms):
            Lm = L[(L.pitch_mm == p) & (L.method == m)]
            g = Lm.groupby("phi")["loss"]
            mu, sd = g.mean(), g.std()
            rng = (mu.max() - mu.min()) or 1.0
            y, e = (mu - mu.min()) / rng, sd / rng
            mins = Lm.groupby("trial")["loss"].transform("min")
            tied = ((Lm.loss == mins).groupby(Lm.trial).sum() > 1).mean()
            mk, ls = STYLES[i % len(STYLES)]
            kt = Lm["trial"].nunique()
            notes = ([f"ties {tied:.0%}"] if ties else []) + ([f"$K = {kt}$"] if kt < kmax else [])
            ax.plot(mu.index, y, marker=mk, ls=ls, color=f"C{i}", ms=4, lw=1.8, markevery=max(1, len(mu) // 36),
                    label=mlabel(m, short=True) + (f" ({', '.join(notes)})" if notes else ""))
            ax.fill_between(mu.index, y - e, y + e, color=f"C{i}", alpha=0.15)
            for t in sorted(Lm.trial.unique())[:trials]:
                c = Lm[Lm.trial == t].sort_values("phi")
                r = (c.loss.max() - c.loss.min()) or 1.0
                ax.plot(c.phi, (c.loss - c.loss.min()) / r, color=f"C{i}", lw=0.5, alpha=0.5)
        ax.set(title=f"{plabel(p)}, N={N:,}", xlabel=r"trial rotation $\phi$ [deg]")
    axes[0][0].set_ylabel(r"normalized loss $\tilde L(\phi)$")
    axes[0][0].legend(fontsize=9)
    fig.tight_layout()
    return fig


@figure("bin_scan")
def bin_scan(run, ref="centroid_cont", extra=()):
    """FND efficiency relative to `ref`, (Theta_ref / Theta_fnd)^2, vs the histogram bin width
    (option bin_mm; the pitch when unset). One panel per pitch, one line per N. Only plain FND
    variants (no width_mm / normalise) form the lines; methods named in `extra` are drawn as
    open markers at their own bin."""
    s = run.summary
    specs = run.config.get("methods", {})

    def is_fnd(m):
        return specs.get(m, {}).get("type", m) == "fnd"

    plain = [m for m in dict.fromkeys(s.method) if is_fnd(m) and m not in extra
             and not specs[m].get("width_mm") and not specs[m].get("normalise")]
    ps = _pitches(s)
    fig, axes = plt.subplots(1, len(ps), figsize=(4.6 * len(ps), 4.2), sharey=True, squeeze=False)
    for ax, p in zip(axes[0], ps):
        sp = s[s.pitch_mm == p]
        for j, n in enumerate(sorted(sp.N.unique())):
            sn = sp[sp.N == n]
            th_ref = sn[sn.method == ref].Theta
            if th_ref.empty:
                continue
            th_ref = float(th_ref.iloc[0])
            pts = sorted((float(specs[m].get("bin_mm") or p), float(sn[sn.method == m].Theta.iloc[0]))
                         for m in plain if (sn.method == m).any())
            pts = sorted(dict(pts).items())
            if pts:
                b, th = zip(*pts)
                ax.plot(b, (th_ref / np.array(th)) ** 2, marker=STYLES[j % len(STYLES)][0],
                        color=f"C{j}", lw=1.6, label=f"N={int(n):,}")
            for k, m in enumerate(extra):
                if (sn.method == m).any():
                    th = float(sn[sn.method == m].Theta.iloc[0])
                    ax.plot(float(specs[m].get("bin_mm") or p), (th_ref / th) ** 2, ls="none",
                            marker="osD^v"[k % 5], mfc="none", color=f"C{j}", ms=9,
                            label=mlabel(m) if j == 0 else None)
        ax.axvline(p, color="gray", ls=":", lw=1)
        ax.set(xscale="log", title=plabel(p), xlabel="FND bin width [mm]")
    axes[0][0].set_ylabel(r"$(\Theta_{\rm centroid}/\Theta_{\rm FND})^2$")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    return fig


@figure("hits")
def hits(run=None, pitches=(150, 50, 5), n_events=40, width=450.0):
    """Detector face with cell grid, prompt-cell veto circle and example event vectors."""
    from .data import Geometry, load_events
    ev = load_events(max_events=n_events)
    fig, axes = plt.subplots(1, len(pitches), figsize=(5.3 * len(pitches), 5.5))
    for ax, p in zip(axes, pitches):
        g = Geometry(p, width)
        for e in g.edges:
            ax.axvline(e, color="gray", lw=0.5, alpha=0.6)
            ax.axhline(e, color="gray", lw=0.5, alpha=0.6)
        ax.add_patch(plt.Circle((0, 0), g.cut_radius, fill=False, ec="#6250d6", ls="--", lw=1.2))
        for v, c in zip(ev.vtx, ev.cap):
            ax.annotate("", xy=c[:2], xytext=v[:2], arrowprops=dict(arrowstyle="->", lw=0.7, alpha=0.6))
        ax.plot(ev.vtx[:, 0], ev.vtx[:, 1], ".", color="#e34948", ms=5)
        ax.plot(ev.cap[:, 0], ev.cap[:, 1], ".", color="#2a78d6", ms=5)
        ax.set(xlim=(-240, 240), ylim=(-240, 240), aspect="equal", xlabel="x [mm]",
               title=rf"{plabel(p)} (${g.grid_size}\times{g.grid_size}$)")
        ax.grid(False)
    axes[0].set_ylabel("y [mm]")
    fig.legend(handles=[Line2D([], [], marker=".", color="#e34948", ls="none", ms=8, label=r"prompt vertex ($e^+$)"),
                        Line2D([], [], marker=".", color="#2a78d6", ls="none", ms=8, label="capture ($n$)"),
                        Line2D([], [], color="k", lw=1, label="displacement"),
                        Line2D([], [], color="#6250d6", ls="--", label=r"veto $r \leq \Delta x/\sqrt{2}$")],
               loc="upper center", ncol=4, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


# ----------------------------------------------------------------------------- driver
# ----------------------------------------------------------------------------- cellhop (kind: cellhop)
CELLHOP_STYLE = {"centroid_disc": ("black", "o", "--"), "fnd_sine": ("#eb6834", "s", "-"),
                 "fnd_parab": ("#b0b0b0", "s", ":"), "emd_sliced": ("#2a78d6", "D", "-")}


CELLHOP_LABELS = {"centroid_disc": "cell centroid", "fnd_sine": r"FND ($|\sin|$ fit)",
                  "fnd_parab": "FND (parabola)", "emd_sliced": r"EMD (8 projections)"}


def _cellhop_rmse(t):
    """RMSE pooled over directions, per (pitch, E, method, bank); failed draws (NaN) excluded."""
    t = t[np.isfinite(t["theta_hat"])].copy()
    t["e2"] = wrap(t["theta_hat"] - t["theta_true"]) ** 2
    g = t.groupby(["pitch_mm", "N", "method", "bank"])["e2"].mean() ** 0.5
    return g.rename("rmse").reset_index()


def _cellhop_handles(methods):
    h = []
    for m in methods:
        c, mk, ls = CELLHOP_STYLE.get(m, ("#7f7f7f", "^", "-"))
        h.append(Line2D([], [], color=c, marker=mk, ls=ls, label=CELLHOP_LABELS.get(m, METHOD_LABELS.get(m, m))))
    h += [Line2D([], [], color="k", marker="o", ls="", label="reference bank 0"),
          Line2D([], [], color="k", marker="o", mfc="none", ls="", label="reference bank 1")]
    return h


@figure("cellhop")
def cellhop(run, pitches=(150, 50, 5), methods=None):
    """kind: cellhop -- RMSE pooled over directions against incident count E, one panel per pitch.
    Template methods: filled / hollow markers = reference bank 0 / 1."""
    r = _cellhop_rmse(run.trials)
    methods = methods or [m for m in CELLHOP_STYLE if m in set(r["method"])]
    fig, axes = plt.subplots(1, len(pitches), figsize=(4.2 * len(pitches), 3.8), sharey=True)
    for ax, p in zip(np.atleast_1d(axes), pitches):
        for m in methods:
            c, mk, ls = CELLHOP_STYLE.get(m, ("#7f7f7f", "^", "-"))
            for b, d in r[(r["pitch_mm"] == p) & (r["method"] == m)].groupby("bank"):
                d = d.sort_values("N")
                ax.plot(d["N"], d["rmse"], color=c, marker=mk, ls=ls, mfc="none" if b == 1 else c)
        ax.set(xscale="log", yscale="log", title=plabel(p), xlabel=r"incident events $n_{\mathrm{inc}}$")
    np.atleast_1d(axes)[0].set_ylabel(r"RMSE [deg]")
    fig.legend(handles=_cellhop_handles(methods), loc="lower center", ncol=len(methods) + 2,
               bbox_to_anchor=(0.5, -0.08), fontsize=9)
    fig.tight_layout()
    return fig


@figure("cellhop_pitch")
def cellhop_pitch(run, E=10000, methods=None):
    """kind: cellhop -- RMSE pooled over directions against pitch at one incident count E."""
    r = _cellhop_rmse(run.trials)
    r = r[r["N"] == E]
    methods = methods or [m for m in CELLHOP_STYLE if m in set(r["method"])]
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for m in methods:
        c, mk, ls = CELLHOP_STYLE.get(m, ("#7f7f7f", "^", "-"))
        for b, d in r[r["method"] == m].groupby("bank"):
            d = d.sort_values("pitch_mm")
            ax.plot(d["pitch_mm"], d["rmse"], color=c, marker=mk, ls=ls, mfc="none" if b == 1 else c)
    ax.set(xscale="log", xlabel=r"pitch $\Delta x$ [mm]", ylabel="RMSE [deg]", title=rf"$n_{{\mathrm{{inc}}}} = {E:,}$")
    ax.legend(handles=_cellhop_handles(methods), fontsize=8)
    fig.tight_layout()
    return fig


def _panel_labels(fig):
    """Letter the panels of a multi-panel figure (A), (B), ... in reading order (Frontiers style;
    Zev, 2026-12-09). Colorbars and switched-off axes (legend holders) are not panels."""
    axes = [a for a in fig.axes if a.get_label() != "<colorbar>" and a.axison and a.get_visible()]
    if len(axes) < 2:
        return
    fig.canvas.draw()  # final positions, so the reading order holds after tight/constrained layout

    def key(a):
        b = a.get_position()
        return (-round(b.y1, 2), round(b.x0, 2))
    for i, a in enumerate(sorted(axes, key=key)):
        put = a.text2D if hasattr(a, "zaxis") else a.text
        tag = chr(65 + i) if i < 26 else chr(64 + i // 26) + chr(65 + i % 26)   # ..., Z, AA, AB, ...
        put(0.0, 1.02, f"({tag})", transform=a.transAxes, ha="left", va="bottom",
            fontsize=getattr(fig, "_panel_fontsize", 13), fontweight="bold")


def make_plots(run, only=None, formats=("png",), panel_labels=True, **overrides):
    """Render the figures listed in run.config['plots'] (or just `only`) to run.plot_dir, once per
    file format in `formats` (png, pdf, ...). panel_labels: letter multi-panel figures (A), (B), ..."""
    entries = list(run.config.get("plots", []))
    if only:
        entries = [e for e in entries if only in (e["figure"], e.get("name"))] or [{"figure": only}]
    run.plot_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for e in entries:
        e = dict(e)
        fn = FIGURES[e.pop("figure")]
        name = e.pop("name", fn.__name__)
        params = inspect.signature(fn).parameters
        e.update({k: v for k, v in overrides.items() if v is not None and k in params})
        try:
            fig = fn(run, **e)
        except Exception as exc:  # keep going; one bad figure should not block the rest
            print(f"[plot] {name}: FAILED ({type(exc).__name__}: {exc})")
            continue
        if panel_labels:
            _panel_labels(fig)
        # A 3D axes' tight bbox leaves out its z label (matplotlib 3.7), so "tight" cropped it off.
        # bbox_extra_artists replaces the default list (suptitle, fig.legend), so extend that list.
        zlabels = [a.zaxis.label for a in fig.axes if hasattr(a, "zaxis")]
        extra = fig.get_default_bbox_extra_artists() + zlabels if zlabels else None
        for fmt in formats:
            fig.savefig(run.plot_dir / f"{name}.{fmt}", bbox_inches="tight", bbox_extra_artists=extra)
            out.append(run.plot_dir / f"{name}.{fmt}")
            print(f"[plot] {out[-1]}")
        plt.close(fig)
    return out
