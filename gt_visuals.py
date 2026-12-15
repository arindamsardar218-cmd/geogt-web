"""Visual layer of the dashboard (matplotlib only, no Tk): glow lines, gradient fills,
multi-index chart, analytics board and a blit-based "reveal" animation."""
import warnings

import numpy as np
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Polygon, Rectangle

from gt_indices import INDEX_DEFS, PRIMARY_ORDER, health_class, percentile_rank

BG, PANEL = "#1e293b", "#0f172a"
TXT, MUTED, EDGE, GRID = "#f8fafc", "#94a3b8", "#334155", "#94a3b8"
GOLD = "#facc15"

VEG_CMAP = LinearSegmentedColormap.from_list("veg", ["#7c2d12", "#ca8a04", "#a3e635", "#166534"])
VEG_CMAP.set_bad("#334155")
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "heat", ["#0b1220", "#1e3a8a", "#0891b2", "#4ade80", "#fde047"])
HEAT_CMAP.set_bad("#1e293b")


# ----------------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------------
def _runs(y):
    ok = np.isfinite(y)
    out, i, n = [], 0, len(y)
    while i < n:
        if ok[i]:
            j = i
            while j + 1 < n and ok[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def glow_line(ax, x, y, color, lw=2.4, marker="o", ms=6.5, label=None, ls="-", zorder=6, glow=True):
    """A neon-style line: 3 translucent halos under a solid line. Returns (main, all_artists)."""
    arts = []
    if glow:
        for mult, alpha in ((5.2, 0.06), (3.3, 0.11), (1.9, 0.20)):
            h, = ax.plot(x, y, color=color, lw=lw * mult, alpha=alpha, solid_capstyle="round",
                         zorder=zorder - 1)
            arts.append(h)
    main, = ax.plot(x, y, color=color, lw=lw, ls=ls, marker=marker, ms=ms, mfc=color,
                    mec="#0b1220", mew=1.3, label=label, zorder=zorder, solid_capstyle="round")
    arts.append(main)
    return main, arts


def gradient_fill(ax, x, y, color, y0, top_alpha=0.42, zorder=2):
    """Area under a curve that fades from `color` at the line to transparent at y0."""
    arts = []
    r, g, b = to_rgb(color)
    for i, j in _runs(y):
        if j <= i:
            continue
        xs, ys = x[i:j + 1], y[i:j + 1]
        top = float(np.nanmax(ys))
        if top <= y0:
            continue
        rgba = np.zeros((96, 1, 4))
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = r, g, b
        rgba[:, 0, 3] = np.linspace(top_alpha, 0.0, 96)
        poly = Polygon([(xs[0], y0), *zip(xs, ys), (xs[-1], y0)], closed=True,
                       fc="none", ec="none", transform=ax.transData)
        ax.add_patch(poly)
        im = ax.imshow(rgba, extent=(xs[0], xs[-1], y0, top), origin="upper", aspect="auto",
                       zorder=zorder, interpolation="bilinear")
        im.set_clip_path(poly)
        arts += [im, poly]
    return arts


def _background(ax, top="#0b1220", bottom="#18253d"):
    c1, c2 = np.array(to_rgb(top)), np.array(to_rgb(bottom))
    t = np.linspace(0, 1, 64)[:, None, None]
    img = c1 + (c2 - c1) * t
    ax.imshow(img, extent=(0, 1, 0, 1), transform=ax.transAxes, origin="upper",
              aspect="auto", zorder=0, interpolation="bilinear")


def _style_axes(ax, fs, color=None):
    for sp in ax.spines.values():
        sp.set_color(EDGE)
    ax.tick_params(colors=color or MUTED, labelsize=fs - 0.5)


def _finite_min_max(arrs):
    vals = [a[np.isfinite(a)] for a in arrs if a is not None and np.isfinite(a).any()]
    if not vals:
        return None, None
    v = np.concatenate(vals)
    return float(v.min()), float(v.max())


# ----------------------------------------------------------------------------
# main signature chart
# ----------------------------------------------------------------------------
def draw_signature_chart(fig, *, labels, series, title, strip, sown_index=None,
                         fs=10.0, compact=False, bands=True):
    """Rebuild `fig` as: [main indices + VH twin axis] / [chlorophyll panel] / [colour strip].

    series: list of dicts  key, y (array), shown (bool), crop_mean (bool, optional), label
    Returns a context dict used by the inspector and the reveal animation.
    """
    n = len(labels)
    x = np.arange(n, dtype=float)
    fig.clf()
    fig.set_facecolor(BG)

    shown = [s for s in series if s["shown"] and np.isfinite(s["y"]).any()]
    has_ci = any(INDEX_DEFS[s["key"]]["axis"] == "ci" for s in shown)
    ratios = [12, 4.6, 1.5] if has_ci else [12, 1.5]
    grid = fig.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=0.07)
    ax1 = fig.add_subplot(grid[0])
    ax2 = ax1.twinx()
    axc = fig.add_subplot(grid[1], sharex=ax1) if has_ci else None
    ax_strip = fig.add_subplot(grid[-1], sharex=ax1)
    axes = {"main": ax1, "radar": ax2, "ci": axc, "strip": ax_strip}

    # ---- limits first (gradient fills need the floor) --------------------
    main_y = [s["y"] for s in shown if INDEX_DEFS[s["key"]]["axis"] == "main"]
    lo_v, hi_v = _finite_min_max(main_y)
    y_lo = min(-0.1, (lo_v - 0.06) if lo_v is not None else -0.1)
    y_hi = max(1.0, (hi_v + 0.06) if hi_v is not None else 1.0)
    radar_y = [s["y"] for s in shown if INDEX_DEFS[s["key"]]["axis"] == "radar"]
    r_lo, r_hi = -30.0, -8.0
    rl, rh = _finite_min_max(radar_y)
    if rl is not None:
        r_lo, r_hi = min(r_lo, rl - 1), max(r_hi, rh + 1)
    ci_y = [s["y"] for s in shown if INDEX_DEFS[s["key"]]["axis"] == "ci"]
    cl, ch = _finite_min_max(ci_y)
    c_lo, c_hi = (min(0.0, (cl or 0) - 0.2), max(3.0, (ch or 3) * 1.18)) if has_ci else (0, 1)

    for ax in [a for a in (ax1, axc) if a is not None]:
        _background(ax)
        ax.set_facecolor(PANEL)
    ax1.set_ylim(y_lo, y_hi)
    ax2.set_ylim(r_lo, r_hi)
    ax1.set_xlim(-0.5, n - 0.5)

    # ---- NDVI-style reference bands ---------------------------------------
    if bands and main_y:
        for a, b, col, name in ((max(y_lo, 0.0), 0.2, "#ef4444", "bare / sparse"),
                                (0.2, 0.5, "#eab308", "moderate"),
                                (0.5, y_hi, "#22c55e", "dense")):
            if b <= a:
                continue
            ax1.axhspan(a, b, color=col, alpha=0.055, zorder=1, lw=0)
            if not compact:
                ax1.text(n - 0.56, (a + min(b, 0.95)) / 2, name, color=col, alpha=0.55,
                         fontsize=fs - 3.5, ha="right", va="center", style="italic", zorder=3)

    late, anim = [], []                       # late: shown after the reveal; anim: revealed
    legend_lines, ctx_series = [], []
    peak_done = False
    for s in shown:
        d = INDEX_DEFS[s["key"]]
        ax = {"main": ax1, "radar": ax2, "ci": axc}[d["axis"]]
        crop = s.get("crop_mean", False)
        if crop:
            main, arts = glow_line(ax, x, s["y"], d["color"], lw=1.5, marker="", ls="--",
                                   label=s["label"], zorder=4, glow=False)
            main.set_alpha(0.8)
        else:
            main, arts = glow_line(ax, x, s["y"], d["color"], lw=2.5 if s["key"] in ("ndvi", "vh") else 1.9,
                                   marker=d["marker"], ms=6.5 if s["key"] in ("ndvi", "vh") else 5.0,
                                   label=s["label"], zorder=6)
            if d["axis"] in ("main", "ci") and (s["key"] == "ndvi" or (not peak_done and not any(
                    t["key"] == "ndvi" and not t.get("crop_mean") for t in shown))):
                floor = y_lo if d["axis"] == "main" else c_lo
                late += gradient_fill(ax, x, s["y"], d["color"], floor, top_alpha=0.40)
        anim += [(ax, a) for a in arts]
        legend_lines.append(main)
        ctx_series.append({"key": s["key"], "axis": d["axis"], "y": s["y"], "crop_mean": crop,
                           "label": s["label"], "color": d["color"]})

        # peak marker on the first non-crop primary series
        if not crop and not peak_done and d["axis"] == "main":
            pk = int(np.nanargmax(s["y"]))
            pv = float(s["y"][pk])
            star, = ax.plot([pk], [pv], marker="*", ms=17, color=GOLD, mec="#0b1220", mew=1.0,
                            ls="none", zorder=9)
            below = pv > y_lo + 0.82 * (y_hi - y_lo)
            note = ax.annotate(
                (f"PEAK {pv:.2f}" if compact else f"PEAK {pv:.2f}\n{labels[pk]}"), xy=(pk, pv), xytext=(0, -20 if below else 16),
                textcoords="offset points", ha="center", va="top" if below else "bottom",
                color=GOLD, fontsize=fs - 1.5, fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="#0b1220", ec=GOLD, alpha=0.9, lw=0.8))
            late += [star, note]
            peak_done = True

    # ---- sowing marker --------------------------------------------------
    if sown_index is not None and 0 <= sown_index < n:
        ax1.axvline(sown_index, color="#fcd34d", lw=1.4, ls="--", alpha=0.85, zorder=3)
        ax1.text(sown_index, y_lo + 0.02, " sown", color="#fcd34d", fontsize=fs - 2, zorder=3)

    # ---- axis decoration ------------------------------------------------
    ax1.set_title(title, color=TXT, fontsize=fs + 1, fontweight="bold", pad=8, linespacing=1.35)
    ax1.set_ylabel("Sentinel-2 index", color="#4ade80", fontsize=fs, fontweight="bold")
    ax2.set_ylabel("Sentinel-1 backscatter (dB)", color="#38bdf8", fontsize=fs, fontweight="bold")
    _style_axes(ax1, fs, "#4ade80")
    _style_axes(ax2, fs, "#38bdf8")
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.grid(True, linestyle="--", alpha=0.18, color=GRID)
    if axc is not None:
        axc.set_ylim(c_lo, c_hi)
        axc.set_ylabel("Chlorophyll\nindex", color="#e879f9", fontsize=fs - 0.5, fontweight="bold")
        _style_axes(axc, fs, "#e879f9")
        axc.tick_params(axis="x", labelbottom=False)
        axc.grid(True, linestyle="--", alpha=0.18, color=GRID)

    # ---- colour strip (primary optical series) ----------------------------
    strip_name, strip_vals = strip
    ax_strip.imshow(np.ma.masked_invalid(np.asarray(strip_vals, float))[None, :], aspect="auto",
                 cmap=VEG_CMAP, vmin=0, vmax=0.9, extent=(-0.5, n - 0.5, 0, 1),
                 interpolation="nearest")
    ax_strip.set_yticks([])
    ax_strip.set_ylabel(strip_name, color=MUTED, fontsize=fs - 3, rotation=0, ha="right", va="center")
    label_px = fs * (7.0 if compact else 2.6) * fig.dpi / 72.0      # room one date label needs
    step = max(1, int(np.ceil(n / max(2.0, fig.bbox.width * 0.85 / label_px))))
    ax_strip.set_xticks(x[::step])
    ax_strip.set_xticklabels(labels[::step], rotation=0 if compact else 35,
                          ha="center" if compact else "right", fontsize=fs - 1, color="#cbd5e1")
    for sp in ax_strip.spines.values():
        sp.set_color(EDGE)

    if legend_lines:
        leg = ax2.legend(legend_lines, [l.get_label() for l in legend_lines], loc="upper left",
                         facecolor="#0b1220", edgecolor=EDGE, labelcolor=TXT, fontsize=fs - 1.5,
                         framealpha=0.82, ncol=len(legend_lines) if compact else (3 if len(legend_lines) > 6 else (2 if len(legend_lines) > 3 else 1)),
                         borderpad=0.5, handlelength=1.8)
        leg.set_zorder(20)

    # ---- explicit margins (deterministic, works with twin axes) -----------
    pt = fig.dpi / 72.0
    w, h = max(1.0, fig.bbox.width), max(1.0, fig.bbox.height)
    left = min(0.2, fs * (5.4 if not compact else 4.6) * pt / w)
    right = 1.0 - min(0.22, fs * 6.3 * pt / w)
    top = 1.0 - min(0.32, ((fs + 1) * (1.55 if compact else 3.15) + 12) * pt / h)
    bottom = min(0.35, fs * (2.6 if compact else 4.6) * pt / h)
    fig.subplots_adjust(left=left, right=max(right, left + 0.3), top=max(top, 0.5), bottom=bottom)

    return {"x": x, "n": n, "axes": axes, "series": ctx_series, "anim": anim, "late": late}


# ----------------------------------------------------------------------------
# reveal animation (blitting, works on any Agg-based canvas)
# ----------------------------------------------------------------------------
def animate_reveal(canvas, items, late=(), schedule=None, frames=14, delay=24, alive=None,
                   on_frame=None, on_done=None):
    """Draw `items` [(ax, artist)] left -> right. `schedule(fn, ms)` is Tk's `after`."""
    fig = canvas.figure
    schedule = schedule or (lambda fn, ms: fn())

    def clip_to(ax, w):
        for a_ax, a in items:
            if a_ax is ax:
                a.set_clip_path(Rectangle((0, 0), w, 1, transform=ax.transAxes))

    axes = []
    for ax, a in items:
        a.set_animated(True)
        if ax not in axes:
            axes.append(ax)
    for ax in axes:
        clip_to(ax, 0.0)
    for a in late:
        a.set_visible(False)
    canvas.draw()
    try:
        bg = canvas.copy_from_bbox(fig.bbox)
    except Exception:
        bg = None

    def finish():
        for ax, a in items:
            a.set_animated(False)
            a.set_clip_path(ax.patch)
        for a in late:
            a.set_visible(True)
        canvas.draw_idle()
        if on_done:
            on_done()

    def step(i):
        if alive is not None and not alive():
            return
        if i > frames:
            finish()
            return
        t = i / frames
        w = 1.0 - (1.0 - t) ** 3                   # ease-out
        for ax in axes:
            clip_to(ax, w)
        if bg is None:
            canvas.draw_idle()
        else:
            canvas.restore_region(bg)
            for ax, a in items:
                ax.draw_artist(a)
            canvas.blit(fig.bbox)
        if on_frame:
            on_frame(i, w)
        schedule(lambda: step(i + 1), delay)

    step(0)


# ----------------------------------------------------------------------------
# analytics board
# ----------------------------------------------------------------------------
def _norm(v, d):
    return float(np.clip((v - d["vmin"]) / (d["vmax"] - d["vmin"]), 0, 1))


def pick_primary(mats, pos):
    for k in PRIMARY_ORDER:
        if k in mats and np.isfinite(mats[k][pos]).any():
            return k
    return None


def draw_analytics(fig, d, fs=9.0):
    """d: labels, mats{key:(rows,E)}, pos, view_pos, crop_pos, crop_name, oid."""
    labels, mats, pos = d["labels"], d["mats"], d["pos"]
    n = len(labels)
    fig.clf()
    fig.set_facecolor(BG)
    keys = [k for k in INDEX_DEFS if k in mats and np.isfinite(mats[k][pos]).any()]
    if not keys:
        fig.text(0.5, 0.5, "No index data for this record", color=MUTED, ha="center", fontsize=fs + 3)
        return {}
    prim = pick_primary(mats, pos) or keys[0]
    pdef = INDEX_DEFS[prim]

    gs = fig.add_gridspec(2, 3, height_ratios=[max(1.0, 0.33 * len(keys) + 0.4), 1.25],
                          hspace=0.55, wspace=0.42, left=0.085, right=0.975, top=0.90, bottom=0.10)
    fig.suptitle(f"ID {d['oid']}  \u00b7  {d['crop_name']}  \u00b7  analytics board",
                 color=TXT, fontsize=fs + 3, fontweight="bold", x=0.03, ha="left", y=0.975)

    # ---- 1. heat-map: every index x every fortnight (row-normalised) -------
    ax = fig.add_subplot(gs[0, :])
    M = np.vstack([mats[k][pos] for k in keys]).astype(float)
    Z = np.full_like(M, np.nan)
    for i in range(len(keys)):
        row = M[i]
        if np.isfinite(row).any():
            lo, hi = np.nanmin(row), np.nanmax(row)
            Z[i] = (row - lo) / (hi - lo) if hi - lo > 1e-9 else 0.5
    ax.imshow(np.ma.masked_invalid(Z), aspect="auto", cmap=HEAT_CMAP, vmin=0, vmax=1,
              interpolation="nearest")
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([INDEX_DEFS[k]["label"] for k in keys], color=TXT, fontsize=fs)
    step = max(1, int(np.ceil(n / 14.0)))
    ax.set_xticks(range(0, n, step))
    ax.set_xticklabels(labels[::step], rotation=30, ha="right", color="#cbd5e1", fontsize=fs - 1)
    ax.set_title("Index heat-map  (each row scaled low \u2192 high across the season)",
                 color=MUTED, fontsize=fs, loc="left")
    for sp in ax.spines.values():
        sp.set_color(EDGE)
    if n <= 16:
        for i, k in enumerate(keys):
            f = "{:.1f}" if INDEX_DEFS[k]["axis"] in ("ci", "radar") else "{:.2f}"
            for j in range(n):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f.format(M[i, j]), ha="center", va="center", fontsize=fs - 2.5,
                            color="#0b1220" if Z[i, j] > 0.62 else "#e2e8f0")
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(keys), 1), minor=True)
    ax.grid(which="minor", color=BG, lw=1.2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(length=0)

    # ---- 2. radar: peak of each optical index, parcel vs crop --------------
    opt = [k for k in keys if INDEX_DEFS[k]["axis"] in ("main", "ci")]
    crop_pos = np.asarray(d["crop_pos"], dtype=int)
    cur_pk = {k: float(np.nanmax(mats[k][pos])) for k in opt}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        crop_pk = ({k: float(np.nanmean(np.nanmax(mats[k][crop_pos], axis=1))) for k in opt}
                   if crop_pos.size else {})
    if len(opt) >= 3:
        axr = fig.add_subplot(gs[1, 0], projection="polar")
        ang = np.linspace(0, 2 * np.pi, len(opt), endpoint=False)
        angc = np.concatenate([ang, ang[:1]])
        cur = np.array([_norm(cur_pk[k], INDEX_DEFS[k]) for k in opt])
        axr.set_facecolor(PANEL)
        if crop_pk:
            cm = np.array([_norm(crop_pk[k], INDEX_DEFS[k]) if np.isfinite(crop_pk[k]) else 0.0
                           for k in opt])
            axr.plot(angc, np.r_[cm, cm[:1]], color="#94a3b8", lw=1.4, ls="--", label=f"{d['crop_name']} mean")
            axr.fill(angc, np.r_[cm, cm[:1]], color="#94a3b8", alpha=0.10)
        axr.plot(angc, np.r_[cur, cur[:1]], color="#22c55e", lw=2.4, label="This parcel",
                 path_effects=[pe.Stroke(linewidth=7, foreground="#22c55e", alpha=0.22), pe.Normal()])
        axr.fill(angc, np.r_[cur, cur[:1]], color="#22c55e", alpha=0.25)
        axr.set_xticks(ang)
        axr.set_xticklabels([INDEX_DEFS[k]["label"] for k in opt], color=TXT, fontsize=fs - 1)
        axr.set_yticks([0.25, 0.5, 0.75, 1.0])
        axr.set_yticklabels([])
        axr.set_ylim(0, 1)
        axr.grid(color=GRID, alpha=0.25)
        axr.spines["polar"].set_color(EDGE)
        axr.set_title("Peak profile (scaled)", color=MUTED, fontsize=fs, pad=14)
        axr.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False,
                   labelcolor=TXT, fontsize=fs - 1.5)
    else:
        axr = fig.add_subplot(gs[1, 0])
        axr.set_facecolor(PANEL)
        axr.barh([INDEX_DEFS[k]["label"] for k in opt], [cur_pk[k] for k in opt],
                 color=[INDEX_DEFS[k]["color"] for k in opt])
        axr.set_title("Peak values", color=MUTED, fontsize=fs)
        _style_axes(axr, fs)

    # ---- 3. distribution of the primary index across the filtered parcels --
    axh = fig.add_subplot(gs[1, 1])
    axh.set_facecolor(PANEL)
    view_pos = np.asarray(d["view_pos"], dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pk_all = np.nanmax(mats[prim][view_pos], axis=1) if view_pos.size else np.array([])
    pk_all = pk_all[np.isfinite(pk_all)]
    cur_v = float(np.nanmax(mats[prim][pos]))
    if pk_all.size >= 2:
        cnt, edges = np.histogram(pk_all, bins=min(24, max(6, int(np.sqrt(pk_all.size)))))
        mid = (edges[:-1] + edges[1:]) / 2
        cols = [VEG_CMAP(_norm(m, pdef)) for m in mid]
        axh.bar(mid, cnt, width=(edges[1] - edges[0]) * 0.9, color=cols, edgecolor="none")
        axh.axvline(cur_v, color=GOLD, lw=2, path_effects=[pe.Stroke(linewidth=6, foreground=GOLD, alpha=0.25),
                                                            pe.Normal()])
        pr = percentile_rank(pk_all, cur_v)
        axh.text(0.97, 0.95, f"this parcel {cur_v:.2f}\ntop {100 - pr:.0f}% of {pk_all.size:,}",
                 transform=axh.transAxes, ha="right", va="top", color=GOLD, fontsize=fs - 1,
                 fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#0b1220", ec=GOLD, alpha=0.9))
    else:
        axh.text(0.5, 0.5, "not enough parcels", color=MUTED, ha="center", transform=axh.transAxes)
    axh.set_title(f"Peak {pdef['label']} \u2013 filtered parcels", color=MUTED, fontsize=fs)
    axh.set_xlabel(pdef["label"], color=MUTED, fontsize=fs - 1)
    axh.set_ylabel("parcels", color=MUTED, fontsize=fs - 1)
    axh.grid(True, axis="y", linestyle="--", alpha=0.18, color=GRID)
    _style_axes(axh, fs)

    # ---- 4. crop envelope (25-75 %) with this parcel on top ---------------
    axc = fig.add_subplot(gs[1, 2])
    axc.set_facecolor(PANEL)
    x = np.arange(n)
    if crop_pos.size >= 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sub = mats[prim][crop_pos]
            q25, q50, q75 = (np.nanpercentile(sub, q, axis=0) for q in (25, 50, 75))
        axc.fill_between(x, q25, q75, color="#38bdf8", alpha=0.18, lw=0, label="crop 25\u201375 %")
        axc.plot(x, q50, color="#7dd3fc", lw=1.4, ls="--", label="crop median")
    glow_line(axc, x, mats[prim][pos].astype(float), pdef["color"], lw=2.2, ms=5, label="This parcel",
              zorder=6)
    axc.set_xticks(x[::max(1, int(np.ceil(n / 7)))])
    axc.set_xticklabels(labels[::max(1, int(np.ceil(n / 7)))], rotation=40, ha="right",
                        color="#cbd5e1", fontsize=fs - 2)
    axc.set_title(f"{pdef['label']} vs {d['crop_name']} envelope", color=MUTED, fontsize=fs)
    axc.grid(True, linestyle="--", alpha=0.18, color=GRID)
    axc.legend(loc="best", frameon=True, facecolor="#0b1220", edgecolor=EDGE, labelcolor=TXT,
               fontsize=fs - 2, framealpha=0.8)
    _style_axes(axc, fs)
    return {"primary": prim}


finite_runs = _runs
