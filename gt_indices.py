"""Index registry + column detection (no GUI imports, fully testable).

Every spectral / radar series the dashboard knows about is declared once in INDEX_DEFS.
Column names follow the extractor:  NDVI -> May2026_01FN   others -> GNDVI_May2026_01FN
"""
import calendar
import re
from collections import OrderedDict

MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_IDX = {m.lower(): i + 1 for i, m in enumerate(MONTH_ABBR)}

# axis: "main"  -> ratio indices, roughly -0.2 .. 1
#       "ci"    -> chlorophyll indices (open-ended ratios, 0 .. ~10)
#       "radar" -> Sentinel-1 backscatter in dB
INDEX_DEFS = OrderedDict([
    ("ndvi",  dict(label="NDVI",  prefix=None,     color="#22c55e", axis="main", marker="o",
                   vmin=0.0, vmax=0.9,  desc="Greenness / biomass")),
    ("gndvi", dict(label="GNDVI", prefix="GNDVI_", color="#a3e635", axis="main", marker="D",
                   vmin=0.0, vmax=0.8,  desc="Green NDVI: chlorophyll / nitrogen")),
    ("ndre",  dict(label="NDRE",  prefix="NDRE_",  color="#f97316", axis="main", marker="^",
                   vmin=0.0, vmax=0.6,  desc="Red-edge NDVI: canopy chlorophyll")),
    ("evi",   dict(label="EVI",   prefix="EVI_",   color="#a78bfa", axis="main", marker=".",
                   vmin=0.0, vmax=0.8,  desc="Dense canopy")),
    ("savi",  dict(label="SAVI",  prefix="SAVI_",  color="#facc15", axis="main", marker=".",
                   vmin=0.0, vmax=0.8,  desc="Soil-adjusted greenness")),
    ("ndwi",  dict(label="NDWI",  prefix="NDWI_",  color="#2dd4bf", axis="main", marker=".",
                   vmin=-0.5, vmax=0.5, desc="Surface water")),
    ("lswi",  dict(label="LSWI",  prefix="LSWI_",  color="#fb7185", axis="main", marker=".",
                   vmin=-0.3, vmax=0.6, desc="Leaf / soil moisture")),
    ("cire",  dict(label="CI-RedEdge", prefix="CIRE_", color="#d946ef", axis="ci", marker="v",
                   vmin=0.0, vmax=6.0,  desc="Chlorophyll index (red-edge)")),
    ("cig",   dict(label="CI-Green",   prefix="CIG_",  color="#f0abfc", axis="ci", marker="s",
                   vmin=0.0, vmax=8.0,  desc="Chlorophyll index (green)")),
    ("vh",    dict(label="VH (dB)", prefix="VH_",    color="#38bdf8", axis="radar", marker="s",
                   vmin=-30.0, vmax=-8.0, desc="Sentinel-1 VH backscatter")),
    ("vv",    dict(label="VV (dB)", prefix="VV_",    color="#f472b6", axis="radar", marker="s",
                   vmin=-25.0, vmax=0.0,  desc="Sentinel-1 VV backscatter")),
])

OPTICAL_KEYS = [k for k, d in INDEX_DEFS.items() if d["axis"] in ("main", "ci")]
PREFIXES = [d["prefix"] for d in INDEX_DEFS.values() if d["prefix"]]
EPOCH_RE = re.compile(r"^(" + "|".join(re.escape(p) for p in PREFIXES) +
                      r")?([A-Za-z]{3})(\d{4})_0?([12])FN$")

# everything except NDVI / VH, which the dashboard handles as its two primary series
EXTRA_SERIES = {k: (d["label"], d["color"]) for k, d in INDEX_DEFS.items() if k not in ("ndvi", "vh")}
# optical fall-back order for the colour strip / KPI cards when NDVI is empty
PRIMARY_ORDER = ["ndvi", "gndvi", "ndre", "evi", "savi", "lswi", "ndwi"]


def detect_epochs(columns):
    """Find every fortnight epoch by column NAME and return them sorted by date."""
    found = {}
    for c in columns:
        m = EPOCH_RE.match(str(c).strip())
        if not m:
            continue
        prefix, mon, yr, fn = m.groups()
        mi = MONTH_IDX.get(mon.lower())
        if not mi:
            continue
        key = (int(yr), mi, int(fn))
        e = found.setdefault(key, {"key": key, **{k: None for k in INDEX_DEFS}})
        e[prefix[:-1].lower() if prefix else "ndvi"] = str(c).strip()

    epochs = []
    for key in sorted(found):
        y, m, f = key
        last_day = calendar.monthrange(y, m)[1]
        e = found[key]
        e["label"] = f"{MONTH_ABBR[m - 1]} {y} FN{f}"
        e["short"] = f"{MONTH_ABBR[m - 1]}{str(y)[2:]} 0{f}FN"
        e["span"] = f"{1 if f == 1 else 16}\u2013{15 if f == 1 else last_day} {MONTH_ABBR[m - 1]}"
        epochs.append(e)
    return epochs


# ----------------------------------------------------------------------------
# Interpretation helpers
# ----------------------------------------------------------------------------
def health_class(ndvi_peak):
    """(label, colour) for a parcel from its peak NDVI-like value."""
    if ndvi_peak is None or ndvi_peak != ndvi_peak:
        return "NO DATA", "#64748b"
    if ndvi_peak >= 0.70:
        return "VIGOROUS", "#22c55e"
    if ndvi_peak >= 0.50:
        return "HEALTHY", "#84cc16"
    if ndvi_peak >= 0.30:
        return "MODERATE", "#eab308"
    return "WEAK / SPARSE", "#ef4444"


def percentile_rank(values, v):
    """Share (0-100) of finite `values` that are <= v."""
    import numpy as np
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0 or v is None or v != v:
        return float("nan")
    return 100.0 * float((a <= v).sum()) / a.size


def lerp_hex(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))
