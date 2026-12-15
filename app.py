"""GeoGT Spectral & Backscatter QA Explorer - web version (Streamlit)."""
import hashlib
import hmac
import io
import json
import math
import re
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.figure import Figure
from PIL import Image, ImageOps

from gt_indices import INDEX_DEFS, MONTH_ABBR, detect_epochs, health_class
from gt_visuals import draw_analytics, draw_signature_chart

st.set_page_config(page_title="GeoGT Spectral Explorer", page_icon="🛰", layout="wide")
DATA_DIR = Path(__file__).parent / "data"

ROLE_LABELS = {
    "id": "Record ID", "crop": "Crop name", "district": "District", "sowing": "Sowing date",
    "photo": "Photo URL", "remark": "Remark (saved)", "lat": "Latitude column",
    "lon": "Longitude column", "user_loc": "User location (JSON)", "img_loc": "Image locations (JSON)",
}
ROLE_CANDIDATES = {
    "id": ["OBJECTID_1", "OBJECTID", "FID", "id_1", "id"],
    "crop": ["CropName", "crop_name", "Crop", "crop"],
    "district": ["district_n", "District", "district_name", "district"],
    "sowing": ["date_of_so", "sowing_date", "date_of_sowing", "sowing"],
    "photo": ["crop_photo", "photo", "photo_url", "image_url"],
    "remark": ["remark1", "Remarks", "Remark", "remark"],
    "lat": ["latitude", "lat", "Latitude", "LAT", "y"],
    "lon": ["longitude", "lon", "lng", "Longitude", "LON", "x"],
    "user_loc": ["user_locat", "user_location"],
    "img_loc": ["img_locati", "img_location", "image_location"],
}
SORT_OPTIONS = {
    "Default order": None,
    "Peak NDVI": ("ndvi", "max"), "Mean NDVI": ("ndvi", "mean"), "Min NDVI": ("ndvi", "min"),
    "Peak GNDVI": ("gndvi", "max"), "Mean GNDVI": ("gndvi", "mean"),
    "Peak NDRE": ("ndre", "max"), "Mean NDRE": ("ndre", "mean"),
    "Peak CI-RedEdge": ("cire", "max"), "Mean CI-RedEdge": ("cire", "mean"),
    "Peak CI-Green": ("cig", "max"), "Mean CI-Green": ("cig", "mean"),
    "Peak VH": ("vh", "max"), "Mean VH": ("vh", "mean"), "Min VH": ("vh", "min"),
    "Sowing date": ("sow", None),
}
DEFAULT_SHOWN = ["ndvi", "vh", "gndvi", "ndre", "cire", "evi"]


# ======================================================================
# LOGIN
# ======================================================================
def _secrets():
    try:
        return str(st.secrets["salt"]), dict(st.secrets["users"])
    except Exception:
        return None, None


def require_login():
    if st.session_state.get("auth"):
        return
    salt, users = _secrets()
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown("## 🛰 GeoGT Spectral QA")
        st.caption("Crop signature explorer · please sign in")
        if not users:
            st.error("Login is not configured yet. Add `salt` and `[users]` in the app Secrets "
                     "(see DEPLOY.md, step 4).")
            st.stop()
        locked = st.session_state.get("fails", 0) >= 5
        with st.form("login"):
            user = st.text_input("User ID")
            pw = st.text_input("Password", type="password")
            go = st.form_submit_button("Sign in", use_container_width=True, disabled=locked)
        if locked:
            st.error("Too many wrong attempts. Reload the page to try again.")
        if go:
            want = users.get(user.strip())
            have = hashlib.sha256((salt + pw).encode("utf-8")).hexdigest()
            if want and hmac.compare_digest(str(want), have):
                st.session_state.update(auth=True, user=user.strip(), fails=0)
                st.rerun()
            st.session_state["fails"] = st.session_state.get("fails", 0) + 1
            time.sleep(1.0)
            st.error("Wrong user ID or password.")
    st.stop()


# ======================================================================
# DATA HELPERS
# ======================================================================
def auto_detect_roles(columns):
    lower = {}
    for c in columns:
        lower.setdefault(str(c).lower(), str(c))
    return {r: next((lower[x.lower()] for x in c if x.lower() in lower), None)
            for r, c in ROLE_CANDIDATES.items()}


def _to_float(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _valid_latlon(lat, lon):
    return (lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180
            and not (lat == 0 and lon == 0))


def _points_from_json(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return []
    obj = v
    if isinstance(v, str):
        if not v.strip():
            return []
        try:
            obj = json.loads(v)
        except Exception:
            return []
    if isinstance(obj, dict):
        obj = [obj]
    pts = []
    if isinstance(obj, list):
        for d in obj:
            if isinstance(d, dict):
                lat = _to_float(d.get("latitude", d.get("lat")))
                lon = _to_float(d.get("longitude", d.get("lng", d.get("lon"))))
                if _valid_latlon(lat, lon):
                    pts.append((lat, lon))
    return pts


def parse_location(row, roles):
    lc, oc = roles.get("lat"), roles.get("lon")
    if lc and oc and lc in row.index and oc in row.index:
        la, lo = _to_float(row[lc]), _to_float(row[oc])
        if _valid_latlon(la, lo):
            return la, lo, f"{lc}/{oc}"
    uc = roles.get("user_loc")
    if uc and uc in row.index:
        p = _points_from_json(row[uc])
        if p:
            return p[0][0], p[0][1], uc
    ic = roles.get("img_loc")
    if ic and ic in row.index:
        p = _points_from_json(row[ic])
        if p:
            return (sum(q[0] for q in p) / len(p), sum(q[1] for q in p) / len(p), f"{ic} (centroid)")
    return None


def _norm_key(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    try:
        f = float(v)
        if math.isfinite(f) and f == int(f):
            return str(int(f))
    except (TypeError, ValueError, OverflowError):
        pass
    return str(v).strip() or None


def key_set(series):
    return {k for k in (_norm_key(v) for v in series.tolist()) if k is not None}


# ---- location files (GeoJSON / zipped shapefile / CSV / Excel) -> __lat __lon __geom ----
def _ring_centroid(ring):
    a = np.asarray(ring, float)[:, :2]
    if len(a) < 3:
        return float(a[:, 0].mean()), float(a[:, 1].mean())
    x, y = a[:, 0], a[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    ar = cr.sum() / 2.0
    if abs(ar) < 1e-18:
        return float(x.mean()), float(y.mean())
    return float(((x + x1) * cr).sum() / (6 * ar)), float(((y + y1) * cr).sum() / (6 * ar))


def _geo_xy(g):
    if not isinstance(g, dict):
        return None
    t, c = g.get("type"), g.get("coordinates")
    try:
        if t == "Point":
            return float(c[0]), float(c[1])
        if t in ("MultiPoint", "LineString"):
            a = np.asarray(c, float)
            return float(a[:, 0].mean()), float(a[:, 1].mean())
        if t == "Polygon":
            return _ring_centroid(c[0])
        if t == "MultiPolygon":
            return _ring_centroid(max((p[0] for p in c), key=len))
    except Exception:
        return None
    return None


def _xform(c, fn):
    if c is None or len(c) == 0:
        return c
    if isinstance(c[0], (int, float)):
        x, y = (fn(np.array([c[0]]), np.array([c[1]])) if fn else ([c[0]], [c[1]]))
        return [round(float(np.ravel(x)[0]), 7), round(float(np.ravel(y)[0]), 7)]
    if isinstance(c[0], (list, tuple)) and c[0] and isinstance(c[0][0], (int, float)):
        a = np.asarray(c, float)[:, :2]
        x, y = fn(a[:, 0], a[:, 1]) if fn else (a[:, 0], a[:, 1])
        return [[round(float(i), 7), round(float(j), 7)] for i, j in zip(x, y)]
    return [_xform(s, fn) for s in c]


def _clean_geom(g, fn=None):
    try:
        if isinstance(g, dict) and g.get("coordinates"):
            return {"type": g["type"], "coordinates": _xform(g["coordinates"], fn)}
    except Exception:
        pass
    return None


def _wgs84_fn(prj_text):
    if not prj_text:
        return None
    try:
        from pyproj import CRS, Transformer
        crs = CRS.from_wkt(prj_text)
        if crs.is_geographic:
            return None
        tr = Transformer.from_crs(crs, 4326, always_xy=True)
        return lambda x, y: tr.transform(x, y)
    except Exception:
        return None


def _latlon_table(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    roles = auto_detect_roles(df.columns)
    ll = [parse_location(df.iloc[i], roles) for i in range(len(df))]
    df["__lat"] = [p[0] if p else np.nan for p in ll]
    df["__lon"] = [p[1] if p else np.nan for p in ll]
    df["__geom"] = None
    return df


def read_location_file(name, data):
    ext = Path(name).suffix.lower()
    if ext in (".geojson", ".json"):
        js = json.loads(data.decode("utf-8", errors="replace"))
        feats = js.get("features") if isinstance(js, dict) and js.get("type") == "FeatureCollection" else None
        if feats is None:
            raise ValueError("Only GeoJSON FeatureCollection files are supported here.")
        rows, xs, ys, gs = [], [], [], []
        for f in feats:
            xy = _geo_xy(f.get("geometry"))
            rows.append(dict(f.get("properties") or {}))
            xs.append(xy[0] if xy else np.nan)
            ys.append(xy[1] if xy else np.nan)
            gs.append(_clean_geom(f.get("geometry")))
        df = pd.DataFrame(rows)
        df["__lon"], df["__lat"], df["__geom"] = xs, ys, gs
    elif ext == ".zip":
        import shapefile
        z = zipfile.ZipFile(io.BytesIO(data))
        names = {Path(n).suffix.lower(): n for n in z.namelist()}
        if ".shp" not in names or ".dbf" not in names:
            raise ValueError("The zip must contain the .shp and .dbf (and ideally .prj) files.")
        rd = shapefile.Reader(shp=io.BytesIO(z.read(names[".shp"])), dbf=io.BytesIO(z.read(names[".dbf"])),
                              encoding="utf-8", encodingErrors="replace")
        fn = _wgs84_fn(z.read(names[".prj"]).decode("utf-8", "ignore") if ".prj" in names else None)
        cols = [f[0] for f in rd.fields[1:]]
        df = pd.DataFrame([list(r) for r in rd.records()], columns=cols)
        xs, ys, gs = [], [], []
        for shp in rd.shapes():
            g = _clean_geom(shp.__geo_interface__, fn) if shp.points else None
            xy = _geo_xy(g)
            xs.append(xy[0] if xy else np.nan)
            ys.append(xy[1] if xy else np.nan)
            gs.append(g)
        df["__lon"], df["__lat"], df["__geom"] = xs, ys, gs
    elif ext in (".csv", ".xlsx", ".xls"):
        t = pd.read_csv(io.BytesIO(data)) if ext == ".csv" else pd.read_excel(io.BytesIO(data))
        df = _latlon_table(t)
    else:
        raise ValueError("Use .geojson, a zipped shapefile (.zip), .csv or .xlsx")
    df.columns = [str(c).strip() for c in df.columns]
    ok = np.isfinite(df["__lat"].astype(float)) & np.isfinite(df["__lon"].astype(float))
    df = df[ok].reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid coordinates found in this file.")
    return df


def suggest_join(geo, raw, id_col):
    gcols = [c for c in geo.columns if c not in ("__lat", "__lon", "__geom")]
    best = (0, None, None)
    ecols = [id_col] + [c for c in raw.columns if c != id_col and c in gcols] if id_col else list(raw.columns)
    for g in gcols:
        gk = key_set(geo[g])
        if len(gk) < 2:
            continue
        for e in ecols:
            n = len(gk & key_set(raw[e]))
            if n > best[0]:
                best = (n, g, e)
    return best[1], best[2], best[0]


# ======================================================================
# MODEL (built once per file / sheet / mapping)
# ======================================================================
def build_model(raw, roles):
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.reset_index(drop=True)

    def col(name):
        s = raw[name]
        return s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s

    epochs = detect_epochs(raw.columns)
    if not epochs:
        raise ValueError("No fortnight columns found. Expected names like 'May2026_01FN' (NDVI) "
                         "and 'VH_May2026_01FN' (VH).")
    n, E = len(raw), len(epochs)
    mats = {}
    for k in INDEX_DEFS:
        if any(e[k] for e in epochs):
            m = np.full((n, E), np.nan)
            for j, e in enumerate(epochs):
                if e[k]:
                    m[:, j] = pd.to_numeric(col(e[k]), errors="coerce").to_numpy(float)
            if np.isfinite(m).any():
                mats[k] = m
    if not mats:
        raise ValueError("The fortnight columns contain no numbers.")

    d = pd.DataFrame(index=raw.index)
    idc = roles.get("id")
    d["id"] = pd.to_numeric(col(idc), errors="coerce") if idc and idc in raw.columns \
        else np.arange(1, n + 1, dtype=float)
    for key, role in (("crop", "crop"), ("district", "district")):
        c = roles.get(role)
        d[key] = col(c).fillna("Unknown").astype(str) if c and c in raw.columns else "Unknown"
    sc = roles.get("sowing")
    if sc and sc in raw.columns:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d["sow"] = pd.to_datetime(col(sc), errors="coerce")
    else:
        d["sow"] = pd.NaT
    rc = roles.get("remark")
    remark_col = rc if rc and rc in raw.columns else "remark1"
    d["remark"] = col(rc).fillna("").astype(str).str.strip() if rc and rc in raw.columns else ""
    d = d[d["id"].notna()].copy()
    d["id"] = d["id"].astype(np.int64)
    return dict(raw=raw, roles=roles, epochs=epochs, mats=mats, df=d, remark_col=remark_col)


def kharif_range(epochs):
    last = epochs[-1]["key"][0]
    for i, e in enumerate(epochs):
        if e["key"] == (last, 5, 1):
            return i, len(epochs) - 1
    return 0, len(epochs) - 1


@st.cache_data(show_spinner=False, max_entries=4)
def sheet_names(token, _data):
    return pd.ExcelFile(io.BytesIO(_data)).sheet_names


@st.cache_data(show_spinner="Reading workbook ...", max_entries=3)
def read_sheet(token, sheet, _data):
    return pd.read_excel(io.BytesIO(_data), sheet_name=sheet)


@st.cache_data(show_spinner=False, max_entries=300, ttl=3600)
def fetch_photo(url):
    r = requests.get(url, timeout=12)
    r.raise_for_status()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert("RGB")
    img.thumbnail((1600, 1600))
    return img


# ======================================================================
# STATE CALLBACKS
# ======================================================================
def cb_step(d):
    view = st.session_state.get("_view_ids") or []
    if not view:
        return
    cur = st.session_state.get("sel_id")
    i = view.index(cur) if cur in view else 0
    st.session_state["sel_id"] = view[(i + d) % len(view)]


def cb_search():
    q = st.session_state.get("q_id", "").strip()
    m = st.session_state.get("_model")
    if not q.lstrip("-").isdigit() or m is None:
        st.session_state["_msg"] = "Please enter a numeric ID."
        return
    target = int(q)
    if target not in set(m["df"]["id"].tolist()):
        st.session_state["_msg"] = f"ID {q} was not found."
        return
    for k, v in (("f_crop", "All Crops"), ("f_dist", "All Districts"), ("f_rem", "All Records")):
        if target not in (st.session_state.get("_view_ids") or []):
            st.session_state[k] = v
    st.session_state["_goto"] = target
    st.session_state["q_id"] = ""


def cb_range(lo, hi):
    st.session_state["r_from"], st.session_state["r_to"] = lo, hi


# ======================================================================
# APP
# ======================================================================
require_login()

components.html("""
<script>
const d = window.parent.document;
if (!d._geogtKeys) {
  d._geogtKeys = true;
  d.addEventListener('keydown', e => {
    const t = e.target;
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName) || t.isContentEditable) return;
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    const key = e.key === 'ArrowLeft' ? 'Prev' : 'Next';
    for (const b of d.querySelectorAll('button'))
      if (b.innerText.includes(key) && b.innerText.includes('(')) { b.click(); e.preventDefault(); break; }
  });
}
</script>""", height=0)

# ---------------- sidebar: data ----------------
sb = st.sidebar
sb.markdown("### 🛰 GeoGT Spectral QA")
sb.caption(f"Signed in as **{st.session_state.get('user')}**")
if sb.button("Sign out", use_container_width=True):
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()

with sb.expander("📂 Data", expanded="_model" not in st.session_state):
    up = st.file_uploader("Upload GT Excel (.xlsx)", type=["xlsx"])
    stored = sorted(p.name for p in DATA_DIR.glob("*.xlsx"))
    pick = st.selectbox("…or a file kept with the app", ["-"] + stored) if stored else "-"

data_bytes, data_name = None, None
if up is not None:
    data_bytes, data_name = up.getvalue(), up.name
elif pick != "-":
    data_bytes, data_name = (DATA_DIR / pick).read_bytes(), pick
if data_bytes is None:
    st.title("GeoGT Spectral & Backscatter QA Explorer")
    st.info("Open **📂 Data** in the sidebar and upload the GT Excel workbook to begin.")
    st.stop()

token = f"{data_name}:{len(data_bytes)}:{hashlib.md5(data_bytes[:200000]).hexdigest()}"
sheets = sheet_names(token, data_bytes)
sheet = sb.selectbox("Sheet", sheets, key="sheet") if len(sheets) > 1 else sheets[0]
raw0 = read_sheet(token, sheet, data_bytes)
raw0.columns = [str(c).strip() for c in raw0.columns]

with sb.expander("🧭 Column mapping"):
    auto = auto_detect_roles(raw0.columns)
    opts = ["(none)"] + list(raw0.columns)
    roles = {}
    for r, lab in ROLE_LABELS.items():
        cur = st.session_state.get(f"map_{token}_{sheet}_{r}", auto[r] or "(none)")
        roles[r] = st.selectbox(lab, opts, index=opts.index(cur) if cur in opts else 0,
                                key=f"map_{token}_{sheet}_{r}")
        roles[r] = None if roles[r] == "(none)" else roles[r]

mkey = (token, sheet, tuple(sorted((k, str(v)) for k, v in roles.items())))
if st.session_state.get("_mkey") != mkey:
    try:
        st.session_state["_model"] = build_model(raw0, roles)
    except Exception as exc:
        st.error(str(exc))
        st.stop()
    m0 = st.session_state["_model"]
    st.session_state.update(
        _mkey=mkey, remarks=m0["df"]["remark"].copy(), orig_remarks=m0["df"]["remark"].copy(),
        ext_loc={}, ext_geom={}, f_crop="All Crops", f_dist="All Districts", f_rem="All Records",
        r_from=m0["epochs"][kharif_range(m0["epochs"])[0]]["label"],
        r_to=m0["epochs"][kharif_range(m0["epochs"])[1]]["label"], sel_id=int(m0["df"]["id"].iloc[0]),
        xlsx_ready=None)
M = st.session_state["_model"]
raw, df, epochs, mats, roles = M["raw"], M["df"], M["epochs"], M["mats"], M["roles"]
labels = [e["label"] for e in epochs]
df = df.assign(remark=st.session_state["remarks"])

# ---------------- sidebar: filters / sort / range ----------------
with sb.expander("🔎 Filter parcels", expanded=True):
    crops = ["All Crops"] + sorted(df["crop"].unique().tolist())
    dists = ["All Districts"] + sorted(df["district"].unique().tolist())
    st.selectbox("Crop", crops, key="f_crop")
    st.selectbox("District", dists, key="f_dist")
    st.selectbox("Remark status", ["All Records", "Final Marked Only", "Unmarked Only"], key="f_rem")

with sb.expander("↕ Sort & fortnight range", expanded=True):
    avail = {k: v for k, v in SORT_OPTIONS.items() if v is None or v[0] == "sow" or v[0] in mats}
    sort_name = st.selectbox("Sort parcels by (inside range)", list(avail), key="sort")
    desc = st.radio("Direction", ["High → Low", "Low → High"], horizontal=True, key="sdir") == "High → Low"
    if st.session_state.get("r_from") not in labels:
        st.session_state["r_from"], st.session_state["r_to"] = labels[0], labels[-1]
    st.selectbox("From fortnight", labels, key="r_from")
    st.selectbox("To fortnight", labels, key="r_to")
    b1, b2 = st.columns(2)
    k_lo, k_hi = kharif_range(epochs)
    b1.button("May → Nov", use_container_width=True, on_click=cb_range, args=(labels[k_lo], labels[k_hi]))
    b2.button("All epochs", use_container_width=True, on_click=cb_range, args=(labels[0], labels[-1]))
a_, b_ = labels.index(st.session_state["r_from"]), labels.index(st.session_state["r_to"])
lo, hi = min(a_, b_), max(a_, b_)
eps = epochs[lo:hi + 1]

# ---------------- view (filter + sort) ----------------
sub = df
if st.session_state["f_crop"] != "All Crops":
    sub = sub[sub["crop"] == st.session_state["f_crop"]]
if st.session_state["f_dist"] != "All Districts":
    sub = sub[sub["district"] == st.session_state["f_dist"]]
if st.session_state["f_rem"] == "Final Marked Only":
    sub = sub[sub["remark"].str.strip() != ""]
elif st.session_state["f_rem"] == "Unmarked Only":
    sub = sub[sub["remark"].str.strip() == ""]
vpos = sub.index.to_numpy(dtype=int)


def metric_values(pos, name):
    kind = SORT_OPTIONS.get(name)
    if kind is None:
        return None
    pos = np.asarray(pos, dtype=int)
    what, fn = kind
    if what == "sow":
        return (df.loc[pos, "sow"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {"max": np.nanmax, "min": np.nanmin, "mean": np.nanmean}[fn](mats[what][pos, lo:hi + 1], axis=1)


if len(vpos):
    vals = metric_values(vpos, sort_name)
    if vals is not None:
        key = np.where(np.isnan(vals), np.inf, -vals if desc else vals)
        vpos = vpos[np.argsort(key, kind="stable")]
view_ids = df.loc[vpos, "id"].tolist()
st.session_state["_view_ids"] = view_ids

if not view_ids:
    st.title("GeoGT Spectral & Backscatter QA Explorer")
    st.warning("No records match the current filters.")
    st.stop()

goto = st.session_state.pop("_goto", None)
if goto is not None and goto in view_ids:
    st.session_state["sel_id"] = goto
if st.session_state.get("sel_id") not in view_ids:
    st.session_state["sel_id"] = view_ids[0]

# ---------------- sidebar: record picker ----------------
with sb.expander("🆔 Select record", expanded=True):
    st.text_input(f"Go to {roles.get('id') or 'row'} …", key="q_id", on_change=cb_search,
                  placeholder="type an ID and press Enter")
    if st.session_state.get("_msg"):
        st.warning(st.session_state.pop("_msg"))
    st.selectbox("Record", view_ids, key="sel_id")
    c1, c2 = st.columns(2)
    c1.button("◀ Prev  (←)", use_container_width=True, on_click=cb_step, args=(-1,))
    c2.button("Next ▶  (→)", use_container_width=True, on_click=cb_step, args=(1,))
    st.caption("Tip: press the **← / →** keys on your keyboard to move between records.")

# ---------------- sidebar: chart options / layout ----------------
with sb.expander("📈 Chart options & layout"):
    label_of = {k: INDEX_DEFS[k]["label"] for k in mats}
    shown_keys = st.multiselect("Series to show", list(mats), default=[k for k in DEFAULT_SHOWN if k in mats],
                                format_func=lambda k: label_of[k])
    crop_mean = st.checkbox("Overlay crop mean signature", False)
    chart_h = st.slider("Chart height", 3.5, 9.0, 5.2, 0.1)
    font_sz = st.slider("Chart text size", 7, 16, 10)
    photo_w = st.slider("Chart ↔ photo width", 0.3, 0.85, 0.62, 0.01,
                        help="Share of the width used by the chart.")
    show_cards = st.checkbox("Show NDVI / VH cards", True)
    show_kpis = st.checkbox("Show top numbers", True)
    show_photo = st.checkbox("Show photo", True)

# ---------------- current record ----------------
sel = st.session_state["sel_id"]
pos = int(df.index[df["id"] == sel][0])
meta, rrow = df.loc[pos], raw.iloc[pos]
idx_now = view_ids.index(sel)
remark_now = str(meta["remark"]).strip()
sow_txt = "N/A"
sc = roles.get("sowing")
if sc and sc in rrow.index and pd.notna(rrow[sc]):
    sow_txt = str(rrow[sc])[:10]
idname = roles.get("id") or "Row"


def primary(p):
    for k in ["ndvi", "gndvi", "ndre", "evi", "savi", "lswi", "ndwi"]:
        if k in mats and np.isfinite(mats[k][p, lo:hi + 1]).any():
            return INDEX_DEFS[k]["label"], mats[k][p, lo:hi + 1]
    k = next(iter(mats))
    return INDEX_DEFS[k]["label"], mats[k][p, lo:hi + 1]


pname, pvals = primary(pos)
pok = np.isfinite(pvals)
peak_i = int(np.nanargmax(pvals)) if pok.any() else None
hlabel, hcolor = health_class(float(pvals[peak_i]) if peak_i is not None else None)

tab_ex, tab_an, tab_rec = st.tabs(["📈 Explorer", "📊 Analytics", "📋 Record details"])

with tab_ex:
    h1, h2 = st.columns([4, 1])
    h1.markdown(
        f"<span style='font-size:1.9rem;font-weight:700;color:#4ade80'>Crop: {meta['crop']}</span> "
        f"&nbsp;<span style='background:{hcolor};color:#0b1220;padding:3px 12px;border-radius:12px;"
        f"font-weight:700;font-size:.8rem'>● {hlabel}</span><br>"
        f"<span style='color:#cbd5e1'>{idname}: <b>{sel}</b> &nbsp;|&nbsp; District: {meta['district']} "
        f"&nbsp;|&nbsp; Sowing: {sow_txt} &nbsp;|&nbsp; {M['remark_col']}: "
        f"{remark_now or 'Unmarked'}</span>", unsafe_allow_html=True)
    cap = f"Record {idx_now + 1:,} / {len(view_ids):,}"
    sv = metric_values([pos], sort_name)
    if sv is not None and np.isfinite(sv[0]):
        cap += f"  \n{sort_name}: " + (sow_txt if sort_name == "Sowing date" else f"{sv[0]:.3f}")
    h2.markdown(f"<div style='text-align:right;color:#38bdf8;font-weight:700'>{cap}</div>",
                unsafe_allow_html=True)

    vh = mats["vh"][pos, lo:hi + 1] if "vh" in mats else np.full(hi - lo + 1, np.nan)
    if show_kpis:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"PEAK {pname}", f"{pvals[peak_i]:.3f}" if peak_i is not None else "—",
                  eps[peak_i]["label"] if peak_i is not None else "no data", delta_color="off")
        k2.metric(f"MEAN {pname}", f"{np.nanmean(pvals):.3f}" if pok.any() else "—", delta_color="off")
        k3.metric("MEAN VH", f"{np.nanmean(vh):.1f} dB" if np.isfinite(vh).any() else "—")
        k4.metric("DATA COVERAGE", f"{int(pok.sum())}/{len(eps)}")

    if show_cards:
        cols = st.columns(min(len(mats), 6))
        for i, k in enumerate(mats):
            d = INDEX_DEFS[k]
            arr = mats[k][pos, lo:hi + 1]
            with cols[i % len(cols)]:
                if np.isfinite(arr).any():
                    fmt = "{:.1f} dB" if d["axis"] == "radar" else ("{:.2f}" if d["axis"] == "ci" else "{:.3f}")
                    st.metric(d["label"], fmt.format(np.nanmean(arr)), f"peak {np.nanmax(arr):.2f}",
                              delta_color="off")
                else:
                    st.metric(d["label"], "—", "no data", delta_color="off")

    left, right = st.columns([photo_w, 1 - photo_w]) if show_photo else (st.container(), None)
    with left:
        series = [dict(key=k, y=m[pos, lo:hi + 1].astype(float), shown=k in shown_keys,
                       label=INDEX_DEFS[k]["label"]) for k, m in mats.items()]
        if crop_mean:
            cp = df.index[df["crop"] == meta["crop"]].to_numpy(dtype=int)
            for k in ("ndvi", "vh"):
                if k in mats and k in shown_keys:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        series.append(dict(key=k, y=np.nanmean(mats[k][cp][:, lo:hi + 1], axis=0), shown=True,
                                           crop_mean=True, label=f"{meta['crop']} mean {INDEX_DEFS[k]['label']}"))
        sown = None
        if pd.notna(meta["sow"]):
            skey = (meta["sow"].year, meta["sow"].month, 1 if meta["sow"].day <= 15 else 2)
            sown = next((i for i, e in enumerate(eps) if e["key"] == skey), None)
        fig = Figure(figsize=(9.5, chart_h), dpi=100)
        draw_signature_chart(fig, labels=[e["short"] for e in eps], series=series,
                             title=f"{idname}: {sel}  ({meta['crop']})\n{eps[0]['short']} – {eps[-1]['short']}",
                             strip=(pname, pvals), sown_index=sown, fs=float(font_sz), compact=False)
        st.pyplot(fig, use_container_width=True)
        with st.expander("Values table (hover substitute)"):
            tbl = pd.DataFrame({INDEX_DEFS[k]["label"]: mats[k][pos, lo:hi + 1] for k in mats},
                               index=[e["label"] for e in eps]).round(3)
            st.dataframe(tbl, use_container_width=True)

    if right is not None:
        with right:
            st.markdown("**FIELD PHOTO**")
            rot = st.radio("Rotate", [0, 90, 180, 270], horizontal=True, label_visibility="collapsed",
                           format_func=lambda v: f"⟳ {v}°", key=f"rot_{sel}")
            pc = roles.get("photo")
            url = str(rrow[pc]).strip() if pc and pc in rrow.index and pd.notna(rrow[pc]) else ""
            if url.startswith("http"):
                try:
                    img = fetch_photo(url)
                    if rot:
                        img = img.rotate(-rot, expand=True)
                    st.image(img, use_container_width=True)
                    st.caption(url)
                except Exception as exc:
                    st.warning(f"Unable to load image: {exc}")
            else:
                st.info("No valid photo URL for this record.")

    # ---- location ----
    st.markdown("---")
    lc1, lc2 = st.columns([1, 1])
    loc = parse_location(rrow, roles) or st.session_state["ext_loc"].get(pos)
    geom = st.session_state["ext_geom"].get(pos)
    with lc1:
        st.markdown("**📍 Location → Google Maps**")
        if loc:
            la, lo_ = loc[0], loc[1]
            st.write(f"`{la:.6f}, {lo_:.6f}`  (source: {loc[2]})")
            b1, b2, b3 = st.columns(3)
            b1.link_button("Map pin", f"https://www.google.com/maps/search/?api=1&query={la:.7f},{lo_:.7f}")
            b2.link_button("Satellite", f"https://www.google.com/maps/@?api=1&map_action=map"
                                         f"&center={la:.7f},{lo_:.7f}&zoom=19&basemap=satellite")
            b3.link_button("Street View", f"https://www.google.com/maps/@?api=1&map_action=pano"
                                           f"&viewpoint={la:.7f},{lo_:.7f}")
        else:
            st.caption("No coordinates for this record. Attach a location file below.")
        with st.expander("📎 Attach location file (GeoJSON / zipped shapefile / CSV / Excel)"):
            lf = st.file_uploader("Location file", type=["geojson", "json", "zip", "csv", "xlsx"],
                                  key="locfile", label_visibility="collapsed")
            if lf is not None and st.session_state.get("_locname") != (lf.name, lf.size):
                try:
                    geo = read_location_file(lf.name, lf.getvalue())
                    g, e, n = suggest_join(geo, raw, roles.get("id"))
                    st.session_state["_geo"] = (geo, g, e, n)
                    st.session_state["_locname"] = (lf.name, lf.size)
                except Exception as exc:
                    st.error(str(exc))
            if st.session_state.get("_geo") and lf is not None:
                geo, g, e, n = st.session_state["_geo"]
                gcols = [c for c in geo.columns if not c.startswith("__")]
                ecols = list(raw.columns)
                gsel = st.selectbox("Field in the location file", gcols, index=gcols.index(g) if g in gcols else 0)
                esel = st.selectbox("Matching Excel column", ecols, index=ecols.index(e) if e in ecols else 0)
                nm = len(key_set(geo[gsel]) & key_set(raw[esel]))
                st.write(f"Matching IDs: **{nm:,}** of {len(raw):,} rows")
                if st.button("Apply location file"):
                    lut = {}
                    for k, la_, lo2, gm in zip(geo[gsel].tolist(), geo["__lat"], geo["__lon"], geo["__geom"]):
                        nk = _norm_key(k)
                        if nk is not None and nk not in lut:
                            lut[nk] = (float(la_), float(lo2), gm if isinstance(gm, dict) else None)
                    el, eg = {}, {}
                    for p, v in zip(raw.index.tolist(), raw[esel].tolist()):
                        nk = _norm_key(v)
                        if nk in lut:
                            el[int(p)] = (lut[nk][0], lut[nk][1], f"{lf.name} [{gsel}={esel}]")
                            if lut[nk][2]:
                                eg[int(p)] = lut[nk][2]
                    st.session_state["ext_loc"], st.session_state["ext_geom"] = el, eg
                    st.rerun()
    with lc2:
        if loc:
            f2 = Figure(figsize=(4.6, 3.2), dpi=100, facecolor="#0f172a")
            ax = f2.add_subplot(111, facecolor="#0b1220")
            xs, ys = [loc[1]], [loc[0]]
            if geom and geom.get("type") in ("Polygon", "MultiPolygon"):
                polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
                for poly in polys:
                    for ring in poly:
                        a = np.asarray(ring, float)
                        ax.fill(a[:, 0], a[:, 1], color="#22d3ee", alpha=0.15)
                        ax.plot(a[:, 0], a[:, 1], color="#22d3ee", lw=2)
                        xs += a[:, 0].tolist(); ys += a[:, 1].tolist()
            ax.scatter([loc[1]], [loc[0]], s=70, color="#ef4444", edgecolor="white", zorder=5)
            cl = max(math.cos(math.radians(loc[0])), 1e-6)
            px = max((max(xs) - min(xs)) * 0.3, 0.0004 / cl)
            py = max((max(ys) - min(ys)) * 0.3, 0.0004)
            ax.set_xlim(min(xs) - px, max(xs) + px)
            ax.set_ylim(min(ys) - py, max(ys) + py)
            ax.set_aspect(1.0 / cl)
            ax.tick_params(colors="#94a3b8", labelsize=7)
            ax.ticklabel_format(useOffset=False, style="plain")
            ax.grid(color="#94a3b8", lw=0.4, alpha=0.25)
            for s in ax.spines.values():
                s.set_color("#334155")
            ax.set_title("Field shape" if geom else "Field point (no polygon)", color="#38bdf8", fontsize=9)
            f2.tight_layout()
            st.pyplot(f2, use_container_width=True)

    # ---- remark ----
    st.markdown("---")
    st.markdown(f"**FINAL GT MARK → column `{M['remark_col']}`**  ·  current: "
                f"{'**' + remark_now + '**' if remark_now else '_Unmarked_'}")
    r1, r2, r3 = st.columns([2, 1, 1])
    txt = r1.text_input("Remark text", "Final", label_visibility="collapsed")
    if r2.button("✔ Mark Final", use_container_width=True, type="primary"):
        st.session_state["remarks"].at[pos] = txt.strip() or "Final"
        st.rerun()
    if r3.button("✖ Clear", use_container_width=True):
        st.session_state["remarks"].at[pos] = ""
        st.rerun()
    cur, orig = st.session_state["remarks"], st.session_state["orig_remarks"]
    changed = [p for p in cur.index if cur[p] != orig.get(p, "")]
    st.caption(f"Marked records: {(cur.str.strip() != '').sum():,}   |   unsaved changes: {len(changed):,}  "
               "(marks live in this browser session — download the Excel to keep them)")
    if st.button("💾 Prepare updated Excel for download"):
        try:
            from openpyxl import load_workbook
            wb = load_workbook(io.BytesIO(data_bytes))
            ws = wb[sheet]
            heads = {}
            for c in range(1, ws.max_column + 1):
                v = ws.cell(row=1, column=c).value
                if v is not None:
                    heads.setdefault(str(v).strip(), c)
            rc = heads.get(M["remark_col"])
            if rc is None:
                rc = ws.max_column + 1
                ws.cell(row=1, column=rc, value=M["remark_col"])
            idc = heads.get(roles.get("id")) if roles.get("id") else None
            n_w = 0
            for p in cur.index:
                if cur[p] == orig.get(p, "") and cur[p] == "":
                    continue
                r = p + 2
                if idc is not None:
                    cid = _to_float(ws.cell(row=r, column=idc).value)
                    if cid is None or int(cid) != int(df.at[p, "id"]):
                        continue
                ws.cell(row=r, column=rc).value = cur[p] if cur[p].strip() else None
                n_w += 1
            buf = io.BytesIO()
            wb.save(buf)
            st.session_state["xlsx_ready"] = (buf.getvalue(), n_w)
        except Exception as exc:
            st.error(f"Could not build the Excel file: {exc}")
    if st.session_state.get("xlsx_ready"):
        blob, n_w = st.session_state["xlsx_ready"]
        st.download_button(f"⬇ Download Excel ({n_w:,} remark cells written)", blob,
                           file_name=f"{Path(data_name).stem}_marked.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with tab_an:
    crop_pos = df.index[df["crop"] == meta["crop"]].to_numpy(dtype=int)
    d = dict(labels=[e["short"] for e in eps], mats={k: m[:, lo:hi + 1] for k, m in mats.items()},
             pos=pos, view_pos=vpos, crop_pos=crop_pos, crop_name=str(meta["crop"]), oid=int(sel))
    fa = Figure(figsize=(11, 7), dpi=100)
    try:
        draw_analytics(fa, d, fs=9.0)
    except Exception as exc:
        fa.clf()
        fa.text(0.5, 0.5, f"Analytics unavailable: {exc}", color="#f87171", ha="center")
    st.pyplot(fa, use_container_width=True)

with tab_rec:
    ep_cols = {c for e in epochs for k in INDEX_DEFS for c in [e[k]] if c}
    rows = [(c, "" if (not isinstance(rrow[c], str) and pd.isna(rrow[c])) else str(rrow[c]))
            for c in raw.columns if c not in ep_cols]
    st.dataframe(pd.DataFrame(rows, columns=["Column", "Value"]), use_container_width=True, hide_index=True,
                 height=600)
