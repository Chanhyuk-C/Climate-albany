#!/usr/bin/env python3
"""EAJ vs WPJ: separate roles on VOE/VON.
EAJ: 20-60N, 80-130E (Lin et al. 2024)
WPJ: 20-60N, 130-170E (Lin et al. 2024)
Analyze: strength, latitude, and their links to VOE/VON/SAH_N/WNPSH_N.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from fig_style_refined import apply_style, despine

apply_style()
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14})
G = 9.80665; Y0 = 1982; Y1 = 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880; VON_W, VON_E = 115, 145

# Jet domains (Lin et al. 2024)
EAJ_LON = (80, 130); EAJ_LAT = (20, 60)
WPJ_LON = (130, 170); WPJ_LAT = (20, 60)


def roll(da):
    return da.assign_coords(longitude=((da.longitude+180)%360)-180).sortby("longitude")

def detrend_ts(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

def north_edge(field, latv, lonv, threshold, west, east):
    lm = (lonv >= west) & (lonv <= east)
    rows = (field[:, lm] >= threshold).any(axis=1)
    idx = np.where(rows)[0]
    if len(idx) == 0: return np.nan
    return float(latv[idx[0]] if latv[0] > latv[-1] else latv[idx[-1]])

def jet_metrics(u200, lats, lons, lon_range, lat_range=(25, 55)):
    """Compute jet strength and latitude from U200."""
    lon_m = (lons >= lon_range[0]) & (lons <= lon_range[1])
    lat_m = (lats >= lat_range[0]) & (lats <= lat_range[1])
    u_sub = u200[np.ix_(lat_m, lon_m)]
    strength = float(u_sub.mean())
    # Jet latitude: latitude of max zonal-mean U
    u_zonal = u_sub.mean(axis=1)
    jet_lat = float(lats[lat_m][np.argmax(u_zonal)])
    return strength, jet_lat


# ============================================================
# 1. Compute all indices
# ============================================================
print("1. Computing indices...", flush=True)
voe_ann, von_ann = [], []
sah_n_ann, wnp_n_ann = [], []
eaj_str, eaj_lat = [], []
wpj_str, wpj_lat = [], []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    data = roll(d.z.sel(level=[200, 500], latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
    u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    d.close()
    lats = data.latitude.values; lons = data.longitude.values
    u_lats = u200.latitude.values; u_lons = u200.longitude.values

    # Jet metrics
    es, el = jet_metrics(u200.values, u_lats, u_lons, EAJ_LON)
    ws, wl = jet_metrics(u200.values, u_lats, u_lons, WPJ_LON)
    eaj_str.append(es); eaj_lat.append(el)
    wpj_str.append(ws); wpj_lat.append(wl)

    # SAH/WNPSH boundaries
    z5_ja = data.sel(level=500).mean("time").values.astype(np.float64)
    z2_ja = data.sel(level=200).mean("time").values.astype(np.float64)
    sah_n_ann.append(north_edge(z2_ja, lats, lons, SAH_TH, VON_W, VON_E))
    wnp_n_ann.append(north_edge(z5_ja, lats, lons, WNP_TH, VON_W, VON_E))

    # VOE/VON
    yr_voe, yr_von = [], []
    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data.time.values); m = (td >= ps) & (td <= pe)
        if m.sum() == 0: ps += pd.Timedelta(days=5); continue
        p = data.isel(time=m).mean("time")
        z2 = p.sel(level=200).values; z5 = p.sel(level=500).values
        overlap = (z2 >= SAH_TH) & (z5 >= WNP_TH)
        lat_v = (lats >= 15) & (lats <= 33); lon_v = (lons >= 105) & (lons <= 145)
        ov_sub = overlap[np.ix_(lat_v, lon_v)]; wt = np.cos(np.deg2rad(lats[lat_v]))[:, None]
        yr_voe.append(float(np.sum(ov_sub * wt) / np.sum(wt * np.ones_like(ov_sub))) * 100)
        lon_n = (lons >= VON_W) & (lons <= VON_E); ov_n = overlap[:, lon_n]
        if ov_n.any():
            rows2 = ov_n.any(axis=1); idx2 = np.where(rows2)[0]
            yr_von.append(float(lats[idx2[0]] if lats[0] > lats[-1] else lats[idx2[-1]]))
        else: yr_von.append(np.nan)
        ps += pd.Timedelta(days=5)
    voe_ann.append(np.nanmean(yr_voe)); von_ann.append(np.nanmean(yr_von))

print("   Done.                    ")

# Arrays
voe_ann = np.array(voe_ann); von_ann = np.array(von_ann)
sah_n_ann = np.array(sah_n_ann); wnp_n_ann = np.array(wnp_n_ann)
eaj_str = np.array(eaj_str); eaj_lat = np.array(eaj_lat)
wpj_str = np.array(wpj_str); wpj_lat = np.array(wpj_lat)

# Detrend
voe_z = detrend_ts(years, voe_ann); voe_z = (voe_z - np.nanmean(voe_z)) / np.nanstd(voe_z, ddof=1)
von_z = detrend_ts(years, von_ann); von_z = (von_z - np.nanmean(von_z)) / np.nanstd(von_z, ddof=1)
sah_z = detrend_ts(years, sah_n_ann); sah_z = (sah_z - np.nanmean(sah_z)) / np.nanstd(sah_z, ddof=1)
wnp_z = detrend_ts(years, wnp_n_ann); wnp_z = (wnp_z - np.nanmean(wnp_z)) / np.nanstd(wnp_z, ddof=1)
eaj_str_z = detrend_ts(years, eaj_str); eaj_str_z = (eaj_str_z - np.nanmean(eaj_str_z)) / np.nanstd(eaj_str_z, ddof=1)
eaj_lat_z = detrend_ts(years, eaj_lat); eaj_lat_z = (eaj_lat_z - np.nanmean(eaj_lat_z)) / np.nanstd(eaj_lat_z, ddof=1)
wpj_str_z = detrend_ts(years, wpj_str); wpj_str_z = (wpj_str_z - np.nanmean(wpj_str_z)) / np.nanstd(wpj_str_z, ddof=1)
wpj_lat_z = detrend_ts(years, wpj_lat); wpj_lat_z = (wpj_lat_z - np.nanmean(wpj_lat_z)) / np.nanstd(wpj_lat_z, ddof=1)

# ============================================================
# 2. Correlation matrix
# ============================================================
print("\n=== Correlation matrix (detrended) ===")
indices = {
    "EAJ str": eaj_str_z, "EAJ lat": eaj_lat_z,
    "WPJ str": wpj_str_z, "WPJ lat": wpj_lat_z,
    "VOE": voe_z, "VON": von_z,
    "SAH_N": sah_z, "WNPSH_N": wnp_z,
}

print(f"\n{'':>10s}", end="")
for n in indices: print(f"{n:>10s}", end="")
print()
for n1, v1 in indices.items():
    print(f"{n1:>10s}", end="")
    for n2, v2 in indices.items():
        m = np.isfinite(v1) & np.isfinite(v2)
        if m.sum() > 10 and n1 != n2:
            r, p = stats.pearsonr(v1[m], v2[m])
            sig = "*" if p < 0.05 else " "
            print(f"{r:+.2f}{sig}    ", end="")
        else:
            print(f"  ---     ", end="")
    print()

# Key summary
print("\n=== Key relationships ===")
key_pairs = [
    ("EAJ str", "VOE"), ("EAJ str", "VON"),
    ("EAJ lat", "VOE"), ("EAJ lat", "VON"),
    ("WPJ str", "VOE"), ("WPJ str", "VON"),
    ("WPJ lat", "VOE"), ("WPJ lat", "VON"),
    ("EAJ lat", "SAH_N"), ("EAJ lat", "WNPSH_N"),
    ("WPJ lat", "SAH_N"), ("WPJ lat", "WNPSH_N"),
    ("EAJ str", "WPJ str"), ("EAJ lat", "WPJ lat"),
]
for n1, n2 in key_pairs:
    v1, v2 = indices[n1], indices[n2]
    m = np.isfinite(v1) & np.isfinite(v2)
    r, p = stats.pearsonr(v1[m], v2[m])
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    print(f"  r({n1:>8s}, {n2:>8s}) = {r:+.3f} {sig:>3s}  (p={p:.4f})")

# Climatological values
print(f"\n=== Climatology ===")
print(f"EAJ: strength={eaj_str.mean():.1f} m/s, latitude={eaj_lat.mean():.1f}N")
print(f"WPJ: strength={wpj_str.mean():.1f} m/s, latitude={wpj_lat.mean():.1f}N")

# ============================================================
# 3. PLOT
# ============================================================
print("\n3. Plotting...", flush=True)
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.subplots_adjust(hspace=0.35, wspace=0.30)

def scatter_with_r(ax, x, y, xlabel, ylabel, title, color="#333"):
    m = np.isfinite(x) & np.isfinite(y)
    ax.scatter(x[m], y[m], s=40, c=color, alpha=0.6, edgecolors="#333", lw=0.5)
    sl, ic, r, p, _ = stats.linregress(x[m], y[m])
    xf = np.linspace(x[m].min()-0.5, x[m].max()+0.5, 50)
    ax.plot(xf, sl*xf+ic, color=color, lw=2.5)
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " n.s."
    ax.text(0.05, 0.95, f"r = {r:+.2f}{sig}\n(p = {p:.4f})",
            transform=ax.transAxes, va="top", fontsize=12, fontweight="bold", color=color,
            bbox=dict(facecolor="white", edgecolor=color, alpha=0.9, pad=3))
    ax.axhline(0, color="#CCC", lw=0.8); ax.axvline(np.mean(x[m]), color="#CCC", lw=0.8, ls=":")
    ax.set_xlabel(xlabel, fontsize=12); ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, loc="left", fontweight="bold")
    despine(ax)

# (a) EAJ strength vs VOE
scatter_with_r(axes[0, 0], eaj_str_z, voe_z,
               "EAJ strength (SD)", "VOE (SD)",
               "(a) EAJ strength → VOE", "#E07A18")

# (b) EAJ strength vs VON
scatter_with_r(axes[0, 1], eaj_str_z, von_z,
               "EAJ strength (SD)", "VON (SD)",
               "(b) EAJ strength → VON", "#B22222")

# (c) EAJ latitude vs VON
scatter_with_r(axes[0, 2], eaj_lat, von_ann,
               "EAJ latitude (°N)", "VON (°N)",
               "(c) EAJ latitude → VON", "#B22222")

# (d) WPJ strength vs VOE
scatter_with_r(axes[1, 0], wpj_str_z, voe_z,
               "WPJ strength (SD)", "VOE (SD)",
               "(d) WPJ strength → VOE", "#E07A18")

# (e) WPJ strength vs VON
scatter_with_r(axes[1, 1], wpj_str_z, von_z,
               "WPJ strength (SD)", "VON (SD)",
               "(e) WPJ strength → VON", "#B22222")

# (f) WPJ latitude vs VON
scatter_with_r(axes[1, 2], wpj_lat, von_ann,
               "WPJ latitude (°N)", "VON (°N)",
               "(f) WPJ latitude → VON", "#B22222")

fig.suptitle("EAJ (80-130°E) vs WPJ (130-170°E): separate roles on VOE and VON\n"
             "(Lin et al. 2024 jet definition)",
             fontsize=16, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_EAJ_WPJ_VOE_VON.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: analysis_EAJ_WPJ_VOE_VON.{ext}")
