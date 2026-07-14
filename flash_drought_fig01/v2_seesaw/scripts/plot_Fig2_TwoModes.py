#!/usr/bin/env python3
"""FIGURE 2 v4 — Two independently varying anticyclonic modes physically
distinct and selectively driving sub-regional JA flash drought.

Mode 1 / KJ (36-50°N, 116-136°E): deep barotropic, WPJ-driven
Mode 2 / EA (24-36°N, 111-131°E): upper-only SAH-type, EAJ-speed driven

Layout (5 rows × 2 cols):
  (a) Z200 regression on KJ mode         (b) Z200 regression on EA mode
  (c) Vertical cross-section KJ (barotropic)  (d) Vertical cross-section EA (upper-only)
  (e) KJ-mode origin: Eurasian jet WAF [full width]
  (f) EA-mode origin: tropical monsoon OLR [full width]
  (g) Mode independence scatter (KJ vs EA, colored by HFD type)
  (h) Selective HFD control (partial correlations)
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "2"; os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs, cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.patches import Rectangle
import warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_style_refined import apply_style, PROJ, C_P1, C_P2, CMAP_DIV, sig_stars
apply_style()
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5})

G = 9.80665; a_earth = 6.371e6; OMEGA = 7.292e-5
Y0, Y1 = 1982, 2023; YEARS = np.arange(Y0, Y1 + 1); N = len(YEARS)
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SL = "/data1/ERA5/single_level/monthly_1.0"
HFD_NC = ("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
          "003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc")
OUTD = ("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
        "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw")
KJ_BOX = (36, 50, 116, 136); EA_BOX = (24, 36, 111, 131)
KJ_HFD_BOX = (33, 45, 126, 146); SEC_HFD_BOX = (20, 35, 95, 122)
LEVELS = [100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
xstd = YEARS - YEARS.mean()

def dt(a):
    if a.ndim == 1: return a - np.polyval(np.polyfit(xstd, a, 1), xstd)
    b = np.polyfit(xstd, a.reshape(N, -1), 1); return a - (np.outer(xstd, b[0]) + b[1]).reshape(a.shape)
def stdz(a): d = dt(a); return (d - d.mean()) / d.std()
def pcorr(a, b, c):
    a, b, c = dt(a), dt(b), dt(c)
    ra = a - np.polyval(np.polyfit(c, a, 1), c); rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return stats.pearsonr(ra, rb)
def compute_waf(psi, u, v, lats, lons, p):
    if lats[0] > lats[-1]:
        psi, u, v, latsA, fl = psi[::-1], u[::-1], v[::-1], lats[::-1], True
    else: latsA, fl = lats, False
    ny, nx = psi.shape; lr = np.deg2rad(latsA); nr = np.deg2rad(lons)
    cl = np.maximum(np.cos(lr)[:, None] * np.ones((ny, nx)), 0.1)
    dy = np.gradient(lr) * a_earth; dx = np.gradient(nr) * a_earth * cl
    px = np.gradient(psi, axis=1) / dx; py = np.gradient(psi, axis=0) / dy[:, None]
    pxx = np.gradient(px, axis=1) / dx; pyy = np.gradient(py, axis=0) / dy[:, None]
    pxy = np.gradient(px, axis=0) / dy[:, None]
    sp = np.sqrt(u**2 + v**2) + 1e-10; pc = (p / 1000.) * cl / (2 * sp)
    Fx = pc * (u * (px**2 - psi * pxx) + v * (px * py - psi * pxy))
    Fy = pc * (u * (px * py - psi * pxy) + v * (py**2 - psi * pyy))
    if fl: Fx, Fy = Fx[::-1], Fy[::-1]
    Fx = np.where(np.isfinite(Fx), Fx, 0); Fy = np.where(np.isfinite(Fy), Fy, 0)
    m = np.sqrt(Fx**2 + Fy**2); vm = m[m > 0]
    if len(vm):
        cap = np.nanpercentile(vm, 99)
        Fx = np.where(m > cap, Fx * cap / m, Fx); Fy = np.where(m > cap, Fy * cap / m, Fy)
    return Fx, Fy
def z_to_psi(z, lats):
    f = 2 * OMEGA * np.sin(np.deg2rad(lats))[:, None]
    f = np.where(np.abs(f) < 1e-6, np.sign(f) * 1e-6, f)
    return np.where(np.isfinite(G * z / f), G * z / f, 0)

print("loading full-domain + multilevel fields ...", flush=True)
z2, u2, v2 = [], [], []
zc = {lv: [] for lv in LEVELS}
lats = lon_g = None
for y in YEARS:
    ds = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    sf = dict(latitude=slice(80, 0), time=slice(f"{y}-07-01", f"{y}-08-31"))
    z2.append((ds["z"].sel(level=200, **sf).mean("time") / G).values)
    u2.append(ds["u"].sel(level=200, **sf).mean("time").values)
    v2.append(ds["v"].sel(level=200, **sf).mean("time").values)
    lats = ds["z"].sel(latitude=slice(80, 0)).latitude.values
    lons = ds["longitude"].values
    se = dict(latitude=slice(58, 12), longitude=slice(90, 160), time=slice(f"{y}-07-01", f"{y}-08-31"))
    zlev = ds["z"].sel(level=LEVELS, **se).mean("time") / G
    for lv in LEVELS:
        zc[lv].append(zlev.sel(level=lv).values)
    latc = ds["z"].sel(latitude=slice(58, 12)).latitude.values
    lonc = ds["longitude"].sel(longitude=slice(90, 160)).values
    ds.close()
    if y % 10 == 0: print(y, end=" ", flush=True)
print()
z2, u2, v2 = map(np.array, (z2, u2, v2))
lonr = np.where(lons > 180, lons - 360, lons); od = np.argsort(lonr); lons = lonr[od]
z2, u2, v2 = [a[:, :, od] for a in (z2, u2, v2)]
for lv in LEVELS: zc[lv] = np.array(zc[lv])

def load_olr():
    arr = []
    for y in YEARS:
        m = [xr.open_dataset(f"{SL}/mean_top_net_long_wave_radiation_flux/ERA5m_{y}{mm:02d}.nc")
             ["mtnlwrf"].isel(time=0).values for mm in (7, 8)]
        arr.append(np.nanmean(m, 0))
    d0 = xr.open_dataset(f"{SL}/mean_top_net_long_wave_radiation_flux/ERA5m_200007.nc")
    la = d0.latitude.values; lo = d0.longitude.values; d0.close()
    a = np.array(arr); lor = np.where(lo > 180, lo - 360, lo); o = np.argsort(lor)
    return a[:, :, o], la, lor[o]
olr, olat, olon = load_olr()
print("fields loaded", flush=True)

def boxidx(f, b, la=None, lo=None):
    if la is None: la = lats
    if lo is None: lo = lons
    laa = (la >= b[0]) & (la <= b[1]); loo = (lo >= b[2]) & (lo <= b[3])
    w = np.cos(np.deg2rad(la[laa]))[:, None]
    return (f[:, laa][:, :, loo] * w[None]).sum((1, 2)) / (w.sum() * loo.sum())

kj_s = stdz(boxidx(z2, KJ_BOX)); ea_s = stdz(boxidx(z2, EA_BOX))
kj_raw = boxidx(z2, KJ_BOX); ea_raw = boxidx(z2, EA_BOX)

def regmap(field, idx):
    fd = dt(field); reg = (fd * idx[:, None, None]).mean(0)
    sd = fd.std(0); sd[sd == 0] = np.nan
    rr = reg / sd; t = rr * np.sqrt((N - 2) / (1 - rr**2))
    return reg, 2 * stats.t.sf(np.abs(t), N - 2)

# Z200 regression maps for each mode
reg_kj2, p_kj2 = regmap(z2, kj_s)
z2_ea, p_ea2   = regmap(z2, ea_s)

# WAF for KJ-mode origin
Fx, Fy = compute_waf(z_to_psi(reg_kj2, lats), u2.mean(0), v2.mean(0), lats, lons, 200.)

# OLR regression for EA-mode origin
olr_ea, polr_ea = regmap(olr, ea_s)

# Vertical cross-sections (pressure-latitude)
def xsec(idx, lon_lo, lon_hi):
    lo = (lonc >= lon_lo) & (lonc <= lon_hi)
    arr = np.empty((len(LEVELS), len(latc)))
    for k, lv in enumerate(LEVELS):
        reg = (dt(zc[lv]) * idx[:, None, None]).mean(0)
        arr[k] = reg[:, lo].mean(1)
    return arr
xkj = xsec(kj_s, 120, 145)
xea = xsec(ea_s, 100, 120)

# HFD indices
h = xr.open_dataset(HFD_NC); tt = pd.to_datetime(h.time.values); jaM = np.isin(tt.month, [7, 8])
freq = h["HFD"].isel(time=jaM); yrs_t = tt[jaM].year
def hfd_region(b):
    la = (h.lat >= b[0]) & (h.lat <= b[1]); lo = (h.lon >= b[2]) & (h.lon <= b[3])
    sub = freq.sel(lat=h.lat[la], lon=h.lon[lo]).mean(("lat", "lon"), skipna=True).values
    return np.array([sub[yrs_t == y].sum() for y in YEARS])
hfd_kj = hfd_region(KJ_HFD_BOX); hfd_sec = hfd_region(SEC_HFD_BOX); h.close()

# Partial correlations: selective HFD control
own_kj = pcorr(kj_raw, hfd_kj, ea_raw); own_ea = pcorr(ea_raw, hfd_sec, kj_raw)
crs_kj = pcorr(kj_raw, hfd_sec, ea_raw); crs_ea = pcorr(ea_raw, hfd_kj, kj_raw)

# Mode independence
r_ind, p_ind = stats.pearsonr(dt(kj_raw), dt(ea_raw))
sig_ind = "n.s." if p_ind >= 0.05 else ("*" if p_ind >= 0.01 else ("**" if p_ind >= 0.001 else "***"))

# HFD event categories for scatter (detrended)
hkj_dt = dt(hfd_kj); hsec_dt = dt(hfd_sec)
cat = np.where((hkj_dt > 0) & (hsec_dt > 0), 0,
      np.where((hkj_dt > 0) & (hsec_dt <= 0), 1,
      np.where((hkj_dt <= 0) & (hsec_dt > 0), 2, 3)))
# 0=Joint(both high), 1=KJ-only, 2=SEC-only, 3=Neither
cat_colors = ["#8B1A1A", C_P1, C_P2, "#B8B8B8"]
cat_labels = ["Joint HFD", "KJ-only", "SEC-only", "Neither"]

# ================= FIGURE =================
LO2, LA2 = np.meshgrid(lons, lats)
LOo, LAo = np.meshgrid(olon, olat)
fig = plt.figure(figsize=(172 / 25.4, 208 / 25.4))
gs = gridspec.GridSpec(5, 2, height_ratios=[1.0, 0.92, 0.5, 0.72, 0.52],
                       hspace=0.55, wspace=0.16, top=0.955, bottom=0.045, left=0.08, right=0.9)

def basemap(ax, ext, xt, yt):
    ax.set_extent(ext, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#F2F1ED", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="white", zorder=0)
    ax.coastlines("110m", linewidth=0.45, color="#333", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.22, edgecolor="#888", zorder=4)
    ax.set_xticks(xt, crs=PROJ); ax.set_yticks(yt, crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=8, length=2.5, width=0.6)

def box(ax, b, c, ls="-", lw=1.6):
    ax.add_patch(Rectangle((b[2], b[0]), b[3]-b[2], b[1]-b[0],
                            fill=False, ec=c, lw=lw, ls=ls, transform=PROJ, zorder=8))

def plab(ax, s, fs=10.5):
    ax.set_title(s, fontsize=fs, fontweight="bold", loc="left", pad=2)

XT1 = [90, 110, 130, 150, 170]; YT1 = [10, 30, 50]
lv2 = np.linspace(-30, 30, 13)

# ── Row 1: Z200 regression maps for each mode ──────────────────────────────
axa = fig.add_subplot(gs[0, 0], projection=PROJ)
basemap(axa, [70, 173, 6, 57], XT1, YT1)
cf = axa.contourf(LO2, LA2, reg_kj2, levels=lv2, cmap=CMAP_DIV, extend="both", transform=PROJ, zorder=1)
axa.scatter(LO2[p_kj2 < 0.05], LA2[p_kj2 < 0.05], s=0.3, c="#333", alpha=0.28, transform=PROJ, zorder=5)
box(axa, KJ_BOX, C_P1)
plab(axa, "(a) KJ anticyclonic mode (Z200)")

axb = fig.add_subplot(gs[0, 1], projection=PROJ)
basemap(axb, [70, 173, 6, 57], XT1, YT1)
cfb = axb.contourf(LO2, LA2, z2_ea, levels=lv2, cmap=CMAP_DIV, extend="both", transform=PROJ, zorder=1)
axb.scatter(LO2[p_ea2 < 0.05], LA2[p_ea2 < 0.05], s=0.3, c="#333", alpha=0.28, transform=PROJ, zorder=5)
box(axb, EA_BOX, C_P2)
plab(axb, "(b) EA anticyclonic mode (Z200)")

c1 = fig.colorbar(cfb, ax=[axa, axb], orientation="vertical", fraction=0.02, pad=0.02, extend="both")
c1.set_label("Z200 (m σ⁻¹)", fontsize=8.5); c1.set_ticks([-30, 0, 30]); c1.ax.tick_params(labelsize=8)

# ── Row 2: Vertical cross-sections ─────────────────────────────────────────
lvx = [-30, -18, -9, -4.5, -2, -1, 1, 2, 4.5, 9, 18, 30]
PLV = np.array(LEVELS)

def xpanel(gspec, X, box_lat, lonlab, ttl, bc, ylab=True):
    ax = fig.add_subplot(gspec)
    LATm, PLm = np.meshgrid(latc, PLV)
    cfx = ax.contourf(LATm, PLm, X, levels=lvx, cmap=CMAP_DIV, extend="both")
    ax.contour(LATm, PLm, X, levels=[0], colors="k", linewidths=1.4)
    ax.axvspan(box_lat[0], box_lat[1], color=bc, alpha=0.10)
    ax.axvline(box_lat[0], color=bc, lw=0.8, ls=":"); ax.axvline(box_lat[1], color=bc, lw=0.8, ls=":")
    ax.set_ylim(1000, 100); ax.set_xlim(15, 55)
    ax.set_yticks([1000, 850, 700, 500, 300, 200, 100])
    ax.set_xticks([20, 30, 40, 50]); ax.xaxis.set_major_formatter(LatitudeFormatter())
    if ylab: ax.set_ylabel("hPa", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.text(0.03, 0.05, lonlab, transform=ax.transAxes, fontsize=7.5, color=bc, fontweight="bold")
    plab(ax, ttl, fs=9.5)
    return ax, cfx

axc, cfx = xpanel(gs[1, 0], xkj, (36, 50), "120–145°E",
                  "(c) KJ: deep (barotropic)", C_P1)
axd, _   = xpanel(gs[1, 1], xea, (24, 36), "100–120°E",
                  "(d) EA: upper-only (SAH-type)", C_P2, ylab=False)
c2 = fig.colorbar(cfx, ax=[axc, axd], orientation="vertical", fraction=0.02, pad=0.02, extend="both")
c2.set_label("Z′ (m σ⁻¹)", fontsize=8.5); c2.set_ticks([-30, -9, 0, 9, 30]); c2.ax.tick_params(labelsize=8)

# ── Row 3: KJ-mode origin — Eurasian jet WAF (full width) ──────────────────
axe = fig.add_subplot(gs[2, :], projection=PROJ)
basemap(axe, [-120, 176, 8, 72], [-120, -60, 0, 60, 120, 180], [30, 60])
cf2 = axe.contourf(LO2, LA2, reg_kj2, levels=lv2, cmap=CMAP_DIV, extend="both", transform=PROJ, zorder=1)
axe.contour(LO2, LA2, u2.mean(0), levels=[25, 35], colors="#1B7A1B", linewidths=0.55, transform=PROJ, zorder=3)
st = 5
q = axe.quiver(LO2[::st, ::st], LA2[::st, ::st], Fx[::st, ::st], Fy[::st, ::st],
               scale=7, width=0.0016, color="#111", transform=PROJ, zorder=6)
axe.quiverkey(q, 0.985, 1.10, 0.5, "0.5", labelpos="W",
              fontproperties={"size": 7}, coordinates="axes")
box(axe, KJ_BOX, C_P1)
plab(axe, "(e) KJ-mode origin — Eurasian jet wave train (Z200 + WAF)", fs=10)
c3 = fig.colorbar(cf2, ax=axe, orientation="vertical", fraction=0.018, pad=0.012, extend="both")
c3.set_label("Z200 (m σ⁻¹)", fontsize=8.5); c3.set_ticks([-30, 0, 30]); c3.ax.tick_params(labelsize=8)

# ── Row 4: EA-mode origin — tropical monsoon OLR (full width) ──────────────
axf = fig.add_subplot(gs[3, :], projection=PROJ)
basemap(axf, [40, 176, -12, 54], [60, 90, 120, 150], [0, 20, 40])
lvo = np.linspace(-6, 6, 13)
cfo = axf.contourf(LOo, LAo, olr_ea, levels=lvo, cmap="BrBG_r", extend="both", transform=PROJ, zorder=1)
axf.scatter(LOo[polr_ea < 0.05], LAo[polr_ea < 0.05], s=0.3, c="#333", alpha=0.3, transform=PROJ, zorder=5)
axf.contour(LO2, LA2, z2_ea, levels=[6, 12, 18], colors="#111", linewidths=0.7, transform=PROJ, zorder=3)
box(axf, EA_BOX, C_P2)
plab(axf, "(f) EA-mode origin — tropical monsoon convection (OLR)", fs=10)
c4 = fig.colorbar(cfo, ax=axf, orientation="vertical", fraction=0.018, pad=0.012, extend="both")
c4.set_label("OLR (W m⁻² σ⁻¹)", fontsize=8.5); c4.set_ticks([-6, 0, 6]); c4.ax.tick_params(labelsize=8)

# ── Row 5: (g) Independence scatter | (h) Selective HFD control ────────────
def barpanel(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False, direction="out", labelsize=8.5)
    ax.axhline(0, color="k", lw=0.7)

# (g) Mode independence scatter: KJ vs EA colored by HFD event type
axg = fig.add_subplot(gs[4, 0])
axg.spines["top"].set_visible(False); axg.spines["right"].set_visible(False)
axg.tick_params(labelsize=8)
for ci in range(4):
    m = cat == ci
    axg.scatter(kj_s[m], ea_s[m], s=20, c=cat_colors[ci], label=cat_labels[ci],
                zorder=3, edgecolors="k", linewidths=0.3, alpha=0.88)
axg.axhline(0, color="k", lw=0.5, ls="--", zorder=1)
axg.axvline(0, color="k", lw=0.5, ls="--", zorder=1)
axg.set_xlabel("KJ mode index (σ)", fontsize=9)
axg.set_ylabel("EA mode index (σ)", fontsize=9)
axg.text(0.97, 0.97, f"r = {r_ind:+.3f} {sig_ind}",
         transform=axg.transAxes, fontsize=8.5, ha="right", va="top", fontweight="bold")
axg.legend(fontsize=7, loc="lower right", markerscale=0.9,
           framealpha=0.7, borderpad=0.4)
plab(axg, "(g) Mode independence", fs=10)

# (h) Selective HFD partial correlations
axh = fig.add_subplot(gs[4, 1]); barpanel(axh)
names = ["KJ_HFD\n~KJ|EA", "SEC\n~EA|KJ", "KJ$_z$\n~SEC|EA", "EA$_z$\n~KJ|KJ"]
vals = [own_kj[0], own_ea[0], crs_kj[0], crs_ea[0]]
pvs  = [own_kj[1], own_ea[1], crs_kj[1], crs_ea[1]]
cols = [C_P1, C_P2, "#9e9e9e", "#9e9e9e"]
bb = axh.bar(names, vals, color=cols, edgecolor="k", lw=0.4)
for r, pv in zip(bb, pvs):
    yy = r.get_height()
    axh.text(r.get_x()+r.get_width()/2, yy+(0.02 if yy >= 0 else -0.07),
             sig_stars(pv), ha="center", fontsize=9, fontweight="bold")
axh.set_ylim(-0.55, 0.88); axh.tick_params(labelsize=7.5)
plab(axh, "(h) Selective HFD control", fs=10)

fig.suptitle(
    "Figure 2.  Two independently varying anticyclonic modes selectively drive"
    " sub-regional flash drought  (JA 1982–2023)",
    fontsize=10.5, fontweight="bold", y=0.992)

for ext in ("png", "pdf"):
    plt.savefig(f"{OUTD}/Fig2_Seesaw_TwoPathways.{ext}", dpi=200, bbox_inches="tight")
print("SAVED Fig2_Seesaw_TwoPathways.png/pdf", flush=True)
