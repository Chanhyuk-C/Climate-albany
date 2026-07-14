#!/usr/bin/env python3
"""Figure 2 - Two flash-drought pathways with DISTINCT dynamical origins.

Proof strategy (two pathways are different):
  P1 (Korea-Japan high)  -> energy enters from the MID-LATITUDE Asian/European jet
  P2 (SE-China  high)    -> energy enters from the TROPICS/subtropics (monsoon)
Quantified by the TN-WAF energy partition (midlat-jet vs tropical belt) for each
pathway, computed on the index regressions AND on the partial (unique) part of
each index (KJ perp EA, EA perp KJ) so the contrast is not just shared variance.
Independence of impact shown by partial correlations with regional HFD."""
import os
os.environ["OMP_NUM_THREADS"] = "2"; os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs, cartopy.feature as cfeature
from matplotlib.patches import Rectangle
import warnings; warnings.filterwarnings("ignore")

G = 9.80665; a_earth = 6.371e6; OMEGA = 7.292e-5
Y0, Y1 = 1982, 2023
YEARS = np.arange(Y0, Y1 + 1); N = len(YEARS)
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
HFD_NC = ("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
          "002.Percentile/004.Qing_relax/HFD_ERA5-land_RootSM_19822023.nc")
OUTD = ("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
        "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY")
KJ_BOX = (35, 50, 120, 145)     # pathway-1 circulation index (Z200_KJ)
EA_BOX = (30, 40, 100, 120)     # pathway-2 circulation index (Z200_EA)
KJ_HFD_BOX = (33, 45, 126, 146) # Korea-Japan HFD region
SEC_HFD_BOX = (20, 35, 95, 122) # SE-China HFD region
DOM_LAT = slice(80, 0)

def compute_waf(psi_anom, u_clim, v_clim, lats, lons, p_hPa):
    if lats[0] > lats[-1]:
        psi_anom = psi_anom[::-1]; u_clim = u_clim[::-1]; v_clim = v_clim[::-1]
        lats_asc = lats[::-1]; flipped = True
    else:
        lats_asc = lats; flipped = False
    ny, nx = psi_anom.shape
    lat_r = np.deg2rad(lats_asc); lon_r = np.deg2rad(lons)
    coslat = np.maximum(np.cos(lat_r)[:, None] * np.ones((ny, nx)), 0.1)
    dy = np.gradient(lat_r) * a_earth; dx = np.gradient(lon_r) * a_earth * coslat
    dpx = np.gradient(psi_anom, axis=1) / dx; dpy = np.gradient(psi_anom, axis=0) / dy[:, None]
    dpxx = np.gradient(dpx, axis=1) / dx; dpyy = np.gradient(dpy, axis=0) / dy[:, None]
    dpxy = np.gradient(dpx, axis=0) / dy[:, None]
    spd = np.sqrt(u_clim**2 + v_clim**2) + 1e-10
    pc = (p_hPa / 1000.0) * coslat / (2.0 * spd)
    Fx = pc * (u_clim * (dpx**2 - psi_anom * dpxx) + v_clim * (dpx * dpy - psi_anom * dpxy))
    Fy = pc * (u_clim * (dpx * dpy - psi_anom * dpxy) + v_clim * (dpy**2 - psi_anom * dpyy))
    if flipped: Fx = Fx[::-1]; Fy = Fy[::-1]
    Fx = np.where(np.isfinite(Fx), Fx, 0); Fy = np.where(np.isfinite(Fy), Fy, 0)
    mag = np.sqrt(Fx**2 + Fy**2); vm = mag[mag > 0]
    if len(vm):
        cap = np.nanpercentile(vm, 99)
        Fx = np.where(mag > cap, Fx * cap / mag, Fx); Fy = np.where(mag > cap, Fy * cap / mag, Fy)
    return Fx, Fy

def z_to_psi(z, lats):
    f = 2 * OMEGA * np.sin(np.deg2rad(lats))[:, None]
    f = np.where(np.abs(f) < 1e-6, np.sign(f) * 1e-6, f)
    return np.where(np.isfinite(G * z / f), G * z / f, 0)

xstd = YEARS - YEARS.mean()
def dt(a):  # detrend along year axis (1-D or nD with axis0=year)
    if a.ndim == 1:
        return a - np.polyval(np.polyfit(xstd, a, 1), xstd)
    b = np.polyfit(xstd, a.reshape(N, -1), 1)
    return a - (np.outer(xstd, b[0]) + b[1]).reshape(a.shape)
def std(a): d = dt(a); return (d - d.mean()) / d.std()

# ---- Load JA fields ----
print("Loading JA Z200/U200/V200/Z850 ...", flush=True)
z2, u2, v2, z8 = [], [], [], []
for y in YEARS:
    ds = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    s = dict(latitude=DOM_LAT, time=slice(f"{y}-07-01", f"{y}-08-31"))
    z2.append((ds["z"].sel(level=200, **s).mean("time") / G).values)
    u2.append(ds["u"].sel(level=200, **s).mean("time").values)
    v2.append(ds["v"].sel(level=200, **s).mean("time").values)
    z8.append((ds["z"].sel(level=850, **s).mean("time") / G).values)
    lats = ds["z"].sel(latitude=DOM_LAT).latitude.values; lons = ds["longitude"].values
    ds.close(); print(y, end=" ", flush=True)
print()
z2, u2, v2, z8 = map(np.array, (z2, u2, v2, z8))
lonr = np.where(lons > 180, lons - 360, lons); od = np.argsort(lonr); lons = lonr[od]
z2 = z2[:, :, od]; u2 = u2[:, :, od]; v2 = v2[:, :, od]; z8 = z8[:, :, od]

def boxidx(field, box):
    la = (lats >= box[0]) & (lats <= box[1]); lo = (lons >= box[2]) & (lons <= box[3])
    w = np.cos(np.deg2rad(lats[la]))[:, None]
    return (field[:, la][:, :, lo] * w[None]).sum((1, 2)) / (w.sum() * lo.sum())

kj = boxidx(z2, KJ_BOX); ea = boxidx(z2, EA_BOX)
kj_s, ea_s = std(kj), std(ea)
# partial (unique) parts
kj_perp = std(dt(kj) - np.polyval(np.polyfit(ea_s, dt(kj), 1), ea_s))
ea_perp = std(dt(ea) - np.polyval(np.polyfit(kj_s, dt(ea), 1), kj_s))
print(f"\nr(KJ,EA) = {stats.pearsonr(dt(kj),dt(ea))[0]:+.3f}")

def reg_waf(idx_s, field=z2):
    reg = (dt(field) * idx_s[:, None, None]).mean(0)
    psi = z_to_psi(reg, lats)
    Fx, Fy = compute_waf(psi, u2.mean(0), v2.mean(0), lats, lons, 200.0)
    return reg, Fx, Fy

def origin_partition(Fx, Fy, tag):
    mag = np.sqrt(Fx**2 + Fy**2)
    def belt(la0, la1, lo0, lo1):
        la = (lats >= la0) & (lats <= la1); lo = (lons >= lo0) & (lons <= lo1)
        return float(np.nanmean(mag[la][:, lo]))
    midlat = belt(37, 55, 20, 125)      # Asian/European jet corridor upstream of EA
    tropic = belt(5, 27, 60, 150)       # tropical/subtropical monsoon belt
    frac_ext = midlat / (midlat + tropic)
    print(f"  {tag}: WAF midlat-jet={midlat:.4f}  tropical={tropic:.4f}  "
          f"extratropical-fraction={frac_ext:.2f}")
    return midlat, tropic, frac_ext

reg_kj, Fx_kj, Fy_kj = reg_waf(kj_s)
reg_ea, Fx_ea, Fy_ea = reg_waf(ea_s)
_, Fx_kjp, Fy_kjp = reg_waf(kj_perp)
_, Fx_eap, Fy_eap = reg_waf(ea_perp)

print("\n=== VERIFICATION: WAF energy origin (extratropical fraction) ===")
p1 = origin_partition(Fx_kj, Fy_kj, "P1 KJ (raw)     ")
p2 = origin_partition(Fx_ea, Fy_ea, "P2 EA (raw)     ")
p1p = origin_partition(Fx_kjp, Fy_kjp, "P1 KJ_perpEA    ")
p2p = origin_partition(Fx_eap, Fy_eap, "P2 EA_perpKJ    ")

# ---- HFD regional JA frequency + partial correlations ----
h = xr.open_dataset(HFD_NC)
tt = pd.to_datetime(h.time.values); ja = np.isin(tt.month, [7, 8])
freq = h["frequency"].isel(time=ja)
yrs_t = tt[ja].year
def hfd_region(box):
    la = (h.lat >= box[0]) & (h.lat <= box[1]); lo = (h.lon >= box[2]) & (h.lon <= box[3])
    sub = freq.sel(lat=h.lat[la], lon=h.lon[lo]).mean(("lat", "lon"), skipna=True).values
    return np.array([sub[yrs_t == y].sum() for y in YEARS])
hfd_kj = hfd_region(KJ_HFD_BOX); hfd_sec = hfd_region(SEC_HFD_BOX)
h.close()

def pcorr(a, b, c):  # partial corr of a,b controlling c (all detrended)
    a, b, c = dt(a), dt(b), dt(c)
    ra = a - np.polyval(np.polyfit(c, a, 1), c)
    rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return stats.pearsonr(ra, rb)
r_kj = stats.pearsonr(dt(kj), dt(hfd_kj)); pr_kj = pcorr(kj, hfd_kj, ea)
r_ea = stats.pearsonr(dt(ea), dt(hfd_sec)); pr_ea = pcorr(ea, hfd_sec, kj)
# cross terms: does each circ index predict the OTHER region? (should weaken)
xr_kj = pcorr(kj, hfd_sec, ea); xr_ea = pcorr(ea, hfd_kj, kj)
print("\n=== VERIFICATION: independent impact (partial correlations) ===")
print(f"  KJ_HFD  ~ Z200_KJ : r={r_kj[0]:+.3f}(p={r_kj[1]:.3f})  | controlling EA: r={pr_kj[0]:+.3f}(p={pr_kj[1]:.3f})")
print(f"  SEC_HFD ~ Z200_EA : r={r_ea[0]:+.3f}(p={r_ea[1]:.3f})  | controlling KJ: r={pr_ea[0]:+.3f}(p={pr_ea[1]:.3f})")
print(f"  cross  KJ_z~SEC_HFD|EA: r={xr_kj[0]:+.3f}(p={xr_kj[1]:.3f})   EA_z~KJ_HFD|KJ: r={xr_ea[0]:+.3f}(p={xr_ea[1]:.3f})")

# ============================ FIGURE 2 ============================
proj = ccrs.PlateCarree(); LON2, LAT2 = np.meshgrid(lons, lats)
fig = plt.figure(figsize=(15, 8.5))
gs = fig.add_gridspec(2, 3, width_ratios=[3.1, 3.1, 1.25], hspace=0.22, wspace=0.16)
C_P1, C_P2 = "#1565C0", "#C62828"

def mapax(gspec, reg, Fx, Fy, box, boxc, title, jet=True):
    ax = fig.add_subplot(gspec, projection=proj)
    ax.set_extent([-120, 178, 0, 78], crs=proj)
    ax.coastlines(lw=0.4, color="0.4"); ax.add_feature(cfeature.BORDERS, lw=0.15, edgecolor="0.75")
    lv = np.linspace(-28, 28, 15)
    cf = ax.contourf(LON2, LAT2, reg, levels=lv, cmap="RdBu_r", extend="both", transform=proj)
    if jet:
        ax.contour(LON2, LAT2, u2.mean(0), levels=[25, 35], colors="green", linewidths=0.7,
                   linestyles="-", transform=proj)
    st = 4
    ax.quiver(LON2[::st, ::st], LAT2[::st, ::st], Fx[::st, ::st], Fy[::st, ::st],
              scale=7, width=0.0020, color="k", transform=proj, zorder=6)
    ax.add_patch(Rectangle((box[2], box[0]), box[3]-box[2], box[1]-box[0], fill=False,
                 ec=boxc, lw=2.2, zorder=8, transform=proj))
    gl = ax.gridlines(draw_labels=True, lw=0.2, color="0.9"); gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {"size": 8}; gl.ylabel_style = {"size": 8}
    ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left")
    return ax, cf

# (a) Pathway 1
axa, cfa = mapax(gs[0, 0], reg_kj, Fx_kj, Fy_kj, KJ_BOX, C_P1,
    "(a) Pathway 1 — Korea-Japan high\n    Z200 reg on KJ + WAF: mid-latitude jet wave train")
axa.annotate("", xy=(120, 46), xytext=(-40, 44),
             arrowprops=dict(arrowstyle="->", color=C_P1, lw=2.2, alpha=0.5), transform=proj)
axa.text(-55, 60, "Euro-Atlantic /\nEurasian jet", color=C_P1, fontsize=9, fontweight="bold", transform=proj)
# (b) Pathway 2
axb, cfb = mapax(gs[1, 0], reg_ea, Fx_ea, Fy_ea, EA_BOX, C_P2,
    "(b) Pathway 2 — SE-China high\n    Z200 reg on EA + WAF: tropical/monsoon source")
axb.text(70, 12, "tropical /\nmonsoon belt", color=C_P2, fontsize=9, fontweight="bold", transform=proj)
# shared colorbar for maps
cax = fig.add_axes([0.13, 0.05, 0.42, 0.015])
plt.colorbar(cfa, cax=cax, orientation="horizontal", label="Z200 regression (m per σ)")

# (c) partialled maps stacked (unique part) -- middle column
axc, cfc = mapax(gs[0, 1], reg_waf(kj_perp)[0], Fx_kjp, Fy_kjp, KJ_BOX, C_P1,
    "(c) Pathway 1 UNIQUE (KJ ⊥ EA)\n    still mid-latitude jet origin")
axd, cfd = mapax(gs[1, 1], reg_waf(ea_perp)[0], Fx_eap, Fy_eap, EA_BOX, C_P2,
    "(d) Pathway 2 UNIQUE (EA ⊥ KJ)\n    still tropical origin")

# (e) origin-partition bar
axe = fig.add_subplot(gs[0, 2])
labels = ["P1", "P2", "P1⊥", "P2⊥"]
ext = [p1[2], p2[2], p1p[2], p2p[2]]
cols = [C_P1, C_P2, C_P1, C_P2]
axe.bar(labels, [e*100 for e in ext], color=cols, alpha=0.85, edgecolor="k", lw=0.6)
axe.axhline(50, ls="--", color="0.5", lw=1)
axe.set_ylabel("extratropical\nWAF energy (%)", fontsize=9.5)
axe.set_ylim(0, 100); axe.set_title("(e) energy origin", fontsize=10.5, fontweight="bold", loc="left")
axe.tick_params(labelsize=9)
axe.text(0.5, 92, "mid-lat jet", fontsize=8, color="0.3", ha="center", transform=axe.transAxes)
axe.text(0.5, 8, "tropics", fontsize=8, color="0.3", ha="center", transform=axe.transAxes)

# (f) partial-correlation bar
axf = fig.add_subplot(gs[1, 2])
names = ["KJ_HFD\n~KJ|EA", "SEC_HFD\n~EA|KJ"]
vals = [pr_kj[0], pr_ea[0]]; ps = [pr_kj[1], pr_ea[1]]
bars = axf.bar(names, vals, color=[C_P1, C_P2], alpha=0.85, edgecolor="k", lw=0.6)
for b, pv in zip(bars, ps):
    axf.text(b.get_x()+b.get_width()/2, b.get_height()+0.02, "*" if pv < 0.05 else "ns",
             ha="center", fontsize=11, fontweight="bold")
axf.axhline(0, color="k", lw=0.6)
axf.set_ylabel("partial r", fontsize=9.5); axf.set_ylim(0, max(vals)*1.3)
axf.set_title("(f) independent impact", fontsize=10.5, fontweight="bold", loc="left")
axf.tick_params(labelsize=8)

fig.suptitle("Figure 2. Two flash-drought pathways with distinct dynamical origins  (JA 1982-2023)",
             fontsize=13.5, fontweight="bold", y=0.98)
out = f"{OUTD}/Fig2_TwoPathways_Origins.png"
plt.savefig(out, dpi=170, bbox_inches="tight"); print("\nSAVED", out, flush=True)
