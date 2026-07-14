#!/usr/bin/env python3
"""Does the Korea-Japan pathway (P1) also feel the summer WNPSH?
And if so, is that WNPSH link INDEPENDENT of the SE-China pathway (P2)?
Regress Z500/Z850 on KJ & EA indices; correlate a WNPSH index (simple+partial);
PJ-pattern meridional check."""
import os
os.environ["OMP_NUM_THREADS"] = "2"; os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs, cartopy.feature as cfeature
from matplotlib.patches import Rectangle
import warnings; warnings.filterwarnings("ignore")

Y0, Y1 = 1982, 2023; YEARS = np.arange(Y0, Y1 + 1); N = len(YEARS); G = 9.80665
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
OUTD = ("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
        "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw/diagnostics")
KJ_BOX = (35, 50, 120, 145); EA_BOX = (30, 40, 100, 120)
WNPSH_BOX = (15, 25, 115, 150)         # classic WNPSH (Z500) index box
PJ_S = (10, 20, 120, 150); PJ_N = (30, 40, 130, 160)   # PJ meridional dipole (Z850)
xstd = YEARS - YEARS.mean()
def dt(a):
    if a.ndim == 1: return a - np.polyval(np.polyfit(xstd, a, 1), xstd)
    b = np.polyfit(xstd, a.reshape(N, -1), 1); return a - (np.outer(xstd, b[0]) + b[1]).reshape(a.shape)
def stdz(a): d = dt(a); return (d - d.mean()) / d.std()
def pcorr(a, b, c):
    a, b, c = dt(a), dt(b), dt(c)
    ra = a - np.polyval(np.polyfit(c, a, 1), c); rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return stats.pearsonr(ra, rb)

print("loading JA Z200/Z500/Z850 ...", flush=True)
z2, z5, z8 = [], [], []
for y in YEARS:
    ds = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    s = dict(latitude=slice(80, 0), time=slice(f"{y}-07-01", f"{y}-08-31"))
    z2.append((ds["z"].sel(level=200, **s).mean("time") / G).values)
    z5.append((ds["z"].sel(level=500, **s).mean("time") / G).values)
    z8.append((ds["z"].sel(level=850, **s).mean("time") / G).values)
    lats = ds["z"].sel(latitude=slice(80, 0)).latitude.values; lons = ds["longitude"].values
    ds.close()
z2, z5, z8 = map(np.array, (z2, z5, z8))
lonr = np.where(lons > 180, lons - 360, lons); od = np.argsort(lonr); lons = lonr[od]
z2 = z2[:, :, od]; z5 = z5[:, :, od]; z8 = z8[:, :, od]
def boxidx(f, b):
    la = (lats >= b[0]) & (lats <= b[1]); lo = (lons >= b[2]) & (lons <= b[3])
    w = np.cos(np.deg2rad(lats[la]))[:, None]
    return (f[:, la][:, :, lo] * w[None]).sum((1, 2)) / (w.sum() * lo.sum())
kj = boxidx(z2, KJ_BOX); ea = boxidx(z2, EA_BOX)
kj_s, ea_s = stdz(kj), stdz(ea)
wnpsh = boxidx(z5, WNPSH_BOX)                              # Z500 WNPSH index
pj = boxidx(z8, PJ_S) - boxidx(z8, PJ_N)                   # PJ meridional dipole (Z850)

print("\n============ WNPSH & PJ LINKAGE ============")
def rep(tag, a, b):
    r, p = stats.pearsonr(dt(a), dt(b)); print(f"  {tag:34s} r={r:+.3f} (p={p:.3f})")
rep("WNPSH(Z500) ~ KJ", wnpsh, kj); rep("WNPSH(Z500) ~ EA", wnpsh, ea)
r, p = pcorr(wnpsh, kj, ea); print(f"  WNPSH ~ KJ | controlling EA        r={r:+.3f} (p={p:.3f})")
r, p = pcorr(wnpsh, ea, kj); print(f"  WNPSH ~ EA | controlling KJ        r={r:+.3f} (p={p:.3f})")
rep("PJ dipole(Z850) ~ KJ", pj, kj); rep("PJ dipole(Z850) ~ EA", pj, ea)
r, p = pcorr(pj, kj, ea); print(f"  PJ ~ KJ | controlling EA           r={r:+.3f} (p={p:.3f})")

# ---- vertical structure of each high over its own box (200 vs 500 vs 850) ----
print("\n============ VERTICAL STRUCTURE (reg coeff of own-box Z on own index, m/sigma) ============")
def own(idx_s, field, box):
    reg = (dt(field) * idx_s[:, None, None]).mean(0)
    la = (lats >= box[0]) & (lats <= box[1]); lo = (lons >= box[2]) & (lons <= box[3])
    w = np.cos(np.deg2rad(lats[la]))[:, None]
    return float((reg[la][:, lo] * w).sum() / (w.sum() * lo.sum()))
print(f"  KJ high  Z200={own(kj_s,z2,KJ_BOX):5.1f}  Z500={own(kj_s,z5,KJ_BOX):5.1f}  Z850={own(kj_s,z8,KJ_BOX):5.1f}")
print(f"  EA high  Z200={own(ea_s,z2,EA_BOX):5.1f}  Z500={own(ea_s,z5,EA_BOX):5.1f}  Z850={own(ea_s,z8,EA_BOX):5.1f}")

# ---- figure: Z500 regression on KJ and EA ----
proj = ccrs.PlateCarree(); LO, LA = np.meshgrid(lons, lats)
def regm(field, idx):
    fd = dt(field); reg = (fd * idx[:, None, None]).mean(0); sd = fd.std(0); sd[sd == 0] = np.nan
    rr = reg / sd; t = rr * np.sqrt((N - 2) / (1 - rr**2)); return reg, 2 * stats.t.sf(np.abs(t), N - 2)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.3), subplot_kw={"projection": proj})
lv = np.linspace(-18, 18, 13)
for ax, idx, tag, bx, bc in [(axs[0], kj_s, "(a) Z500 on KJ (P1)", KJ_BOX, "#1565C0"),
                             (axs[1], ea_s, "(b) Z500 on EA (P2)", EA_BOX, "#C62828")]:
    reg, p = regm(z5, idx)
    ax.set_extent([60, 180, 0, 60], crs=proj); ax.coastlines(lw=0.4, color="0.4")
    cf = ax.contourf(LO, LA, reg, levels=lv, cmap="RdBu_r", extend="both", transform=proj)
    ax.scatter(LO[p < 0.05], LA[p < 0.05], s=0.5, c="k", alpha=0.3, transform=proj)
    for b, c, ls in [(bx, bc, "-"), (WNPSH_BOX, "green", "--")]:
        ax.add_patch(Rectangle((b[2], b[0]), b[3]-b[2], b[1]-b[0], fill=False, ec=c, lw=1.8, ls=ls, transform=proj))
    gl = ax.gridlines(draw_labels=True, lw=0.2, color="0.9"); gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {"size": 8}; gl.ylabel_style = {"size": 8}
    ax.set_title(tag + "   (green dashed = WNPSH box)", fontsize=10.5, fontweight="bold", loc="left")
    plt.colorbar(cf, ax=ax, shrink=0.75, pad=0.02, label="Z500 (m per σ)")
fig.suptitle("WNPSH (Z500) footprint of the two pathways  (JA 1982-2023)", fontsize=12.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])
out = f"{OUTD}/diag_WNPSH_two_pathways.png"; plt.savefig(out, dpi=160, bbox_inches="tight")
print("\nSAVED", out, flush=True)
