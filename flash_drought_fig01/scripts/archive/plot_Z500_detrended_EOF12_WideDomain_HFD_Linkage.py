#!/usr/bin/env python3
"""Detrended Z500 EOF1/EOF2 over 90-150E, 15-60N and HFD linkage."""
from plot_Z500_EOF12_WideDomain_HFD_Linkage import *
QUALITY_OUT = OUTDIR + "/FINAL_QUALITY"

YEAR1 = 2025
Z500_FILE = f"{BASE}/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"

MAP_BOXES = {
    "Korea": ([125, 130], [33, 38], "#0D47A1"),
    "Japan": ([130, 142], [30, 40], "#1B5E20"),
    "Mongolia": ([85, 110], [42, 50], "#333333"),
    "SE China": ([105, 122], [25, 35], "#B71C1C"),
}


def hfd_duration():
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds.HFD.sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load()
    ds.close()
    times = pd.to_datetime(hfd.time.values)
    ja = (times.month >= 7) & (times.month <= 8)
    hfd_ja = hfd.isel(time=ja)
    hfd_times = times[ja]
    years = np.arange(YEAR0, YEAR1 + 1)
    out = {}
    for rn, bx in REGIONS.items():
        h = hfd_ja.sel(lat=bx["lat"], lon=bx["lon"])
        vals = []
        for y in years:
            vals.append((h.isel(time=hfd_times.year == y).values > 0.5).sum(0).mean())
        out[rn] = np.asarray(vals, dtype=float)
    return years, out


def eof12():
    ds = xr.open_dataset(Z500_FILE)
    z = (ds.z.sel(time=slice(f"{YEAR0}", f"{YEAR1}"),
                 lat=slice(DOMAIN[2], DOMAIN[3]),
                 lon=slice(DOMAIN[0], DOMAIN[1])) / G).load()
    ds.close()
    t = pd.to_datetime(z.time.values)
    ja = (t.month >= 7) & (t.month <= 8)
    annual = z.isel(time=ja).groupby("time.year").mean("time").sel(year=slice(YEAR0, YEAR1))
    years = annual.year.values.astype(int)
    lats, lons = annual.lat.values, annual.lon.values
    x = annual.values.astype(float)
    clim = np.nanmean(x, axis=0)
    anom = x - clim

    # Remove linear trend at every grid point before EOF.
    nt, ny, nx = anom.shape
    detr = np.full_like(anom, np.nan)
    for j in range(ny):
        for i in range(nx):
            y = anom[:, j, i]
            m = np.isfinite(y)
            if m.sum() >= 3:
                sl, ic, *_ = stats.linregress(years[m], y[m])
                detr[m, j, i] = y[m] - (sl * years[m] + ic)
    flat = detr.reshape(nt, ny * nx)
    valid = np.isfinite(flat).all(axis=0)
    weights = np.sqrt(np.cos(np.deg2rad(lats)))[:, None] * np.ones((ny, nx))
    xw = flat[:, valid] * weights.reshape(ny * nx)[valid][None, :]
    xw -= xw.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(xw, full_matrices=False)

    pcs, pats, vfs = [], [], []
    for k in range(2):
        pc = u[:, k] * s[k]
        pc = (pc - pc.mean()) / pc.std(ddof=1)
        pat_flat = np.full(ny * nx, np.nan)
        for idx in np.where(valid)[0]:
            sl, *_ = stats.linregress(pc, flat[:, idx])
            pat_flat[idx] = sl
        pat = pat_flat.reshape(ny, nx)
        anchor = pat[(lats >= 33) & (lats <= 43)][:, (lons >= 115) & (lons <= 145)]
        if np.nanmean(anchor) < 0:
            pc *= -1
            pat *= -1
        pcs.append(pc)
        pats.append(pat)
        vfs.append((s[k] ** 2) / np.sum(s ** 2))
    return years, lats, lons, clim, np.asarray(pats), np.asarray(pcs), np.asarray(vfs)


def main():
    years, lats, lons, clim, pats, pcs, vfs = eof12()
    hy, hfd = hfd_duration()
    assert np.array_equal(years, hy)

    fig = plt.figure(figsize=(15.5, 12.0))
    gs = fig.add_gridspec(3, 2, left=0.055, right=0.985, top=0.965, bottom=0.065,
                          hspace=0.43, wspace=0.18,
                          height_ratios=[1.0, 0.82, 0.82])
    vmax = 24
    levels = np.linspace(-vmax, vmax, 17)

    for k in range(2):
        ax = fig.add_subplot(gs[0, k], projection=PROJ)
        setup_map(ax)
        if k > 0:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        cf = ax.contourf(lons, lats, pats[k], levels=levels, cmap=CMAP_DIV,
                         transform=PROJ, extend="both", zorder=2)
        ax.contour(lons, lats, pats[k], levels=np.arange(-24, 28, 8),
                   colors="#222222", linewidths=0.62, transform=PROJ, zorder=6)
        cs = ax.contour(lons, lats, clim, levels=[5880], colors="#8B1A1A",
                        linewidths=1.5, transform=PROJ, zorder=8)
        ax.clabel(cs, fmt={5880: "5880 gpm"}, fontsize=12, inline=True)
        for name, (lonb, latb, col) in MAP_BOXES.items():
            ax.add_patch(Rectangle((lonb[0], latb[0]), lonb[1] - lonb[0], latb[1] - latb[0],
                                   fill=False, lw=1.15, ec=col, transform=PROJ, zorder=9))
        ax.set_title(f"({chr(97+k)}) Detrended Z500 EOF{k+1} ({vfs[k]*100:.1f}%)",
                     loc="left", fontweight="bold", pad=5)
        cax = inset_axes(ax, width="76%", height="4.2%", loc="lower center",
                         bbox_to_anchor=(0, -0.145, 1, 1),
                         bbox_transform=ax.transAxes, borderpad=0)
        cb = fig.colorbar(cf, cax=cax, orientation="horizontal", extend="both")
        cb.set_ticks([-24, -12, 0, 12, 24])
        cb.set_label("Z500 anomaly (gpm)", fontsize=14, labelpad=1)
        cb.ax.tick_params(labelsize=14)

    for k in range(2):
        ax = fig.add_subplot(gs[1, k])
        pc = pcs[k]
        ax.bar(years, pc, color=np.where(pc >= 0, "#C62828", "#1565C0"),
               alpha=0.78, width=0.78)
        sm = pd.Series(pc, index=years).rolling(5, center=True, min_periods=2).mean()
        ax.plot(sm.index, sm.values, color="#111111", lw=2.0)
        ax.axhline(0, color="#888888", lw=0.75)
        ax.set_xlim(YEAR0 - 0.8, YEAR1 + 0.8)
        if k == 0:
            ax.set_ylabel("Standardized PC")
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        ax.set_title(f"({chr(99+k)}) Detrended PC{k+1}", loc="left",
                     fontweight="bold", pad=5)
        ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
        despine(ax)

    for k in range(2):
        ax = fig.add_subplot(gs[2, k])
        pc = pcs[k]
        ax.bar(years, pc, color=np.where(pc >= 0, "#C62828", "#1565C0"),
               alpha=0.36, width=0.78, label=f"PC{k+1}", zorder=1)
        for rn, col in [("Korea", RC["Korea"]), ("Japan", RC["Japan"])]:
            y = hfd[rn]
            yd = detrend(y, years)
            rr, pr = corr(pc, y)
            rd, pd_ = corr(pc, yd)
            zyd = zscore(yd)
            ax.plot(years, zyd, color=col, lw=2.2, marker="o", markersize=3.2,
                    markeredgewidth=0, label=f"{rn} dur. r={rr:.2f}/{rd:.2f}",
                    zorder=3)
        ax.axhline(0, color="#BBBBBB", lw=0.65)
        ax.set_xlim(YEAR0 - 0.8, YEAR1 + 0.8)
        ax.set_xlabel("Year")
        if k == 0:
            ax.set_ylabel("Detrended standardized value")
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        ax.set_title(f"({chr(101+k)}) Detrended PC{k+1} vs HFD duration", loc="left",
                     fontweight="bold", pad=5)
        ax.legend(loc="upper right", frameon=False, fontsize=14, handlelength=1.6)
        ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.55)
        despine(ax)

    for ext in ["png", "pdf"]:
        path = f"{QUALITY_OUT}/Fig_Z500_Detrended_EOF12_WideDomain_HFD_Linkage_1982_2025.{ext}"
        fig.savefig(path, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
