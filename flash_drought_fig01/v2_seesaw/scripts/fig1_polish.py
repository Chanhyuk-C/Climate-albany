import sys
f = sys.argv[1]; s = open(f).read()

# --- A) add linear_grid_trend before poisson_grid_trend ---
anchor = "def poisson_grid_trend(data, years, land):"
LIN = '''def linear_grid_trend(data, years, land):
    """Ordinary least-squares (linear) trend per grid cell, slope per decade + FDR."""
    n, ny, nx = data.shape
    flat = data.reshape(n, -1)
    land_flat = land.ravel()
    slopes = np.full(flat.shape[1], np.nan, dtype=np.float32)
    pvals = np.full(flat.shape[1], np.nan, dtype=np.float32)
    x = years.astype(float)
    candidates = np.where(land_flat & (np.isfinite(flat).sum(axis=0) >= 10))[0]
    for idx in candidates:
        y = flat[:, idx]
        good = np.isfinite(y)
        if good.sum() < 10:
            continue
        r = stats.linregress(x[good], y[good])
        slopes[idx] = r.slope * 10.0
        pvals[idx] = r.pvalue
    slopes = slopes.reshape(ny, nx)
    pvals = pvals.reshape(ny, nx)
    return slopes, pvals, fdr_bh(pvals, 0.05)


'''
assert anchor in s
s = s.replace(anchor, LIN + anchor, 1)

# --- B) use linear trend for the frequency map (build + cache-reload) ---
s = s.replace("trends[metric] = poisson_grid_trend(annual[metric], YEARS, land)",
              "trends[metric] = linear_grid_trend(annual[metric], YEARS, land)")
s = s.replace('tr, pv, fdr = poisson_grid_trend(d["annual_frequency"], d["years"], d["land"].astype(bool))',
              'tr, pv, fdr = linear_grid_trend(d["annual_frequency"], d["years"], d["land"].astype(bool))')

# --- C) map block: nice colorbar ticks + "linear trend" title ---
OLD_MAP = '''        trend = d[f"trend_{metric}"]
        fdr = d[f"fdr_{metric}"].astype(bool)
        land = d["land"].astype(bool)
        vals = np.abs(trend[land & np.isfinite(trend) & (trend != 0)])
        vmax = np.nanpercentile(vals, 97.5) if vals.size else 1.0
        vmax = max(float(vmax), 1e-6)
        levels = np.linspace(-vmax, vmax, 17)

        ax = fig.add_subplot(gs[row, 0], projection=MAP_PROJ)
        setup_map(ax)
        cmap = "RdBu_r" if metric != "severity" else "BrBG_r"
        cf = ax.contourf(d["lons"], d["lats"], trend, levels=levels, cmap=cmap,
                         extend="both", transform=DATA_CRS, zorder=1)
        yy, xx = np.where(fdr)
        keep = (yy % 2 == 0) & (xx % 2 == 0)
        ax.scatter(d["lons"][xx[keep]], d["lats"][yy[keep]], s=2.2, c="k",
                   alpha=.65, transform=DATA_CRS, zorder=7, linewidths=0)
        ax.set_title(f"({next(letters)}) {title}: Sen trend", loc="left", fontweight="bold", pad=4)
        cb = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=.08, fraction=.05)
        cb.set_ticks(np.linspace(-vmax, vmax, 5))
        cb.formatter = mticker.FormatStrFormatter("%.2f")
        cb.update_ticks()
        cb.set_label(map_unit, labelpad=1)
        cb.ax.tick_params(labelsize=11, length=2)'''
NEW_MAP = '''        trend = d[f"trend_{metric}"]
        fdr = d[f"fdr_{metric}"].astype(bool)
        land = d["land"].astype(bool)
        vals = np.abs(trend[land & np.isfinite(trend) & (trend != 0)])
        raw = float(np.nanpercentile(vals, 97.5)) if vals.size else 1.0
        _nice = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0])
        vmax = float(_nice[np.searchsorted(_nice, max(raw, 1e-3))]) if raw <= _nice[-1] else float(np.ceil(raw))
        levels = np.linspace(-vmax, vmax, 17)

        ax = fig.add_subplot(gs[row, 0], projection=MAP_PROJ)
        setup_map(ax)
        cmap = "RdBu_r" if metric != "severity" else "BrBG_r"
        cf = ax.contourf(d["lons"], d["lats"], trend, levels=levels, cmap=cmap,
                         extend="both", transform=DATA_CRS, zorder=1)
        yy, xx = np.where(fdr)
        keep = (yy % 2 == 0) & (xx % 2 == 0)
        ax.scatter(d["lons"][xx[keep]], d["lats"][yy[keep]], s=2.2, c="k",
                   alpha=.65, transform=DATA_CRS, zorder=7, linewidths=0)
        ax.set_title(f"({next(letters)}) {title}: linear trend", loc="left", fontweight="bold", pad=4)
        cb = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=.08, fraction=.05)
        cb.set_ticks(np.linspace(-vmax, vmax, 5))
        cb.formatter = mticker.FormatStrFormatter("%.1f")
        cb.update_ticks()
        cb.set_label(map_unit, labelpad=1)
        cb.ax.tick_params(labelsize=11, length=2)'''
assert OLD_MAP in s, "map block not found"
s = s.replace(OLD_MAP, NEW_MAP)

# --- D) regional series: linear slope + headroom + moved text ---
OLD_TS = '''            good = np.isfinite(x)
            slope = stats.theilslopes(x[good], years[good]).slope
            intercept = np.nanmedian(x[good] - slope * years[good])
            a.plot(years, intercept + slope * years, color="k", lw=1.1, ls="--")
            a.axvline(split_year + .5, color="#E68613", lw=1.0, ls=":")
            rec = stat_df[(stat_df.region == rn) & (stat_df.metric == metric)].iloc[0]
            sig = "*" if rec.block_bootstrap_p < .05 else ""
            a.text(.01, .88, rn, transform=a.transAxes, color=color, fontweight="bold", va="top")
            a.text(.99, .88, f"{rec.sen_per_decade:+.2f}/dec{sig}", transform=a.transAxes,
                   ha="right", va="top", fontsize=11)'''
NEW_TS = '''            good = np.isfinite(x)
            lin = stats.linregress(years[good], x[good])
            a.plot(years, lin.intercept + lin.slope * years, color="k", lw=1.1, ls="--")
            a.axvline(split_year + .5, color="#E68613", lw=1.0, ls=":")
            rec = stat_df[(stat_df.region == rn) & (stat_df.metric == metric)].iloc[0]
            sig = "*" if rec.block_bootstrap_p < .05 else ""
            _lo = min(0.0, float(np.nanmin(x[good]))); _hi = float(np.nanmax(x[good]))
            a.set_ylim(_lo, _hi + (_hi - _lo) * 0.42)
            a.text(.01, .96, rn, transform=a.transAxes, color=color, fontweight="bold", va="top")
            a.text(.99, .96, f"{lin.slope * 10:+.2f}/dec{sig}", transform=a.transAxes,
                   ha="right", va="top", fontsize=11)'''
assert OLD_TS in s, "timeseries block not found"
s = s.replace(OLD_TS, NEW_TS)

# --- E) panel (b) title ---
s = s.replace('top_ax.set_title(f"({next(letters)}) Regional annual series"',
              'top_ax.set_title(f"({next(letters)}) Timeseries"')

# subtitle wording: "Map dots ..." keep; but "Sen" not referenced there.
open(f, "w").write(s)
print("Fig1 polished: linear trend, nice colorbar, moved trend text, Timeseries title")
