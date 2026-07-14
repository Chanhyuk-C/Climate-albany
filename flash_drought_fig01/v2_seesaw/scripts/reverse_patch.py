import sys
f = sys.argv[1]
s = open(f).read()

# ---- 1) MAP: revert climatological-mean block -> original Sen-trend block ----
NEW = '''        land = d["land"].astype(bool)
        if metric == "frequency":
            # frequency: Sen/Poisson trend map + FDR significance dots (well defined everywhere)
            field = d[f"trend_{metric}"]; fdr = d[f"fdr_{metric}"].astype(bool)
            vals = np.abs(field[land & np.isfinite(field) & (field != 0)])
            vmax = max(float(np.nanpercentile(vals, 97.5)) if vals.size else 1.0, 1e-6)
            levels = np.linspace(-vmax, vmax, 17); cmap = "RdBu_r"; extend = "both"
            ttl = f"({next(letters)}) {title}: Sen trend"; unit = map_unit
            ticks = np.linspace(-vmax, vmax, 5); show_dots = True
        else:
            # duration/severity: per-cell trend is ill-posed for rare events (zero-inflated
            # -> Sen slope ~0). Show the CLIMATOLOGICAL event-conditional mean instead.
            field = np.nanmean(d[f"annual_{metric}"], axis=0)
            vals = field[land & np.isfinite(field) & (field > 0)]
            vmax = max(float(np.nanpercentile(vals, 97.5)) if vals.size else 1.0, 1e-6)
            vmin = float(np.nanpercentile(vals, 2.5)) if vals.size else 0.0
            levels = np.linspace(vmin, vmax, 15)
            cmap = "YlOrRd" if metric == "duration" else "YlOrBr"; extend = "both"
            ttl = f"({next(letters)}) {title}: climatological mean"; unit = ylab
            ticks = np.linspace(vmin, vmax, 5); show_dots = False

        ax = fig.add_subplot(gs[row, 0], projection=MAP_PROJ)
        setup_map(ax)
        cf = ax.contourf(d["lons"], d["lats"], field, levels=levels, cmap=cmap,
                         extend=extend, transform=DATA_CRS, zorder=1)
        if show_dots:
            yy, xx = np.where(fdr)
            keep = (yy % 2 == 0) & (xx % 2 == 0)
            ax.scatter(d["lons"][xx[keep]], d["lats"][yy[keep]], s=2.2, c="k",
                       alpha=.65, transform=DATA_CRS, zorder=7, linewidths=0)
        ax.set_title(ttl, loc="left", fontweight="bold", pad=4)
        cb = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=.08, fraction=.05)
        cb.set_ticks(ticks)
        cb.formatter = mticker.FormatStrFormatter("%.2f")
        cb.update_ticks()
        cb.set_label(unit, labelpad=1)
        cb.ax.tick_params(labelsize=11, length=2)'''

OLD = '''        trend = d[f"trend_{metric}"]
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

assert NEW in s, "NEW (mean) map block not found"
s = s.replace(NEW, OLD)

# ---- 2) TIMESERIES: no-event years -> 0 (not NaN) for duration/severity ----
n = s.count("out=np.full(counts.shape[0], np.nan),")
s = s.replace("out=np.full(counts.shape[0], np.nan),", "out=np.zeros(counts.shape[0]),")

# ---- 3) subtitle back to trend wording ----
s = s.replace("Frequency-map dots: Mann–Kendall significant after BH-FDR (q=0.05); duration/severity maps show climatological mean",
              "Map dots: Mann–Kendall significant after BH-FDR (q=0.05)")

open(f, "w").write(s)
print(f"map reverted to trend; zero-filled {n} divide-blocks")
