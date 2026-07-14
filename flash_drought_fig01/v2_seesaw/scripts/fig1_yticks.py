import sys
f = sys.argv[1]; s = open(f).read()

# insert common y-axis computation right after the sub-gridspec line
anchor = "        sub = GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[row, 1], hspace=.08)"
INSERT = anchor + '''
        _all = np.concatenate([d[f"regional__{rn}__{metric}"] for rn in REGION_ORDER])
        _step = 0.3
        _top = float(np.ceil(np.nanmax(_all) / _step) * _step)
        _yticks = np.arange(0.0, _top + 1e-9, _step)
        _ylim_top = _top + _step'''
assert anchor in s and INSERT not in s
s = s.replace(anchor, INSERT)

# replace per-panel ylim with common ylim + ticks
OLD = '''            _lo = min(0.0, float(np.nanmin(x[good]))); _hi = float(np.nanmax(x[good]))
            a.set_ylim(_lo, _hi + (_hi - _lo) * 0.42)'''
NEW = '''            a.set_ylim(-0.03, _ylim_top)
            a.set_yticks(_yticks)'''
assert OLD in s
s = s.replace(OLD, NEW)

open(f, "w").write(s)
print("Fig1 (b): unified y-ticks (0,0.3,0.6,...) across regions")
