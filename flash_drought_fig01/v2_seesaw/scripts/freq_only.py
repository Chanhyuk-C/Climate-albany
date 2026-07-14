import sys
f = sys.argv[1]; s = open(f).read()

# 1) configs -> frequency only
OLD_CFG = '''    configs = [
        ("frequency", "HFD event frequency", "events decade$^{-1}$", "events yr$^{-1}$"),
        ("duration", "Mean event duration", "pentads event$^{-1}$ decade$^{-1}$", "pentads event$^{-1}$"),
        ("severity", "Mean event severity", r"$\\sigma$ event$^{-1}$ decade$^{-1}$", r"$\\sigma$ SM deficit event$^{-1}$"),
    ]'''
NEW_CFG = '''    configs = [
        ("frequency", "HFD event frequency", "events decade$^{-1}$", "events yr$^{-1}$"),
    ]'''
assert OLD_CFG in s, "configs not found"
s = s.replace(OLD_CFG, NEW_CFG)

# 2) figure + gridspec -> single row
OLD_FIG = '''    fig = plt.figure(figsize=(19, 15.5), facecolor="white")
    gs = fig.add_gridspec(3, 3, left=.045, right=.985, top=.925, bottom=.055,
                          hspace=.40, wspace=.20, width_ratios=[1.20, 1.13, .82])'''
NEW_FIG = '''    fig = plt.figure(figsize=(18, 5.8), facecolor="white")
    gs = fig.add_gridspec(1, 3, left=.045, right=.985, top=.72, bottom=.14,
                          hspace=.40, wspace=.20, width_ratios=[1.20, 1.13, .82])'''
assert OLD_FIG in s, "figure/gridspec not found"
s = s.replace(OLD_FIG, NEW_FIG)

# 3) suptitle -> frequency only + reposition
OLD_TTL = '''    fig.suptitle(
        "HFD definition: T2m anomaly > 1σ  AND  ET anomaly > 0  AND  root-zone SM < P40\\n"
        "Frequency = JA event onsets; duration = contiguous event length; severity = event-mean standardized 0–1 m SM deficit",
        fontsize=15, fontweight="bold", y=.985,
    )
    fig.text(.5, .942,'''
NEW_TTL = '''    fig.suptitle(
        "HFD definition: T2m anomaly > 1σ  AND  ET anomaly > 0  AND  root-zone SM < P40\\n"
        "Frequency = JA (Jul–Aug) event onsets per year",
        fontsize=15, fontweight="bold", y=.99,
    )
    fig.text(.5, .84,'''
assert OLD_TTL in s, "suptitle not found"
s = s.replace(OLD_TTL, NEW_TTL)

open(f, "w").write(s)
print("Fig1 -> frequency-only (1x3)")
