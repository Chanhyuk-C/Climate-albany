import pandas as pd, numpy as np, xarray as xr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import roc_auc_score, brier_score_loss

D = pd.read_csv("VOE_VON_corrected_pentad_diagnostics.csv", parse_dates=["date"])
D = D.sort_values(["year", "date"]).reset_index(drop=True)
D["end_date"] = D.date + pd.Timedelta(days=4)
D["pentad"] = D.groupby("year").cumcount()
D["trend"] = D.year - D.year.mean()
hp = ("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
      "003.Heatwave_Prcp/000.data/02.For_Satellite/"
      "ERA5-land_RZ_pentad_Flash_drought_19802025.nc")
h = xr.open_dataset(hp).HFD.sel(time=slice("1982", "2023"))
tt = pd.to_datetime(h.time.values); mask = (tt.month >= 7) & (tt.month <= 8)
h = h.isel(time=mask); tt = tt[mask]
regions = {"SE China": (slice(25, 35), slice(105, 122), "voe"),
           "Korea": (slice(33, 38), slice(125, 130), "von_north"),
           "Japan": (slice(30, 40), slice(130, 142), "von_north")}
for rn, (la, lo, _) in regions.items():
    values = (h.sel(lat=la, lon=lo) > .5).mean(("lat", "lon")).values
    D = D.merge(pd.DataFrame({"end_date": tt, rn: values}),
                on="end_date", how="left")

rows = []; logo = LeaveOneGroupOut()
for rn, (_, _, predictor) in regions.items():
    threshold = D[rn].quantile(.67)
    target = (D[rn] >= threshold).astype(int)
    for lag in range(1, 7):
        lagged = D.groupby("year")[predictor].shift(lag)
        base = np.c_[np.sin(2*np.pi*D.pentad/12),
                     np.cos(2*np.pi*D.pentad/12), D.trend]
        full = np.c_[base, lagged]
        valid = np.isfinite(full).all(1) & np.isfinite(target)
        y = target[valid].values; groups = D.year[valid].values
        scores = []
        for X in [base[valid], full[valid]]:
            model = make_pipeline(StandardScaler(), LogisticRegression(
                class_weight="balanced", max_iter=2000))
            prob = cross_val_predict(model, X, y, groups=groups, cv=logo,
                                     method="predict_proba")[:, 1]
            scores.append((roc_auc_score(y, prob), brier_score_loss(y, prob)))
        rows.append([rn, lag*5, threshold, *scores[0], *scores[1],
                     scores[1][0]-scores[0][0]])
out = pd.DataFrame(rows, columns=["target", "lead_days", "threshold",
    "AUC_base", "Brier_base", "AUC_full", "Brier_full", "delta_AUC"])
out.to_csv("VOE_VON_HFD_LOYO_predictability.csv", index=False)
print(out[["target", "lead_days", "AUC_base", "AUC_full", "delta_AUC",
           "Brier_base", "Brier_full"]].round(3).to_string(index=False))

print("\nHigh-index event predictability:")
for name, target_col, predictors in [
        ("high VOE", "voe", ["sah_east", "wnpsh_west"]),
        ("high VON", "von_north", ["sah_north_local", "wnp_north_local"])]:
    threshold = D[target_col].quantile(.67) if name == "high VOE" else 33.0
    target = (D[target_col] >= threshold).astype(int)
    for lag in range(1, 7):
        lagged = pd.concat([D.groupby("year")[p].shift(lag)
                            for p in predictors], axis=1)
        base = np.c_[np.sin(2*np.pi*D.pentad/12),
                     np.cos(2*np.pi*D.pentad/12), D.trend]
        full = np.c_[base, lagged]
        valid = np.isfinite(full).all(1)
        y = target[valid].values; groups = D.year[valid].values
        auc = []
        for X in [base[valid], full[valid]]:
            model = make_pipeline(StandardScaler(), LogisticRegression(
                class_weight="balanced", max_iter=2000))
            prob = cross_val_predict(model, X, y, groups=groups, cv=logo,
                                     method="predict_proba")[:, 1]
            auc.append(roc_auc_score(y, prob))
        print(f"{name:8s} {lag*5:2d}d: base={auc[0]:.3f}, "
              f"full={auc[1]:.3f}, delta={auc[1]-auc[0]:+.3f}")
