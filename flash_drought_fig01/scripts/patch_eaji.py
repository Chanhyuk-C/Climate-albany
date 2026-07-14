#!/usr/bin/env python3
path = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
        '004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/'
        'scripts/fig_iod_enso_lead_predictability.py')

with open(path) as f:
    content = f.read()

# 1. EAJI 계산 블록 추가
OLD1 = ("ze_dt = detrend_1d(YEARS.astype(float), ze)\n"
        "print(f'  ZE valid: {np.sum(np.isfinite(ze))}/{N}', flush=True)\n\n"
        "# ============================================================\n"
        "# 2.  Jet Latitude (JA, detrended)")

NEW1 = ("ze_dt = detrend_1d(YEARS.astype(float), ze)\n"
        "print(f'  ZE valid: {np.sum(np.isfinite(ze))}/{N}', flush=True)\n\n"
        "# ============================================================\n"
        "# 1b. EAJI  (JA, detrended)\n"
        "#     = U200(40-50N) - U200(30-40N) at 120-150E\n"
        "# ============================================================\n"
        "print('Computing EAJI (JA)...', flush=True)\n"
        "eaji = np.full(N, np.nan)\n"
        "for ki, y in enumerate(YEARS):\n"
        "    vals = []\n"
        "    for mo in [7, 8]:\n"
        "        fp = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'\n"
        "        if not os.path.exists(fp): continue\n"
        "        ds   = xr.open_dataset(fp)\n"
        "        u200 = ds['u'].sel(level=200).squeeze().load()\n"
        "        lat  = u200.latitude.values; lon = u200.longitude.values\n"
        "        elon = (lon >= 120) & (lon <= 150)\n"
        "        nb   = (lat >= 40) & (lat <= 50)\n"
        "        sb   = (lat >= 30) & (lat <= 40)\n"
        "        wn   = np.cos(np.deg2rad(lat[nb]))\n"
        "        ws   = np.cos(np.deg2rad(lat[sb]))\n"
        "        vals.append(\n"
        "            np.average(u200.values[nb][:, elon].mean(axis=1), weights=wn) -\n"
        "            np.average(u200.values[sb][:, elon].mean(axis=1), weights=ws))\n"
        "        ds.close()\n"
        "    if vals: eaji[ki] = np.mean(vals)\n"
        "    if ki % 10 == 0: print(f'  EAJI {y}...', flush=True)\n"
        "eaji_dt = detrend_1d(YEARS.astype(float), eaji)\n"
        "print(f'  EAJI valid: {np.sum(np.isfinite(eaji))}/{N}', flush=True)\n\n"
        "# ============================================================\n"
        "# 2.  Jet Latitude (JA, detrended)")

assert OLD1 in content, 'Block 1 not found'
content = content.replace(OLD1, NEW1, 1)
print('Block 1 patched.')

# 2. TARGETS에 EAJI 추가
OLD2 = ("TARGETS = {\n"
        "    'Jet Lat': jet_lat_dt,\n"
        "    'ZE':      ze_dt,\n"
        "    'KJ HFD':  hfd_kj_dt,\n"
        "}")
NEW2 = ("TARGETS = {\n"
        "    'Jet Lat': jet_lat_dt,\n"
        "    'ZE':      ze_dt,\n"
        "    'EAJI':    eaji_dt,\n"
        "    'KJ HFD':  hfd_kj_dt,\n"
        "}")
assert OLD2 in content, 'Block 2 not found'
content = content.replace(OLD2, NEW2, 1)
print('Block 2 patched.')

# 3. Figure 1 subplot 3x3 -> 4x3, figsize 조정
OLD3 = "fig, axes = plt.subplots(3, 3, figsize=(16, 13), sharey=True)"
NEW3 = "fig, axes = plt.subplots(4, 3, figsize=(16, 17), sharey=True)"
assert OLD3 in content, 'Block 3 not found'
content = content.replace(OLD3, NEW3, 1)
print('Block 3 patched.')

# 4. TARGET_COLORS에 EAJI 추가
OLD4 = "TARGET_COLORS = {'Jet Lat': 'steelblue', 'ZE': 'darkgreen', 'KJ HFD': 'tomato'}"
NEW4 = "TARGET_COLORS = {'Jet Lat': 'steelblue', 'ZE': 'darkgreen', 'EAJI': 'darkorchid', 'KJ HFD': 'tomato'}"
assert OLD4 in content, 'Block 4 not found'
content = content.replace(OLD4, NEW4, 1)
print('Block 4 patched.')

with open(path, 'w') as f:
    f.write(content)
print('All patches applied successfully.')
