# HANDOFF — v3 Storyline: "Remote trigger × Local amplifier" (L–A coupling)

> 목적: v2_seesaw(두 상층 반순환 원격경로 → HFD) 위에 **Land–Atmosphere coupling 축**을 얹어,
> flash drought 가속의 물리 동인을 규명하고 논문 impact를 확장한다.
> 이 문서는 서버측 Claude Code가 **컨텍스트 없이** 순차 실행하도록 작성된 지시서다.

---

## 0. 핵심 프레임 (한 문장)

동아시아 여름 flash drought는 **더 빈번**할 뿐 아니라 **더 빠르게 발달(onset 가속)** 하며,
이 가속은 (1) 두 독립적 상층 반순환 원격경로가 점화하고, (2) L–A coupling이 서로 다른 leg로 증폭하며,
(3) coupling 효율 자체가 1982–2023 강화되어 왔다 — 이는 평균 온난화로 설명되지 않는 구조적 변화다.

**차별화 핵심**: "동아시아 coupling 증가"는 이미 선행연구(npj 2022, s41612-022-00325-8)가 선점.
우리의 novelty는 **두 원격 순환 경로가 각각 다른 coupling leg를 점화**한다는 remote-trigger×local-amplifier 결합.

---

## 1. 데이터 인벤토리 (기존 스크립트에서 확인된 실제 경로)

```
BASE = /data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought
WORK = {BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw

# HFD (pentad, boolean) — 3 products
{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc
{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/JULES_RZ_pentad_Flash_drought_19802025.nc
{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/GLEAM_RZ_pentad_Flash_drought_19802024.nc

# Root-zone soil moisture (pentad)
/data1/backup/ChanhyukChoi/005.ERA5-land/pentad/ERA5-Land_swvl_pentad_19802025.nc

# ERA5 daily pressure-level (Z, U, V) — teleconnection
/data1/ERA5/pressure_level/daily_1.0/000.priors/ERA5davg_{year}.nc

# ERA5 single-level monthly (OLR 등)
/data1/ERA5/single_level/monthly_1.0/<variable>/ERA5m_{year}{mm}.nc
```

### ⚠️ Step 0 선행 확인 (분석 시작 전 반드시)
L–A coupling 계산에 **추가 변수**가 필요하다. 아래를 먼저 확인/수집:
- **잠열/증발산 (LE 또는 ET)**, **현열 (SH)** — ERA5-Land `slhf`,`sshf` (pentad 집계 필요)
- **VPD** — T2m + dewpoint(`d2m`)로 산출, 또는 `vpd` 직접
- **순복사 / 하향단파** — 고기압→맑은하늘 경로 검증용 (`ssr`,`str` 또는 `mtnlwrf` 계열)
확인 명령 예: `ls /data1/backup/ChanhyukChoi/005.ERA5-land/pentad/` 및 ERA5 single-level 목록.
없으면 monthly→pentad 재집계 스크립트를 먼저 작성. **여기서 막히면 사용자에게 변수 위치를 질문할 것.**

---

## 2. 재사용할 기존 인프라 (새로 짜지 말 것)

`WORK/scripts/plot_Fig1_HFD_Characteristics_robust.py` 안에 검증된 통계 루틴이 이미 있다:
- Sen slope + Mann–Kendall + **Benjamini–Hochberg FDR** (지도 유의성)
- **5년 이동블록 부트스트랩** (권역 추세 신뢰구간/ p)
- **Pettitt** 객관적 변점
- cosine-latitude 가중 land-only 권역평균
- `region_subset`, `load_hfd`, onset 카운팅 로직

`WORK/scripts/plot_Fig2_Seesaw_TwoPathways.py` 안에:
- `dt()` detrend, `stdz()`, **`pcorr()` 부분상관**, `boxidx()` 박스지수, `compute_waf()` WAF, `regmap()` 회귀장
- 박스 정의: `KJ_BOX=(36,50,116,136)`, `EA_BOX=(24,36,111,131)`, `KJ_HFD_BOX=(33,45,126,146)`, `SEC_HFD_BOX=(20,35,95,122)`

→ 신규 스크립트는 위 함수들을 `import` 하거나 복사해 **동일 통계 관행**을 유지한다.
→ 기간은 **1982–2023으로 통일**(teleconnection과 일치), Fig1만 2025까지 쓰던 것도 2023으로 맞춰 재계산.

---

## 3. 순차 실행 계획 (Phase 순서대로)

### PHASE A — Onset-rate 기반 HFD 재정의 (기존 Fig1 교체) ★먼저
**왜 먼저**: 이후 모든 coupling 분석이 "onset 속도"를 종속변수로 쓰므로 정의부터 확정.
1. `diag_onset_rate.py` 신규 작성.
   - RZSM(또는 SESR) pentad 백분위 시계열에서 **급락률 기반 flash drought** 검출:
     기준 예) 40th→20th percentile 하락이 **≤4 pentad**, 최종 P20 이하 유지 ≥2 pentad (Ford & Labosier / Qing&Wang 방식).
   - 산출: 권역별 연간 (i) onset 빈도, (ii) **평균 onset rate = ΔP/Δpentad**, (iii) onset time 분포.
2. 기존 T2m>1σ 정의와 **민감도 비교표** 생성 (정의 교체가 결과를 뒤엎지 않음을 입증).
3. **T2m detrend 버전**도 함께 계산 → 빈도 추세 중 순수 온난화 기여 분해.
- **Deliverable**: `Fig1_v3_onsetrate.png` (권역별 onset-rate 추세, Sen+MK+FDR), `Fig1_onsetdef_sensitivity.csv`, `FigS_T2mDetrend_decomposition.png`
- **가설 검증**: 빈도 추세는 온난화로 상당 부분 설명되나 **onset rate(발달속도)는 유의 가속** → "faster, not just more".

### PHASE B — L–A coupling 지표 구축 + 강화 추세 (신규 Fig4)
1. `compute_coupling.py` 신규 작성 — **Dirmeyer two-legged**:
   - Terrestrial leg: `σ(SM) · d(LE 또는 SH)/d(SM)` (pentad, JA, 권역/격자)
   - Atmospheric leg: `d(VPD 또는 T2m)/d(SH)`
   - Two-legged product = terrestrial × atmospheric
   - 간편 프록시 병기: JA pentad **SM–VPD 회귀기울기/상관** (Zhou 2019식)
   - **3 products(ERA5-Land/JULES/GLEAM) 교차검증** — FigS1과 동일 관행.
2. coupling strength의 **1982–2023 Sen slope + MK + FDR** (Fig1 인프라 재사용).
3. **권역별 leg 분해**: 남중국=atmospheric leg 주도 가설 vs 한일=terrestrial leg 주도 가설 → npj2022 재탕 아님을 증명.
- **Deliverable**: `Fig4_coupling_trend.png` (지도 추세 + 권역별 leg별 시계열), `Fig4_coupling_regional_metrics.csv`
- **가설 검증**: coupling strength가 HFD onset-rate와 **동일 부호로 유의 증가**, 권역별 지배 leg 상이.

### PHASE C — Teleconnection이 coupling을 점화하는가 (매개분석, Fig3 확장)
1. `mediation_teleconn_coupling_hfd.py` 신규.
   - 조건부 합성: `Z200_KJ`(및 `Z200_EA`) 상위 33% vs 하위 33% 해의 **coupling strength / VPD / 순복사 / SH** 차이 합성.
   - **매개 경로 분해**: 간접효과 `Z200 → coupling → HFD_onset`.
     `pcorr()`로 (a) Z200–HFD 총효과, (b) coupling 통제시 직접효과, (c) 차이=매개분 산출.
2. 고기압→맑은하늘→순복사↑→atmospheric leg 점화의 **물리 체인** 합성도(순복사·SW·subsidence).
- **Deliverable**: `Fig3_v3_mediation.png`, `Fig3_mediation_pathcoef.csv`
- **가설 검증**: 원격신호의 HFD-onset 효과가 상당분 coupling을 **경유**(간접효과 유의).

### PHASE D — 프레임 방어용 보조분석 (Supplementary)
1. **박스 자의성 방어**: v1_eof 대응(박스지수 ↔ EOF r=0.83/0.58) 그림 + `Table_T4` 위도민감도 + `Table_T2` 임계값 12조합.
2. **eddy-Z200 robustness**: `Z200_EA`를 **동서평균/열대평균 제거(eddy)** 로 재정의해 결과 유지 확인 (열대 광역 두께신호 오염 배제).
3. **SST 예측인자 nested-LOYO**: 각 LOYO fold **안에서** 예측인자 재선택 → selection bias 방어. sweep 후보수 명시 + FDR.
4. Fig1(d) compound를 **detrended 기준**으로 재계산(트렌드 아티팩트 제거).
- **Deliverable**: `FigS_*` 세트, 각 CSV.

### PHASE E — (선택, top-tier) 인과 검증
- offline SM 고정 실험 또는 LBM 강제실험으로 "coupling 차단 시 onset 감속" 정량화.
- 여력/시간 부족 시 **GLEAM vs ERA5-Land coupling 차이 기반 관측 sensitivity**로 대체.

---

## 4. 최종 그림 구성(목표)

| Fig | 내용 | 유래 |
|---|---|---|
| 1 | **Onset-rate** HFD 추세 + coupling 추세 병치 | PHASE A |
| 2 | 두 반순환 모드 + 연직구조 + 원격기원(WAF/OLR) | v2 유지 |
| 3 | 경로별 HFD + **coupling 매개** | v2 + PHASE C |
| 4 | Two-legged coupling 강화, 권역별 leg 차이 | **PHASE B (신규)** |
| 5 | SST 선행예측 (nested-LOYO) | v2 + PHASE D-3 |
| S | EOF대응·eddy-Z200·onset정의·T2m분해·compound재계산·(LBM) | PHASE D/E |

---

## 5. 실행 순서 요약 (체크리스트)

- [ ] **Step 0**: coupling용 변수(LE/SH/VPD/순복사) 존재 확인 → 없으면 재집계 or 사용자 질문
- [ ] **A**: onset-rate 정의 확정 + T2m-detrend 분해 → Fig1 교체
- [ ] **B**: two-legged coupling 지표 + 강화추세 + 권역 leg 분해 → Fig4 신규
- [ ] **C**: teleconnection→coupling→HFD 매개분석 → Fig3 확장
- [ ] **D**: 방어 보조분석(EOF대응·eddy-Z200·nested-LOYO·compound재계산)
- [ ] **E**: (선택) 인과실험
- [ ] 전체 기간 1982–2023 통일, 박스·n 일치, 정량주장은 빈도 아닌 **onset-rate·coupling** 중심

## 6. 주의사항 (심사 방어)
- "independence proven"→"largely independent (r=0.28, p>0.05), selective control by partial corr"로 표현 완화.
- duration/severity는 자료의존적(FigS1 ρ=0.05~0.76) → 정량주장은 **frequency/onset-rate**에 한정.
- 모든 신규 지도추세에 **FDR**, 권역추세에 **블록부트스트랩** 필수(기존 관행 유지).
- coupling 지표는 반드시 **3 products 교차검증** + **detrended** 버전 병기.
