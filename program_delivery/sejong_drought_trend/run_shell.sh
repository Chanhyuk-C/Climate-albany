#!/usr/bin/env bash
# =====================================================================
#  세종대학교 가뭄 장기 추세 지표 산출 프로그램 - 실행 예시 스크립트
#  (기상위성센터 "프로그램 전달 요청사항 1. 예시명령어" 대응)
#
#  사용 예:
#    ./run_shell.sh                       # 기본값(config)으로 실행
#    ./run_shell.sh 20240101 met_agri_trend
#    ./run_shell.sh 20240101 flash_trend
# =====================================================================
set -euo pipefail

# 기준 산출 시각 (YYYYMMDD). 미지정 시 config의 tinit_tm 사용
TINIT_TM="${1:-20240101}"
# 산출물: met_agri_trend(기상·농업가뭄) | flash_trend(급성가뭄)
PRODUCT="${2:-met_agri_trend}"
PROP="${3:-./config/properties.ini}"

echo "[run] tinit_tm=${TINIT_TM}  product=${PRODUCT}  prop=${PROP}"

python run_drought_trend.py \
  --tinit_tm "${TINIT_TM}" \
  --product  "${PRODUCT}" \
  --prop     "${PROP}"

echo "[done] output written under [output].out_dir in ${PROP}"
