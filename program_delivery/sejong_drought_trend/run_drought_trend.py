#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
세종대학교 가뭄 장기 추세 지표 산출 프로그램 - 진입 스크립트 (스켈레톤)

산출물
  - met_agri_trend : 기상 및 농업가뭄 장기 추세 지표 (GK5 번호 40)
  - flash_trend    : 급성가뭄 장기 추세 지표        (GK5 번호 41)

특성
  - 언어/버전 : Python 3.9
  - 방식      : 통계·수치해석 (statsmodels 등), 딥러닝 미사용 / GPU 불필요
  - 입출력    : netCDF (.nc)

주의
  이 파일은 기상위성센터 전달용 "실행 진입점" 템플릿입니다.
  실제 산출 로직은 src/ 아래 모듈로 구현하고 아래 run_* 함수에서 호출하세요.
"""
import argparse
import configparser
import logging
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="가뭄 장기 추세 지표 산출 (met_agri_trend | flash_trend)"
    )
    p.add_argument("--tinit_tm", required=False,
                   help="기준 산출 시각 YYYYMMDD (미지정 시 config 값 사용)")
    p.add_argument("--product", choices=["met_agri_trend", "flash_trend"],
                   help="산출 대상 산출물 (미지정 시 config 값 사용)")
    p.add_argument("--prop", default="./config/properties.ini",
                   help="설정 파일 경로 (기본: ./config/properties.ini)")
    return p.parse_args()


def load_config(path: str, args: argparse.Namespace) -> configparser.ConfigParser:
    cfg = configparser.ConfigParser()
    if not Path(path).exists():
        sys.exit(f"[error] config not found: {path}")
    cfg.read(path, encoding="utf-8")
    # CLI 인자가 config 값보다 우선
    if args.tinit_tm:
        cfg.set("period", "tinit_tm", args.tinit_tm)
    if args.product:
        cfg.set("general", "product", args.product)
    return cfg


def run_met_agri_trend(cfg: configparser.ConfigParser) -> Path:
    """기상 및 농업가뭄 장기 추세 지표 산출.

    입력: 강수(SPI3), 토양수분 계열 + 재분석/관측/파생 자료
    처리: 기후평년 대비 표준화 지수 산출 -> pentad 시계열 -> 장기 추세(회귀) 산출
    출력: netCDF (지표장 + 추세 계수)
    """
    logging.info("run_met_agri_trend: TODO - src/ 모듈 연결")
    # from src.met_agri_trend import compute
    # return compute(cfg)
    raise NotImplementedError("src/met_agri_trend.py 구현 후 연결하세요.")


def run_flash_trend(cfg: configparser.ConfigParser) -> Path:
    """급성가뭄 장기 추세 지표 산출.

    입력: 잠재증발산(PET/Pe), 토양수분 급감 + 관련 자료
    처리: 급성가뭄 이벤트 판정 -> 발생빈도/강도 -> 장기 추세(회귀) 산출
    출력: netCDF (지표장 + 추세 계수)
    """
    logging.info("run_flash_trend: TODO - src/ 모듈 연결")
    # from src.flash_trend import compute
    # return compute(cfg)
    raise NotImplementedError("src/flash_trend.py 구현 후 연결하세요.")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.prop, args)
    logging.basicConfig(
        level=getattr(logging, cfg.get("runtime", "log_level", fallback="INFO")),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    product = cfg.get("general", "product")
    tinit_tm = cfg.get("period", "tinit_tm")
    logging.info("start: product=%s tinit_tm=%s domain=%s cycle=%s",
                 product, tinit_tm,
                 cfg.get("general", "domain", fallback="KR"),
                 cfg.get("general", "cycle", fallback="pentad"))

    dispatch = {
        "met_agri_trend": run_met_agri_trend,
        "flash_trend": run_flash_trend,
    }
    out = dispatch[product](cfg)
    logging.info("done: output=%s", out)


if __name__ == "__main__":
    main()
