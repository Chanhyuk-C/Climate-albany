# 세종대학교 가뭄 장기 추세 지표 산출 프로그램 (전달 패키지)

기상위성센터 **프로그램 전달 요청사항(1~3)** 대응용 패키지 템플릿입니다.
아래 구조/실행법에 맞춰 실제 소스·샘플데이터를 채워 제출하세요.

## 산출물
| GK5 번호 | 산출물 | product 값 |
|---|---|---|
| 40 | 기상 및 농업가뭄 장기 추세 지표 | `met_agri_trend` |
| 41 | 급성가뭄 장기 추세 지표 | `flash_trend` |

- 담당기관: 세종대학교 / 책임담당자 우성호 / 실무담당자 최찬혁
- 개발기술: 위성기후자료를 이용한 가뭄 감시 및 활용 기술 개발
- 언어/버전: **Python 3.9** · 방식: **통계·수치해석**(statsmodels 등), **딥러닝 미사용 / GPU 불필요**
- 산출 도메인: 한반도 · 생산주기: pentad(5일)

## 폴더 구조
```
sejong_drought_trend/
├─ run_drought_trend.py     # 진입 스크립트 (argparse)
├─ run_shell.sh             # 예시 실행 명령어  ← 요청사항 1
├─ config/properties.ini    # 설정(경로/기간/도메인) 분리
├─ src/                     # 산출 알고리즘 소스 (실구현 채워넣기)
├─ sample/input/            # 입력 1 set          ← 요청사항 2
├─ sample/output/           # 출력 1 set          ← 요청사항 2
├─ requirements.txt         # 실행 환경           ← 요청사항 3
└─ README.md
```

## 1. 실행 스크립트 + 예시 명령어 (요청사항 1)
```bash
# 기본 설정으로 실행
./run_shell.sh

# 산출물/시각 지정 실행
./run_shell.sh 20240101 met_agri_trend
./run_shell.sh 20240101 flash_trend

# 파이썬 직접 실행
python run_drought_trend.py --tinit_tm 20240101 --product flash_trend --prop ./config/properties.ini
```
- 입력 경로·기간·도메인 등은 `config/properties.ini`로 분리했습니다(하드코딩 금지).
- 딥러닝 코드가 아니므로 학습/추론 소스코드 구분은 없으며, **통계·추세 산출 알고리즘 소스 전체**를 `src/`에 포함하면 됩니다.

## 2. 입력/출력 데이터 1 set (요청사항 2)
- `sample/input/` : 한 pentad 산출에 필요한 입력자료 한 벌(위성·재분석·관측·파생 `.nc`).
  - 전량 전달이 어려우면 **한반도 도메인·기간으로 잘라낸 최소 샘플**을 넣고, 원본은 별도 storage/FTP로 후속 제공.
- `sample/output/` : 위 입력으로 실제 산출한 결과 지표 한 벌(`.nc`).
- 입력 ↔ 출력이 **짝이 맞는 1 set**이어야 재현 정합성 검토가 가능합니다.
- (딥러닝 아님 → 학습/추론 각 1 set·모델파일 규정은 비적용)

## 3. 실행 환경 권장사항 (요청사항 3)
- Python **3.9**, 라이브러리 버전은 `requirements.txt` 참조.
  ```bash
  python -m venv venv && source venv/bin/activate
  pip install -r requirements.txt
  ```
- **GPU 불필요**(CPU 전용). 특정 nvcc/컴파일러 요구사항 없음.
- netCDF 처리를 위해 시스템에 libnetcdf/HDF5가 필요할 수 있습니다(설치 환경에 따라).

## 입력자료 유형 요약 (GK5 시트 R~U열과 일치)
- **위성자료 기반**: COMS(Aqua), GK2A, ESA CCI, SMAP, GPCP 1DD, GPM, KMA-GPM(SPI3), P-LSHv2
- **수치모델·재분석 기반**: GLDAS, ERA5-land, ERA5 GPCP
- **관측자료 기반**: ASOS, GLEAM
- **별도 생성 파생데이터**: JULES-ERA5 (JULES 장기적분 with ERA5 forcing)
