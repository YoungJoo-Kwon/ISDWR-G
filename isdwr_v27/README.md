# ISDWR-G v2.7-R — CAL03-R experimental branch

기존 v2.6의 동역학·생산성·업무 중단 위험률을 유지하면서 일별 직무 경험과 장기 비효능감 I, 냉소주의 C를 추가하는 진단 모듈이다. R4는 시간 안정성을 개선했으나 번아웃 결합 비율을 과대 모의하므로 기본 모델로 확정하지 않는다.

- 설치: `python -m pip install -r requirements.txt`
- 단위시험: `python test_burnout_state.py`
- 엔진 비교: `python test_engine_equivalence.py`
- 신규 C+ 모집단: `python population_r.py --labs 60 --days 365 --dt .05 --seed 2000 --workers 4 --out runs`
- 분석: `python analyze_r.py runs --out results --train 30 --burn-in 60`
- 배포 ZIP의 원자료를 이용한 재분석: `python analyze_r.py ../cal03r/runs --out reproduced --train 30 --burn-in 60`

`population_r.py`는 00시 상태 (B,S,F,x,A)와 일중 적분한 7개 driver를 모든 구성원에 대해 저장한다. `burnout_state.py`는 인과적 일 단위 상태 업데이트를 수행한다. `analyze_r.py`는 석사·박사과정만 추출한다. `population_reference.py`는 계측 전 CAL02 엔진의 비교용 복사본이다 (직접 CLI 실행 대신 `job` 사용). `population.py`와 `observe.py`는 v2.6 원형 호환용이다.

문서: `MODEL_DESIGN_v2.7-R.md` (신규 구조 및 검증), `MODEL_DESIGN_v2.6.md` (기존 전체 설계). 모든 척도·반감기·가중치는 연구용이며 임상 진단·인사 평가에 사용하지 않는다.
