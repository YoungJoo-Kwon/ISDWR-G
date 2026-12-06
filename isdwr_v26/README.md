# ISDWR-G v2.5.1

기준 설계: MODEL_DESIGN_v2.5.1.md. 이전 설계서는 역사적 참고용이다.

설치: `python -m pip install -r requirements.txt`

실행: `python simulate.py --out results`

검증: `python test_lwi.py` 및 `python test_improvements.py`

시간간격: `python convergence_lwi.py --days 7 --repeats 2`

연간 비교: `python annual.py --only normal_history cycle_deadline cycle_overload cycle_leave --repeats 100 --out annual_results`

모든 위험률 및 복귀 준비도 기준은 가설적이다. 임상 진단용이 아니며 전체 연간 반복실험은 미수행이다.

## v2.6 extension
See MODEL_DESIGN_v2.6.md (legacy full design + v2.6 extension; latter supersedes earlier text). Run `python population.py --labs 100 --days 365 --workers 4 --out population_results` then `python observe.py population_results --burn-in 60`. The original single-lab commands remain unchanged. Population/observation parameters are exploratory, not empirically fitted. See smoke/ for a two-lab seven-day test.
