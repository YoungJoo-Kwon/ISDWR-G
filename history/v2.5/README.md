# ISDWR-G v2.5
설계: MODEL_DESIGN_v2.5.md. 기존 모델 수식: MODEL_DESIGN_v2.4.md.
설치: python -m pip install -r requirements.txt
실행: python simulate.py --out results
반복 실험: python annual.py --only normal_off stress_history --repeats 100 --out annual_results
검증: python test_lwi.py
모든 신규 위험 파라미터는 가설적이며 임상 진단용이 아니다.
