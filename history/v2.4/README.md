# ISDWR-G v2.4

설계와 실행 설명: MODEL_DESIGN_v2.4.md

```bash
python -m pip install -r requirements.txt
python simulate.py --out results
python annual.py --out annual_results
```

기본 학부 업무량은 석사 평균의 25%, 최대 30%. 외부 JSON에서 변경 가능. tests_7days에는 최종 코드 7일 검증 4건, validation/U100_high_lowrec에는 완료된 연간 비교군 1건을 포함한다. 전체 연간 배치 계산은 미완료.
