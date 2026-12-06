# ISDWR-G v2.1 prototype

개인의 잠재 일률과 실제 일률, 노력, 누적 스트레스·피로·장기 고갈·성취감, 관계망 및 업무 배분을 결합한 결정론적 시뮬레이터. Python 3.10+ 권장.

## 실행

```bash
python -m pip install -r requirements.txt
python simulate.py --config config.json --out results
python simulate.py --config config.json --out comparison --compare
```

`--no-plots` 옵션은 CSV만 생성한다. Windows에서도 동일한 명령 사용 가능. 예제는 월요일 0시 시작, 하루 24시간, 09~18시 업무(12~13시 제외), 토·일 휴식, 30일, 0.1시간 간격이다. 모든 구성원이 동일 일정으로 근무한다. JSON 변경만으로 실험 가능. `--compare`는 동일 초기조건에서 3개 배분 전략을 독립 실행한다.

## 외부 설정 파일

| 위치 | 주요 항목 | 의미 |
|---|---|---|
| simulation | days, dt_hours | 기간(일), 시간간격(시간) |
| simulation | work_start, work_end, break_start, break_end, weekend | 업무 및 휴식 일정, 요일 0=월요일 |
| team | demand_per_work_hour | 업무시간당 유입되는 집단 전체 업무량 |
| team | allocation | equal / performance / sustainable |
| team | theta, mu_B, nu_F, zeta_Q | 능력, 장기고갈, 피로, 적체에 대한 배분 가중치 |
| team | transfer_rate, transfer_threshold | 시간당 업무 이전율 및 적체 기준 |
| team | support_strength, support_budget, support_threshold | 지원 강도, 제공자 시간 비율 상한, 지원 개시 상태 |
| team | emotion_positive, emotion_negative | 정서 전염 계수 |
| team | coordination_cost | 조율 비용 계수 |
| team | group_achievement | 집단 성과에 따른 성취감 입력률 |
| defaults | Wmax, k, xc, x0, lambda_x | 최대 일률, 시그모이드 기울기/중심, 기준 상태, 복원율 |
| defaults | alpha_S/A/H/E/F/B/R | 상태에 대한 스트레스/성취/지원/정서/피로/고갈/회복 민감도 |
| defaults | S_c, F_c, B_c, n_S, n_F, K_A, K_H | 영향 함수의 기준 및 포화·비선형 계수 |
| defaults | e0, eta_d, eta_m, tau_e | 기본 노력, 성과 부족 및 상태에 대한 노력 반응, 반응시간 |
| defaults | stress_base/gap/queue/help/conflict/unfair, Q_c | 스트레스 입력률 및 적체 포화 기준 |
| defaults | r_S, rho_SR, rho_SH | 스트레스 자연·휴식·지원 해소율 |
| defaults | a_F, gamma, r_F_work, r_F_rest | 노력에 따른 피로 축적 및 업무/휴식 해소율 |
| defaults | a_B, b_B, r_B, rho_BR | 피로/스트레스 초과에 따른 고갈 축적 및 해소율 |
| defaults | eta_A, lambda_A, meaning, belonging | 성취감 축적/감쇠, 의미 및 소속감 |
| defaults | lambda_V, lambda_Y, reward_rate | 누적 노력 및 인정 감쇠, 성과 대비 인정 비율 |
| defaults | mood_tau, trust_gain, trust_loss, availability | 정서 반응시간, 신뢰 증가/감소, 업무 가용성 |
| defaults.initial | x,e,S,F,B,A,Q,V,Y,m | 개인 초기 상태 |
| members | id 및 개인별 override | 기본값을 개인별로 덮어씀. initial도 부분 덮어쓰기 가능 |
| networks | contact, conflict, trust_initial | 접촉 및 갈등 NxN 행렬(행=수신자, 열=제공자), 초기 신뢰 |
| events | member,start_hour,end_hour,stress_add,availability_multiplier | 외부 충격의 대상, 시작/종료 시간, 추가 스트레스율, 가용성 배율 |
| output | sample_hours | 출력 저장 간격(계산 간격과 별개, 가장 가까운 스텝으로 반올림) |

계수는 가상값이며 실증 보정하지 않았다. 상태와 자원은 무차원, 일률은 표준 업무량/시간, Q와 P는 표준 업무량. 감쇠율 및 축적률은 시간 기준. e, availability, trust 및 support_budget은 0~1. 모든 축적률, 비용, 민감도는 음수가 아닌 값으로 설정한다. m은 -1~1 권장, S/F/B/A/Q/V/Y는 비음수. 관계망 크기는 구성원 수와 동일해야 한다. 멤버 수 변경 시 행렬도 변경한다.

## 계산 구조

- 잠재 일률: Wmax / (1 + exp(-k(x-xc))).
- 실제 일률: u × e × availability × 잠재 일률 × max(0, 1-지원 제공시간-조율 비용), 가용 업무량으로 제한.
- 업무 적체: Q' = 유입량 + 순이전량 - 실제 일률. 이전량은 보존되며 이전 가능한 기존 적체로 제한.
- 노력: 목표 노력(기본 노력 + 정규화된 성과 부족 반응 + 상태 반응)으로 완화. 휴식 중 목표 노력 0.
- 개인 상태: 기준 상태 복원 + 성취·지원·정서·회복 효과 - 스트레스·피로·고갈 효과. 성취/지원/고갈은 포화함수, 스트레스/피로는 거듭제곱 함수.
- 스트레스: 외부 충격, 업무 요구, 적체, 갈등, 공정성, 지원 부담에서 축적. 휴식과 지원으로 해소.
- 단기 피로: 노력의 거듭제곱 및 지원 부담으로 축적; 업무/휴식 해소율 분리.
- 장기 고갈: 기준 초과 피로·스트레스로 축적, 느린 회복.
- 정서: tanh(x)에 대한 지연 반응을 별도 m으로 표현. 접촉 관계망을 통해 양/음의 정서 차이 전파.
- 지원: 수혜자 상태 부족량 × 접촉 가중치 × 신뢰 × 제공자 상태. 제공자 총시간 제한.
- 성취: 개인 실제 성과 및 집단 정규화 성과에서 축적. 공정성: 감쇠 누적 인정/노력 비율을 이웃과 비교.
- 신뢰: 지원 경험에 따라 증가, 갈등에 따라 감소. 갈등 자체는 고정 입력.
- 수치해석: 동시 explicit Euler 업데이트. 비음수 상태와 노력/신뢰 범위 제한. 시간 간격을 줄여 수렴성 확인 권장.

## 결과 파일

각 정책 폴더의 individual.csv: hour, member, work, potential, rate, allocation, demand, support_in/out, transfer_net, x,e,S,F,B,A,Q,V,Y,m,P. rate는 순간 실제 일률, P는 누적 성과. 마지막 행 rate는 적분구간 종료 표식으로 0이며 분석 시 제외한다. B는 무차원 고갈 지표이지 확률이나 임상적 번아웃 진단이 아니다.

team.csv: 집단 일률, 누적 성과, 적체, 평균 상태/고갈/피로, 최대 고갈, 평균 신뢰, 누적 유입량, 업무 보존 오차.
trust.csv: 시간별 방향성 신뢰 관계.
individual.png: 개인별 잠재/실제 일률, 장기 고갈 및 상태 시계열.
summary.csv 및 comparison.png: 배분 정책별 누적 성과, 적체, 고갈 비교.

## 실험 및 한계

예제는 과부하 상태의 5인 집단과 A의 일시적 외부 충격을 가정한다. 정책의 우열은 설정 의존적이다. 단위 업무가 서로 대체 가능한 병렬 업무를 전제로 하며, 전문성/품질/순차 업무 DAG, 외부 무작위 충격, 결근 및 개인별 일정, 신뢰 외 관계의 동적 추정, 상태공간 관측·필터링, MPC는 후속 모듈이다. 협업 시너지는 별도 산출하지 않으며 조율 비용과 지원 비용만 실제 일률에 반영한다. 모니터링은 가상 상태 출력이지 실제 사람의 심리상태 추정이 아니다. 집단 성취감은 목표 달성 사건 대신 성과 비율로 근사했다. 지원과 회복의 직접/간접 효과, 적체와 요구 격차의 상관성은 향후 보정 필요. 업무량 보존은 매 스텝 검증하지만 파라미터 전 범위의 수치 안정성과 실증 타당성은 보장하지 않는다. 개인 평가 및 인사상 불이익 용도로 사용하지 않는다.
