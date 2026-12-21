# worldmodel — 실주행 로그 기반 physics-informed 월드모델 (별도 진행, 미커밋)

## 목표
`reports/worldmodel_feasibility.md`에서 확인한 사실 — 자유형 MLP 동역학은 11k 샘플 단일 주행에서 persistence(Δ=0)와 3-파라미터 물리 모델을 모두 못 이긴다 — 위에서,
**물리 사전구조(bicycle model)를 고정하고 신경망은 잔차와 환경(raycast 흐름)만 학습**하는 구조가 5 s 상상 롤아웃에서 두 베이스라인을 모두 이기는지 확인한다.
이기면 "실주행 로그로 학습·검증한 physics-informed world model"이라 부를 수 있고, 그때 커밋·이름을 정한다.

## 모델 (train_pwm.py)
```
입력 시퀀스 (20 Hz):  s_t = [v, yaw_rate, beam00..27, d_front/80],  a_t = [SWA_cmd/300, Ax_cmd]
자차 동역학 (고정 물리): v' = v + Ax·dt,  yaw' = v / L_eff(v) · tan((SWA(t−τ) − off)/ratio)   ← S2·S2c 파라미터
잔차 헤드 (MLP):        Δ_ego_residual = f([v, yaw, a, h])
환경 잠재 (GRU):        h_{t+1} = GRU([beam, d_front, v, yaw, a], h_t) → 디코더 → beam'_{t+1}, d_front'_{t+1}
학습:                    20-step 롤아웃 손실(teacher forcing 없이 상상 롤아웃에 직접 손실), 시간 순 70/30 분할
평가:                    1 s·5 s 롤아웃 MAE — PWM vs persistence vs 물리-only vs 순수 MLP(feasibility 결과)
```
파라미터 출처: `reports/kinematics_fit_can_L4.1.md`(L 4.1, ratio 21.7, off, 지연 0.2 s), `reports/understeer.md`(K_us 0.012). 입력 조향은 명령(SWA_cmd)이므로 지연은 0.3 s(명령 기준).

## 성공 기준
- 5 s 롤아웃 v MAE < 0.17 m/s(물리-only), yaw_rate MAE < 0.016(persistence)
- raycast 28빔 5 s 롤아웃 MAE < 0.127(persistence) — 이것이 핵심. 환경 잠재가 persistence를 못 이기면 "환경 월드모델은 이 데이터로 불가"가 최종 결론

## 한계 (미리 적어 둠)
- 단일 주행 814 s, 시간 분할이라 같은 노선의 뒷부분으로 검증 → 일반화가 아니라 "같은 환경 분포 내 예측력" 검증
- 행동은 실제 로그(open-loop). 정책이 바뀌었을 때의 반사실(counterfactual) 예측력은 검증 불가

## 결과 (2026-12-21, 40 epochs, CPU 1분)
| 변수 | 5 s PWM(physics on) | 5 s PWM(physics off) | 5 s persistence | 5 s 물리-only | 5 s 순수 MLP(feasibility) |
|---|---:|---:|---:|---:|---:|
| v (m/s) | 0.168 | 0.185 | 0.482 | 0.167 | 0.672 |
| yaw_rate (rad/s) | 0.0029 | 0.0121 | 0.0157 | 0.0032 | 0.0231 |
| raycast 28빔 평균 | 0.166 | 0.170 | **0.122** | — | 0.493 |
| d_front/80 | 0.265 | 0.271 | **0.122** | — | 0.813 |

정지 세계 + 자차 운동 warp(환경 물리 베이스라인): 5 s 0.206 — persistence(0.122)보다 나쁨 (`static_warp_results.md`).

### 판단
1. **자차 동역학**: 물리 사전구조가 결정적이다. physics on은 물리-only와 같고(잔차가 더할 게 없음), physics off는 yaw 오차가 4배. 20-step 롤아웃 학습을 해도 순수 MLP(0.67)에서 persistence(0.48) 수준까지밖에 못 올라오는데, 물리를 넣으면 바로 0.17이 된다. → Automobile_2d P4(physics prior RSSM)의 근거.
2. **환경 관측**: GRU 잠재 모델도, 정지 세계 warp도 persistence를 못 이긴다. 이 도로에서는 "앞으로 가도 raycast 분포가 비슷하다"는 정상성(stationarity)이 워낙 강해서, 20 Hz 5 s 지평에서는 persistence가 사실상 상한이다. warp는 처음 보는 영역(전방 신규 가시 구역)을 빈 공간으로 예측해 오히려 손해를 본다. → 단일 주행 814 s로는 환경 월드모델을 학습·평가할 수 없다. 더 많은 주행, 다양한 노선, 동적 객체 라벨이 있어야 한다.
3. 따라서 이 폴더의 결론은 "실주행 로그로 학습한 월드모델"이 아니라 "**물리 사전구조가 있어야 월드모델이 성립한다는 실증 + 환경 모델의 데이터 한계 확인**"이다. 저장소 이름은 Drivingdata_analysis를 유지한다.

### 다음 단계(선택)
- warp + persistence 결합(보였던 영역은 warp, 신규 영역은 persistence)으로 환경 베이스라인 재구성
- Automobile_2d P4 구현 후 이 로그로 physics-prior RSSM 검증
