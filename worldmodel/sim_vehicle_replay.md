# 3차: Automobile_2d `vehicle.py` 실로그 구동 — 5 s 개루프 궤적 오차 (전 구간, v > 1 m/s)

- 시뮬레이터 코드: Automobile_2d `Automobile_2d_ref` (commit Phase 10), 수정 없이 import. 조향 입력 = CAN VDC2 실측 조향휠각 / steer_ratio 21.7, 속도 = CAN 실측(매 스텝 고정)
- 창 5 s, 시작 상태 RTK, 지평 100 스텝, 창 수 197

| 설정 | FDE 평균 (m) | FDE 중앙값 | FDE 90분위 | ADE 평균 | 종단 heading 오차 (deg) |
|---|---:|---:|---:|---:|---:|
| A 승용차 기본 (L 2.5, 지연 0, K_us 0) | 1.27 | 0.73 | 3.09 | 0.51 | 3.69 |
| B 버스 축거만 (L 4.1) | 0.43 | 0.39 | 0.80 | 0.22 | 0.69 |
| C bus_sejong.yaml (L 4.1, 지연 0.2, K_us 0.012) | 0.39 | 0.37 | 0.67 | 0.20 | 0.71 |

## 해석

- A→B: 축거만 바꿔도 heading·위치 오차가 크게 줄면 '차종에 맞는 축거'가 1순위 교정 항목
- B→C: 지연·언더스티어 항(P1)이 추가로 오차를 줄이면 Phase 10 P1 구현이 실로그에서 검증된 것
- 이 결과는 시뮬레이터의 실제 코드 경로(Vehicle.step → kinematic_bicycle_step, 지연 큐, L_eff)를 통과한 수치이므로 '시뮬레이터 차량 모델 실증'에 해당한다. 정책(PPO/Dreamer) 실증은 체크포인트가 있어야 가능