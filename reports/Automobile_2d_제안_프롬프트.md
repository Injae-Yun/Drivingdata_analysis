# Automobile_2d 개선 제안 — Drivingdata_analysis 실주행 로그 분석 결과 반영

> **사용자용 메모(복사하지 않음):** 아래 ```text 블록만 복사해 Automobile_2d 저장소의 Claude Code에 붙여 넣으세요. 블록은 다른 PC·저장소에서 아무 파일도 열지 않고 실행할 수 있도록 필요한 수치와 파일 스키마를 모두 안에 담았습니다. 근거 리포트 원본은 이 PC의 Drivingdata_analysis 로컬 폴더 안 reports 하위(kinematics_fit_can_L4.1.md, understeer.md, localization.md, bev.md, bev_ttc.md, worldmodel_feasibility.md)에 있고, 실주행 원본 데이터는 비공개입니다.

```text
나는 Automobile_2d(2D 자율주행 RL 프로젝트)의 작성자다. 실제 자율주행 버스의 주행 로그(세종 테스트베드, 814초, RTK·IMU·CAN·LiDAR·V2X)를 별도 저장소(Drivingdata_analysis)에서 분석했고, 그 결과를 이 저장소의 설계에 반영하려 한다. 아래 5개 제안을 검토하고 우선순위 순으로 구현 계획을 세운 뒤, 합의되면 구현해줘. 실주행 원본 데이터는 이 저장소에 넣지 않는다(비공개). 집계 수치와 파생 피처만 쓴다.

[실주행 로그에서 확인된 사실 — 제안의 근거]
F1. 차량 운동학: Kinematic Bicycle Model이 실차 yaw rate를 R² 0.988로 설명하지만, 두 가지가 빠져 있었다.
    (a) 조향 명령 → 차체 yaw 응답에 0.20 s 지연 (액추에이터 추종 지연 0.10 s는 별도). 현재 vehicle.py는 지연 0.
    (b) 속도가 오를수록 같은 조향각에 덜 돈다: 저속 이득 0.865, 언더스티어 구배 K_us ≈ 0.012 s²/m (유효 축거 L_eff = L·(1 + K_us/L·v²) 로 표현 가능). 현재 모델은 Ackermann(순수 기하)만.
    (c) 축거와 조향비는 yaw rate 데이터만으로는 곱(L·ratio ≈ 89 m)으로만 식별된다 → 파라미터를 제원표가 아니라 로그로 교정하는 절차가 필요.
F2. 안전 필터: TTCSafetyShield가 "정지 장애물 가정 TTC = d / v"를 쓰면, 실도로에서 선행차를 4~5 m 간격으로 따라가는 구간(이동 프레임의 4.3%)에서 TTC < 2 s가 48.6%로 나와 과잉 개입한다. LiDAR 거리의 시간 변화율로 상대속도를 넣으면 4.3%로 떨어진다.
F3. 센서 모델: 28빔 ADAS 프리셋을 실제 LiDAR에 에뮬레이션하면 전방 150 m 빔 적중률 83%, 측면 60 m 87~98%, 후방 50 m 93%로, 시뮬레이터보다 "빔이 거의 항상 무언가에 맞는" 분포다(연석·가로수·건물). 현재 시뮬레이터 직선 도로는 도로 경계 벽 4개뿐이라 관측 분포가 실도로와 다르다.
F4. 월드모델: 실로그 11k 샘플로 (상태 31 + 행동 2) → Δ상태 MLP(256×256)를 학습해 5 s 롤아웃하면 속도 MAE 0.67 m/s로, persistence(0.49)보다 나쁘고 물리 모델(0.17)보다 훨씬 나쁘다. yaw rate도 물리 0.0032 < persistence 0.016 < MLP 0.023. 관측(raycast)도 MLP가 persistence보다 나쁘다. → 이 규모에서 자유형 학습 동역학은 물리 사전구조 없이는 성립하지 않는다.
F5. 추적 객체: 실차 추적기는 객체 중심을 보고하고 LiDAR는 근접면을 본다(7.7 m 버스에서 4~5 m 차이). 60 m 밖 타깃은 LiDAR가 아니라 V2X·지도에서 온다.

[제안 — 우선순위 순]
P1 (vehicle.py) 조향 지연 + 언더스티어 항 추가
    - VehicleParams에 steer_delay_s(기본 0.0, 실차 교정값 0.2)와 understeer_k(기본 0.0, 실차 0.012)를 추가.
    - kinematic_bicycle_step에서 delta를 길이 round(steer_delay_s/dt)의 지연 큐로 적용하고, yaw 갱신을 θ += v·tan(δ)/(L + understeer_k·v²)·dt 로 변경(understeer_k=0이면 기존과 동일).
    - 단위시험: (1) understeer_k=0, delay=0에서 기존 테스트 전부 통과(회귀 없음), (2) v가 커질수록 같은 δ에서 yaw rate가 단조 감소, (3) 지연 큐가 dt 정수배로 정확히 동작.
    - 설정: configs에 `vehicle/bus_sejong.yaml`(L=4.1, steer_ratio=21.7, steer_delay_s=0.2, understeer_k=0.012, length 7.71, width 2.04)을 추가하고 기존 승용차 설정은 그대로 둔다.
P2 (src/agent/skills/safety_shield.py) TTC를 상대속도 기반으로
    - 현재 TTC = front_min_distance / v 라면, front 빔 거리의 시간 미분(1 s 창 선형회귀 또는 EMA)으로 closing_speed를 추정해 TTC = d / max(closing_speed, ε)로 바꾼다. closing_speed ≤ 0이면 TTC = ∞.
    - 급제동 저크 완화: 브레이크 변화율 제한(rate limiter)과 히스테리시스(해제 임계 TTC 2.5 s, 진입 2.0 s)를 추가. README 9.1에서 jerk_rms 2.84→15.61 상승이 기록돼 있으므로, 같은 세종 32링크 평가에서 CLS는 유지하면서 jerk_rms를 낮추는 것을 수용 기준으로 둔다.
    - 평가 스크립트에 `--shield-mode {static,relative}` 옵션을 두고 두 결과를 표로 남긴다.
P3 (src/env/world.py, scenarios) 도로변 정적 구조물 추가
    - 차로 바깥 1~3 m에 연석·가로수·표지판 역할의 소형 정적 장애물을 무작위 밀도로 배치하는 옵션(roadside_clutter_density)을 추가해 raycast 적중률 분포를 실도로(측면 87~98%)에 가깝게 만든다.
    - 수용 기준: 28빔 적중률 평균이 시뮬레이터에서도 80% 이상이 되도록 밀도 기본값을 잡고, 기존 시나리오 보상 회귀가 ±5% 이내.
P4 (src/agent/world_model/rssm.py) 물리 사전구조(physics prior)
    - RSSM의 결정론적 경로에 ego 상태(v, θ, δ)의 다음 값을 bicycle 모델로 먼저 계산하고, 네트워크는 그 잔차만 학습하도록 옵션(physics_prior=True)을 추가. 잠재 상태는 외부 객체 흐름(다른 차량·구조물)만 담도록 분리.
    - 수용 기준: wm 학습에서 ego 상태 재구성 손실이 physics_prior=False 대비 낮고, 상상 롤아웃 발산 표(ctx 20, horizon 30)에서 ego 상태 오차가 감소.
P5 (scripts/) 오프라인 정책 실증 스크립트 `eval_offline_real.py`
    - 입력: Drivingdata_analysis가 만든 `lidar_features.parquet`(프레임별 beam00~27 정규화 거리, v, d_front, bag_ns)와 실제 제어 명령(SWA_cmd, Ax_cmd)을 합친 CSV(비공개, 경로만 인자로 받음).
    - 처리: 실로그 관측(raycast 28 + ego 5 + goal 3; goal은 경로 중심선 전방 20 m 점으로 생성)을 정책 체크포인트에 넣어 행동을 뽑고, 실제 명령과의 일치도(조향 부호 일치율, 가감속 상관, MAE)와 안전 필터 개입률을 계산.
    - 출력: 마크다운 표 + 산점도. 저장소에는 집계 결과만 커밋.
    - 주의: 실차는 버스(제원 P1의 bus_sejong.yaml)이므로 ego_state 정규화 범위(속도 상한 등)를 설정에서 읽도록.

[Drivingdata_analysis 파생 파일 스키마 — P5 입력 설계용. 파일 자체는 이 저장소에 없고 실행 시 경로를 인자로 받는다]
- `lidar_features.parquet` (16,123행, LiDAR 프레임당 1행, 약 20 Hz)
  bag_ns:int64(타임스탬프 ns), n_pts:int, n_obst:int, d_front:float(경로 복도 최근접 장애물 거리 m, 없으면 NaN), n_clusters:int,
  v:float(자차 속도 m/s), beam00..beam27:float(28빔 정규화 거리 0~1, 1=최대거리까지 무적중; 빔 순서 = front_long 8(−15°..+15°), front_left 6(+15°..+105°), front_right 6(−105°..−15°), rear 8(105°..255°)),
  tr_ns:int64, tr_dt_ms:float, trk_x:float(추적기 전방 최근접 타깃 거리 m, NaN 가능), trk_vx:float, trk_n:int, ttc:float(정지 가정, 참고용)
- 제어 명령 CSV (별도 생성, 20 Hz로 재샘플 후 bag_ns로 lidar_features와 병합)
  bag_ns:int64, swa_cmd_deg:float(조향휠 명령 각, 좌회전 양수, 범위 ±305), ax_cmd:float(가감속 명령 m/s², 범위 −1.6~+1.0), yaw_rate:float(IMU, rad/s), speed_can:float(CAN 차속 m/s)
- goal 관측은 저장돼 있지 않으므로 P5에서 "현재 속도 방향으로 20 m 앞 점"을 임시 goal로 생성하고, 이 가정을 결과에 명시할 것

[작업 방식]
- 먼저 현재 코드(vehicle.py, safety_shield.py, world.py, rssm.py, eval_sejong_route.py)를 읽고, 각 제안이 기존 구조와 충돌하는 지점을 짚어줘.
- P1→P2→P3 순으로 구현하고 각 단계마다 pytest 전체 통과를 확인한 뒤 다음으로 넘어가. P4·P5는 계획만 먼저 제시.
- 모든 새 기본값은 기존 동작을 바꾸지 않아야 한다(옵트인).
- PLAN.md에 "Phase 10: 실주행 로그 기반 교정" 섹션을 추가하고 위 F1~F5 수치를 출처(Drivingdata_analysis, 2026-12-21)와 함께 기록해줘.
```
