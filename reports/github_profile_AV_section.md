# GitHub 프로필 README용 AV 섹션 (붙여넣기용)

> `Injae-Yun/Injae-Yun` 저장소의 README.md에 넣을 블록. 한국어판과 영어판 중 택일하거나 둘 다 사용.
> 저장소 설정 제안 — Automobile_2d: description "2D autonomous-driving RL: bicycle model, raycast sensors, PPO/RSSM world model, Sejong ITS A* closed-loop eval, C++17 A*/map-matching port", topics `autonomous-driving reinforcement-learning world-model dreamer ppo a-star cpp17`
> real_AV: description "Real AV bus log (ROS1 bag) → kinematics ID, CAN reverse-engineering (J1939), EKF localization, LiDAR BEV/raycast emulation, V2X — calibrating a 2D AV simulator with real data", topics `autonomous-driving rosbag j1939 kalman-filter lidar v2x vehicle-dynamics`

---

## 🚗 Autonomous Vehicle (AV) projects

| 프로젝트 | 한 줄 | 핵심 수치 |
|---|---|---|
| [**Automobile_2d**](https://github.com/Injae-Yun/Automobile_2d) | 2D 자율주행 강화학습 시뮬레이터. 전역 계획은 A*에 맡기고 학습은 경로 위 주행·스킬·안전 필터에 집중 | Kinematic Bicycle Model · raycast 28빔 · 7개 시나리오 PPO · RSSM/Dreamer · 세종 ITS 노드링크 A* 5.6 km closed-loop CLS 평가(도착률 25→75%, TTC 안전 필터로 81%) · **A*·맵매칭·이탈감지 C++17 포팅 48×/151×** |
| [**Drivingdata_analysis (real_AV)**](https://github.com/Injae-Yun/Drivingdata_analysis) | 실제 자율주행 버스 로그(ROS1 bag, 814 s)로 위 시뮬레이터의 차량·센서·안전 모델을 교정 | ROS 없이 커스텀 msg 43종 재추출 · **DBC 없는 CAN을 상관분석으로 역추적해 J1939 조향각·차속 복원** · Bicycle Model R² 0.988, 조향 지연 0.2 s, 언더스티어 6.6 deg/g · EKF RTK 1 Hz 0.21 m · LiDAR raycast 에뮬레이션으로 안전 필터 과잉개입 48.6→4.3% 진단 |

두 프로젝트는 한 쌍이다. 시뮬레이터에서 만든 가정(축거, 센서 배치, TTC 안전 필터)을 실주행 로그로 검증했고, 그 결과(조향 지연·언더스티어 항, 상대속도 TTC, 도로변 구조물, 물리 사전구조 월드모델)를 다시 시뮬레이터에 반영하는 중이다. 실주행 원본은 비공개, 코드와 집계만 공개.

---

## 🚗 Autonomous Vehicle (AV) projects (EN)

| Project | What | Highlights |
|---|---|---|
| [**Automobile_2d**](https://github.com/Injae-Yun/Automobile_2d) | 2D autonomous-driving RL simulator. Global planning stays classical (A*); learning focuses on on-path driving, skills and a hard safety shield | Kinematic bicycle model · 28-beam raycast · PPO on 7 scenarios · RSSM/Dreamer · closed-loop CLS eval on a 5.6 km Sejong ITS A* route (arrival 25→75%, 81% with TTC shield) · **C++17 port of A*/map-matching/deviation detection, 48×/151× faster** |
| [**Drivingdata_analysis (real_AV)**](https://github.com/Injae-Yun/Drivingdata_analysis) | Calibrating the simulator's vehicle, sensor and safety models with a real autonomous-bus log (ROS1 bag, 814 s) | ROS-free extraction of 43 custom msg types · **reverse-engineered J1939 steering/speed from CAN without a DBC** · bicycle model R² 0.988, 0.2 s steering lag, understeer 6.6 deg/g · EKF 0.21 m RMSE at 1 Hz RTK · LiDAR raycast emulation showed the static-TTC shield over-triggers (48.6→4.3% with relative speed) |

The two repos form a loop: assumptions made in the simulator (wheelbase, sensor layout, TTC shield) were tested against a real drive, and the findings (steering lag, understeer, relative-speed TTC, roadside clutter, physics-prior world model) are being fed back. Raw drive data stays private; code and aggregates are public.
