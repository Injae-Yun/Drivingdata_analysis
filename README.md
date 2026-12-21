# Drivingdata_analysis — 실주행 로그 기반 자율주행 파이프라인 검증

실제 자율주행 버스의 ROS1 bag 주행 로그(세종 자율주행 테스트베드 실증, 2021-11-24, 814 s, 13.3 GB)를 ROS 설치 없이 재추출해
차량 운동학 모델 동정, CAN 역추적, 측위 융합, LiDAR BEV·raycast 에뮬레이션, V2X 신호 거동, 월드모델 가능성을 검증한 개인 프로젝트.
[Automobile_2d](https://github.com/Injae-Yun/Automobile_2d)(2D 자율주행 RL 시뮬레이터)의 차량 모델·센서 모델·안전 필터를 실데이터로 교정하는 것이 목적이다.

## 핵심 결과 한눈에
| 단계 | 결과 |
|---|---|
| 재추출 | 320만 메시지·40토픽 → parquet/npz, bag 내장 msgdef로 커스텀 타입 43종 역직렬화 (39/40 토픽 성공) |
| 운동학 | Bicycle Model yaw rate R² 0.988, 조향→yaw 지연 0.20 s, 5 s 개루프 종단 오차 0.34 m (직진 베이스라인 1.37 m) |
| CAN 역추적 | DBC 없이 상관분석으로 J1939 VDC2(조향각·yaw rate)·CCVS(차속) 식별, 표준 스케일 검증 기울기 0.999/1.006 |
| 차종 정정 | V2X BSM 제원(길이 7.71 m·정원 23명)으로 토픽명(아이오닉)과 달리 소형버스임을 확인 → 축거 가정 교체, 언더스티어 구배 6.6 deg/g |
| 측위 | 휠속도+자이로 dead-reckoning 60 s 2.0 m, EKF(RTK 1 Hz 희소화) RMSE 0.21 m |
| LiDAR | 28빔 raycast 에뮬레이션 전방 적중률 83%, 추적기 LiDAR 확인율 2–20 m 75% / 60–80 m 0.3%, 상대속도 TTC로 안전 필터 과잉개입 48.6%→4.3% |
| V2X | 적색 접근 7곳 모두 정지선 8~10 m 앞 정지, SPaT 통과 phase 녹색 15/19 |
| 월드모델 | 5 s 롤아웃 v: 물리 모델 0.17 m/s < persistence 0.49 < MLP 0.67, yaw: 물리 0.0032 < persistence 0.016 → 자차 동역학은 물리형, 환경 관측은 단일 주행으로 불가 |

## 데이터 출처·공개 범위
- 데이터: 국책과제 실증 자율주행 버스의 주행 로그 1회분(세종 테스트베드, 2021). 회사 공유 서버를 통해 받은 자료이며 **원본 bag, 카메라 영상, 포인트클라우드, 좌표, 차량 번호판은 공개하지 않는다** (`data/`는 git 제외).
- 이 저장소에 있는 것: 코드, 집계 수치·오차 곡선 리포트(`reports/`), 필드명만 남긴 점검 결과. 리포트에는 절대 좌표·식별 정보가 없다.
- 로그 특이사항: 조향 보고값(`SWA_Report`)이 전체 0이었다. 제어 인터페이스 메시지가 승용차(아이오닉) ACU 규격인데 실제 차량은 J1939 버스라, 보고 채널이 채워지지 않은 것으로 보인다(가설). 실제 조향각은 J1939 VDC2에서 복원했다.

## 환경
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Python 3.14 / rosbags (ROS 불필요, Windows에서 실행). 실행 순서: `inspect_bag.py` → `extract_bag.py` → `data_card.py` → `can_probe.py` → `can_decode.py` → `kinematics_fit.py --steer can --wheelbase 4.1` → `understeer.py` → `localization.py` → `bev.py` → `ttc_refine.py` → `v2x_events.py` → `worldmodel_feasibility.py`

## 단계
| 단계 | 스크립트 | 산출물 | 상태 |
|---|---|---|---|
| S0 탐색 | Foxglove Studio | ROS 설치 없이 bag을 열어 전방 카메라·Velodyne 3D·RTK 궤적·V2X 토픽을 한 화면에서 재생, 토픽 구조와 센서 동기(카메라 30 Hz·LiDAR 20 Hz·RTK 200 Hz) 파악 → 재추출 설계 | 완료 2025-08 |
| S1 점검 | `scripts/inspect_bag.py` | `reports/bag_inspection.json` (40 토픽, 커스텀 msgdef 43종 등록, 39/40 역직렬화) | 완료 2026-12-21 |
| S1 추출 | `scripts/extract_bag.py` | `data/extracted/<topic>.parquet`, 이미지 jpg, 포인트클라우드 npz, `_extract_summary.json` | 완료 2026-12-21 (792 s, 3,208,921 msgs, 실패 814 = pim_rx) |
| S1 데이터 카드 | `scripts/data_card.py` | `reports/DATA_CARD.md` | 완료 2026-12-21 |
| S2 운동학 동정 | `scripts/kinematics_fit.py` (`--steer cmd|can --wheelbase`) | `reports/kinematics_fit*.md/.png` — yaw rate R² 0.988, 5 s 개루프 FDE 0.34 m (직진 베이스라인 1.37 m). 조향 명령 기준 지연 0.30 s, CAN 실측 조향각 기준 0.20 s | 완료 2026-12-21 |
| S2b CAN 역추적·디코딩 | `scripts/can_probe.py`, `can_decode.py` | `reports/can_probe.md`, `can_decode.md`, `data/extracted/can_decoded.parquet` — DBC 없이 상관분석으로 J1939 VDC2(조향각·yaw rate)·CCVS(차속)·EBC2(휠속도) 식별, 표준 스케일 검증(기울기 0.999~1.006) | 완료 2026-12-21 |
| S2c 언더스티어 | `scripts/understeer.py` | `reports/understeer.md/.png` — 속도 구간별 yaw 이득 0.83(저속)→0.65(10.8 m/s); 2-파라미터 회귀 저속 이득 g0 0.865(기하 조향비 ≈ 20.4), K_us ≈ 0.012 s²/m(6.6 deg/g) | 완료 2026-12-21 |
| S3 측위 | `scripts/localization.py` | `reports/localization.md/.png` — 휠속도+자이로 DR 60 s FDE 2.0 m, EKF RTK 1 Hz 희소화 RMSE 0.21 m / 5 s 2.65 m / 20 s 28 m | 완료 2026-12-21 |
| S4 점검·진단 | `scripts/inspect_lidar.py`, `tracker_offset.py`, `tracker_source.py` | Velodyne 16,123 프레임(~17k점, 차량 프레임·지면 z≈0, 최대 110 m) / ibeo 20,357 프레임(~1.1k점, 최대 280 m). 추적기 타깃은 점 객체(bbox≈0). 시간 오프셋·Frenet 가설 기각, 추적기=객체 중심·LiDAR=근접면 확인, 60~80 m 타깃은 LiDAR 미지원 | 완료 2026-12-21 |
| S4 BEV | `scripts/bev.py` | `reports/bev.md/.png`, `data/derived/lidar_features.parquet`(프레임별 28빔·d_front·클러스터), `bev_occupancy_mean.npy`, `tracker_confirm.parquet` — 지면 제거 → 0.5 m 점유 격자 누적 → Automobile_2d 28빔 raycast 에뮬레이션 → 경로 중심선 복도 최근접·TTC → 추적기 확인율(반경 4 m). 결과: 전방 150 m 빔 적중률 83%, 추적기 LiDAR 확인율 2–20 m 75% / 60–80 m 0.3% | 완료 2026-12-21 |
| S4 보강 | `scripts/ttc_refine.py` | `reports/bev_ttc.md/.png` — LiDAR range rate 기반 TTC: 정지 가정 <2 s 48.6% → 상대속도 기반 4.3%(이동 프레임 대비), 선행 버스 추종 구간(평균 4.7 m 간격) 식별 | 완료 2026-12-21 |
| S5 V2X·판단 | `scripts/v2x_events.py` | `reports/v2x_events.md/.png` — 정지선(가상 타깃) 19개·교차로 9개, 통과 19건 중 녹색 15·적색 2(교차로 483, 신호그룹 매칭 불확실)·unavail 2, 적색 접근 7곳 모두 정지선 앞 정지(중앙값 9.5 m). BSM 선행차 vs LiDAR 잔차 중앙값 +10 m(n=15, 결론 보류). 차로변경 4회. PIM은 미디코딩 | 완료 2026-12-21 |
| S4c 교정 감시 | `scripts/ground_plane_drift.py` | `reports/ground_plane_drift.md/.png` — 매 프레임 바닥 평면 적합으로 LiDAR 피치·롤·높이 시계열, 30 s 중앙값(교정/경사) vs 빠른 성분(차체 동역학, IMU 자세 변화와 상관 −0.62/−0.49). 피치 느린 성분 ±0.5° 이내 → 주행 중 드리프트 없음, 롤 상수 오프셋 −0.7°, 정류장 정차 시 승강장(≈30 cm) 점이 바닥 적합을 오염. **v2(`ground_plane_corridor.py`)**: 경로 중심선 복도(횡 1.6 m) + 하단 포락선만 적합 → 높이 오염 제거(정차 중 std 8.8→3.9 cm, 승강장 계단 사라짐), 대신 복도가 좁아 롤이 불량조건(std 0.6→1.2°), 정차 중 0.88 s마다 한 프레임씩 저점 이상치가 들어와 롤 −6°·높이 +10 cm로 튐(최저 5점의 극값 민감성). **v3**: 구간별 하위 20% 중앙값을 표본으로 2-파라미터(피치·높이) 적합, 롤은 v1 차로 폭 전체에서 → 정차 중 이상치 소멸, 전 프레임 유효. 480~550 s 정차 = 좌회전 적색 신호 대기(SPaT 그룹 11 적색, 잔여 81 s 카운트다운과 일치). 그 구간 높이 +8 cm는 좌회전 경로 복도에 들어온 분리대 봉(+45 cm) 2구간이 최소제곱 시작점을 끌어올려 트리밍이 앞쪽 부분집합에 갇힌 결과(RTK 고도 ±3 mm, 차체 침하 없음) → **Theil–Sen 초기 적합**으로 교체 후 −1.2 cm(std 0.3), 전체 높이 std 8.1→2.2 cm | 완료 2026-12-21 |
| WM 가능성 | `scripts/worldmodel_feasibility.py` | `reports/worldmodel_feasibility.md` — (상태 31 + 행동 2)→Δ상태 MLP, 시간 분할 70/30, 1 s·5 s 롤아웃 vs persistence vs 물리 모델 | 완료 2026-12-21 |

## 추출 규칙 (`extract_bag.py`)
- bag connection 헤더의 msgdef를 `rosbags` typestore에 등록 → `can_msgs`, `decision_msgs`, `vdcl_v2x`, `acu_new_ioniqw_msgs` 등 커스텀 타입 역직렬화
- 메시지 → 평탄 컬럼 (`header.stamp.sec` 식), 배열은 list 컬럼, `list[dataclass]`(target_array, tf.transforms)는 행 전개(`_idx`)
- `CompressedImage` → `<topic>/<bag_ns>.jpg`, 대용량 `PointCloud2`(velodyne, ibeo) → `<topic>/<bag_ns>.npz` (`points` (N,F) float32, `fields`)
- 역직렬화 실패(`/cest_v2x/pim_rx`: 문자열 필드 비UTF-8 바이트)는 `raw` 컬럼으로 보존 → S5에서 별도 디코딩

## 기존 추출물을 쓰지 않는 이유
공유 폴더의 `all_unpacked_data/` CSV는 메시지 객체가 문자열 한 칸에 들어가고 PointCloud2 배열이 numpy repr로 잘려 있으며,
커스텀 타입 토픽은 0 byte였다(typestore 미등록). 상세는 `reports/bag_inspection.json`.

## S2·S3 결과 요약 (2026-12-21)
**문제 → 추적 과정**
1. 조향 보고값 `SWA_Report`가 로그 전체 0 → 조향 명령 `SWA_cmd`로 동정: R² 0.988, 지연 0.30 s. 그런데 축거 2.7 m(아이오닉 가정) 기준 유효 조향비 32.8 vs 차량 SW 조향비 18.0 → "응답 이득 0.55"가 남음
2. 원인 후보(액추에이터 추종 손실 / 축거 오류 / 슬립·언더스티어)를 가르려면 실측 조향각이 필요 → DBC 없는 CAN 1.63M 프레임을 ID별 8/16비트 필드로 쪼개 조향 명령·IMU·RTK와 상관분석 → `0x18F0090B` = J1939 **VDC2**(조향휠각 1/1024 rad, yaw rate 1/8192 rad/s), `0x18FEF1xx` = **CCVS**(차속 1/256 km/h) 식별. 표준 스케일 회귀 기울기 0.999(조향)·1.006(차속)
3. 실측 조향각은 명령을 **이득 1.000·지연 0.10 s**로 따름 → 추종 손실 아님. 자차 BSM 제원이 길이 7.71 m·정원 23명 → **소형버스**(아이오닉 아님) → 축거 가정을 2.7 m에서 버스 제원 기준 4.1 m(카운티급 전형값, 측정값 아님)로 교체해 재동정: 유효 조향비 21.7, 이득 0.81, 지연 0.20 s. **축거와 조향비는 yaw rate 모델에서 곱 L·ratio ≈ 89 m로만 식별**되므로 L 가정은 피팅 품질에 영향 없고 보고되는 조향비·이득 숫자만 바꾼다
4. 속도 구간별 이득: 1~7 m/s에서 0.83 일정, 9~12 m/s에서 0.65로 하락 → 저속 상수는 SW 조향비 가정(17.7)과 실제 기하(≈21)의 차이, 속도 의존 하락은 **언더스티어 K_us ≈ 0.012 s²/m(6.6 deg/g)** (2-파라미터 회귀 g = g0/(1+K_us/L·v²), g0 = 0.865)

**측위(S3)**
- IMU 가속도 원시값은 샘플 중복·스파이크(|a| 표준편차 7 m/s²)로 직접 사용 불가 → 2 Hz LPF + 정차 바이어스 + 스케일 0.64 보정 후 사용(단일 주행 내 보정이라 낙관적)
- 휠속도(CAN CCVS)+자이로 dead-reckoning: 5/10/30/60 s 종단 오차 0.19/0.36/1.03/1.98 m. 가속도 적분은 60 s에 160 m로 발산
- EKF(상태 x,y,θ,v,자이로 바이어스): RTK 관측 0.05 s → RMSE 0.05 m, **1 s → 0.21 m**, 5 s → 2.65 m, 20 s → 28 m

**한계**: 단일 주행 814 s, 수동 튜닝 Q/R, 축거 4.1 m는 제원 추정값(L·ratio 곱만 식별 가능)

## S4 결과 요약 (2026-12-21)
- Velodyne 16,123 프레임, 지면 제거 후 장애물 점 40%. Automobile_2d 28빔 ADAS 프리셋으로 에뮬레이션한 raycast 관측: 전방 150 m 빔 적중률 83%, 측면 60 m 87~98%, 후방 50 m 93% → 시뮬레이터 관측이 실도로에서는 대부분 "포화 아님" 상태
- 차량 자체 추적기(target_array)는 점 객체(bbox≈0). LiDAR 확인율(반경 4 m, 점 ≥5): 2–20 m 75.1%, 20–40 m 53.8%, 40–60 m 24.9%, 60–80 m 0.3%. 시간 오프셋·Frenet·좌표 오프셋 가설 기각, 추적기=객체 중심/LiDAR=근접면 확인, 원거리 타깃은 LiDAR 외 소스(V2X·지도)
- TTC: 정지 장애물 가정으로는 이동 프레임의 48.6%가 2 s 미만이지만, LiDAR range rate로 상대속도를 넣으면 4.3%로 감소. 원인은 선행 자율주행 버스 추종(평균 4.7 m 간격, 6 m/s) 구간 → **TTCSafetyShield는 상대속도 기반이어야 함**(Automobile_2d 반영 항목)
- 한계: 점군이 차량 프레임으로 변환돼 센서 채널·장착 복원 불가, 지면 제거는 z 임계만, 단일 주행

## S5 결과 요약 (2026-12-21)
- SPaT·정지선: 차량 SW가 V2X로 만든 가상 정지선 19개(차로별 중복 포함, 교차로 9개). 통과 19건 중 녹색 15, 적색 2(교차로 483 한 곳의 두 차로 타깃 — 정지선 9.5 m 앞에서 정지한 뒤 통과, 통과 시점 phase는 신호그룹 매칭·SPaT 지연 때문에 불확실), unavailable 2. 적색 접근 7곳 모두 정지선 전방 8~10 m에서 정지 → V2X 신호 준수 거동 확인
- BSM 선행 버스 vs LiDAR 복도 거리: 겹치는 표본 15건뿐, 잔차 중앙값 +10 m(기준점 차이+측위 오차) → 결론 보류
- 판단 로그: 차로변경 실행 4회(프레임 3.8%), 속도제한 모드 2회, 자동화 100%

## 월드모델 구축·실증 가능성 판단 (2026-12-21, `worldmodel/` 실험 반영)

### 1차: 자유형 MLP (`scripts/worldmodel_feasibility.py`)
(상태 31 + 행동 2) → Δ상태 MLP 256×256, 시간 순 70/30. 5 s 롤아웃 MAE v: 물리 0.17 < persistence 0.49 < MLP 0.67, yaw: 물리 0.0032 < persistence 0.016 < MLP 0.023. 관측(raycast)은 MLP 0.49 vs persistence 0.13.

### 2차: physics-informed WM (`worldmodel/train_pwm.py`, 20-step 롤아웃 학습, GRU 환경 잠재 + bicycle 사전구조 + 잔차)
| 5 s 롤아웃 MAE | physics on | physics off | persistence | 물리-only | 정지세계 warp |
|---|---:|---:|---:|---:|---:|
| v (m/s) | 0.168 | 0.185 | 0.482 | 0.167 | — |
| yaw_rate (rad/s) | 0.0029 | 0.0121 | 0.0157 | 0.0032 | — |
| raycast 28빔 | 0.166 | 0.170 | **0.122** | — | 0.206 |
| d_front/80 | 0.265 | 0.271 | **0.122** | — | — |

| 대상 | 판단 | 근거 |
|---|---|---|
| 자차 동역학 월드모델 | **성립하되 물리 사전구조가 필수** | physics on = 물리-only, physics off는 yaw 4배 악화. 11k 샘플에서 신경망은 자전거 공식을 스스로 못 배운다 |
| 환경 관측 월드모델 | **이 데이터로는 불가** | GRU 잠재도, "정지 세계 + 자차 운동" 물리 warp도 persistence를 못 이김. 같은 도로를 따라가면 raycast 분포가 거의 바뀌지 않아 persistence가 상한. 더 많은 주행·노선·동적 객체 라벨 필요 |
| 이미지 월드모델 | 불가 | 24k 프레임·단일 장면 |
| Automobile_2d 정책 실증 (오프라인) | **수행 (4차, v1~v3)** — 직선에서는 방향 일치, 급회전에서 반대 조향, 전체는 단순 규칙보다 못함. 안전 필터 개입률만 예측과 정합 | 실도로 전이 미확인. 급곡률·버스 동역학·클러터 재학습 필요 |
| Automobile_2d 차량 모델 실증 | **수행 (3차)** | 시뮬레이터 `vehicle.py`를 실제 제어 로그로 구동: 승용차 기본 1.27 m → bus_sejong 0.39 m (5 s FDE) |
| 시뮬레이터 closed-loop 재생 | 가능 | 세종 ITS 노드링크(Phase 7)와 같은 지역. RTK 궤적을 경로로, BSM 주변 버스를 IDM 대신 재생 |

### 3차: 시뮬레이터 차량 모델 실증 (`worldmodel/sim_vehicle_replay.py`)
Automobile_2d의 `src/env/vehicle.py`(Phase 10 커밋)를 수정 없이 import해 실제 CAN 조향각·차속으로 구동하고 RTK 궤적과 비교(5 s 개루프, 창 197개, v > 1 m/s).

| 설정 | 5 s FDE 평균 | 중앙값 | 90분위 | 종단 heading 오차 |
|---|---:|---:|---:|---:|
| A 승용차 기본 (L 2.5) | 1.27 m | 0.73 | 3.09 | 3.69° |
| B 버스 축거만 (L 4.1) | 0.43 m | 0.39 | 0.80 | 0.69° |
| C `bus_sejong.yaml` (L 4.1 + 지연 0.2 s + K_us 0.012) | **0.39 m** | 0.37 | 0.67 | 0.71° |

→ 시뮬레이터의 실제 코드 경로(지연 큐, L_eff)가 실차 궤적을 5 s에 0.39 m로 재현한다. 축거 교정이 오차의 2/3를 줄이고(A→B), Phase 10 P1의 지연·언더스티어 항이 나머지를 더 줄인다(B→C, 90분위 0.80→0.67 m). 정책(PPO/Dreamer) 실증은 체크포인트가 있어야 가능.

### 4차: 정책 오프라인 실증 (Automobile_2d `scripts/eval_offline_real.py`, 다른 PC에서 실행, 2026-12-21)
7개 시나리오 PPO(v2_iter3) + 룰 기반 스킬 러너에 실로그 관측(raycast 28빔·속도·조향각; goal은 전방 20 m 가상점, lane_offset·lane_sense는 0)을 넣고 실제 명령과 비교. 병합 16,123 프레임.

| 지표 | 결과 | 읽는 법 |
|---|---|---|
| 조향 변화 부호 일치율 | 0.50~0.53 (전 정책) | **우연 수준**. 정책이 실주행 조향을 재현하지 못함 |
| 적분 조향각 상관 | 대부분 음수, `static_avoidance`만 +0.46 (MAE 27°) | 단일 양성 신호 1개, 그러나 오차 27°면 실용적 일치는 아님 |
| 가감속 상관 r | −0.03~+0.09 | 역시 우연 수준 |
| 안전 필터 개입률 | 정지 가정 41.7% / 상대속도 6.7% | **실로그 예측(48.6% / 4.3%)과 정합** — 유일하게 검증된 항목 |

판단: 정책 자체의 실도로 전이는 **확인되지 않았다**. 조향·가감속 일치도는 우연 수준이며, ax MAE "개선"은 필터가 덜 개입한 기계적 결과다. 검증된 것은 (1) 상대속도 기반 TTC 안전 필터가 실도로 관측에서 설계대로 동작한다는 점, (2) 시뮬레이터 정책이 실도로의 "빔이 거의 항상 맞는" 관측 분포에 취약하다는 점이다. 주된 교란 요인은 goal·차선 정보 부재(정책이 도로 형상을 모름)이므로, 로그의 경로 중심선에서 뽑은 실제 goal·lane_offset·곡률로 재평가하는 것이 다음 단계다(`controls_20hz_v2.csv`).

**v2·v3 재평가 (실제 경로 중심선 기반 goal·lane_offset·곡률 투입, 리셋 없는 조향 각속도 비교):**

| 구간 (프레임) | PPO 7개 정책 (lag 0) | 고정 규칙 `a_delta = clip(goal_θ/0.3)` | 읽는 법 |
|---|---|---|---|
| 직선 \|κ\|<0.005 (12,175) | 부호 0.51~0.57, r +0.06~+0.19 | 부호 0.63, r +0.12 | 학습 분포 안에서는 정책도 방향을 맞힘 |
| 완만 0.005~0.02 (3,485) | 부호 0.41~0.50, r +0.06~+0.24 | 부호 0.72, r +0.25 | 규칙이 앞섬 |
| 교차로 회전 \|κ\|>0.02 (463) | **부호 0.23~0.57, r −0.41~+0.10** (static_avoidance·스킬 러너만 0.5 초과) | **부호 0.79, r +0.59** | 대부분 정책이 반대로 조향 |

- 원인(v3 진단): 모든 정책에서 r(a_delta, 현재 조향각) = −0.27~−0.71. 정책이 "현재 조향각을 0으로 되돌리는 복원 스프링"처럼 동작하며, 학습 곡률(\|κ\|≲0.005)을 넘는 급회전(최대 0.058, 조향휠 321°)에서는 복원 명령이 지배해 방향이 뒤집힌다. 부호 규약은 실차·시뮬레이터 모두 좌회전 양수로 일치 확인. 최적 지연 0.4 s는 조향각 평균회귀 대조군과 겹쳐 지연 보정으로는 회복되지 않음. 관측 정규화를 평가용 버스 설정에서 학습 당시 설정으로 되돌린 대조 실험에서 복원 상관이 0.06~0.18 약해졌지만(예: static_avoidance −0.42→−0.27) 급회전 역조향은 그대로 남아, 복원 스프링의 일부만 평가 설정 산물이고 본체는 정책의 곡률 분포 밖 거동이다.
- 판단: 가상 goal을 실제 goal로 바꾸자 직선·완만 구간에서는 정책이 유의한 양의 상관을 보이지만, 급회전에서 붕괴하고 전체로는 goal 방향 비례 조향이라는 단순 규칙(부호 0.66)보다 못하다. **시뮬레이터 정책의 실도로 전이는 미확인**이 최종 결론이며, 재학습 과제는 급곡률·버스 동역학(P1)·도로변 클러터(P3) 도메인 확장이다.

주의: 모두 단일 주행 814 s·CPU 1분 수준의 가벼운 실험이다. 결론의 방향(물리 사전구조 필수, 환경 WM 데이터 한계)은 분명하지만 수치 자체는 노선 하나의 결과다.

→ 권고: (1) RSSM 동역학 헤드에 bicycle 사전구조(L·ratio, 지연, 언더스티어)를 넣고 잔차만 학습, (2) TTCSafetyShield를 상대속도 기반으로 교체, (3) 정책 실증은 로컬 체크포인트로 오프라인 action agreement부터
