# DATA CARD — 세종 테스트베드 자율주행 실증 주행 로그 (재추출본)

- 원본: ROS1 bag v2.0, 13.3 GB, 3,208,921 메시지, 40 토픽 (원본·영상·포인트클라우드 비공개)
- 수집: 2021-11-24 10:34:43 ~ 10:48:17 (814 s), 세종시 자율주행 테스트베드, 소형버스 기반 자율주행차 (국책과제 실증; BSM 제원 길이 7.71 m·정원 23명)
- 재추출: `scripts/extract_bag.py` (rosbags, bag 내장 msgdef 등록)

## 토픽별 추출 결과

| 토픽 | 행 수 | 메시지 수 | 평균 Hz | 역직렬화 실패 | 파일 |
|---|---:|---:|---:|---:|---|
| `/acu_new_ioniqw` | 40,717 | 40,717 | 50.0 | 0 | `acu_new_ioniqw.parquet` |
| `/acu_new_ioniqw_TX` | 20,358 | 20,358 | 25.0 | 0 | `acu_new_ioniqw_TX.parquet` |
| `/can/acu_new_ioniqw/tx` | 75,156 | 75,156 | 92.3 | 0 | `can_acu_new_ioniqw_tx.parquet` |
| `/can/chassis/rx` | 1,630,673 | 1,630,673 | 2002.5 | 0 | `can_chassis_rx.parquet` |
| `/cest_v2x/bsm_rx` | 3,510 | 3,510 | 5.5 | 0 | `cest_v2x_bsm_rx.parquet` |
| `/cest_v2x/bsm_tx` | 8,142 | 8,142 | 10.0 | 0 | `cest_v2x_bsm_tx.parquet` |
| `/cest_v2x/pim_rx` | 814 | 814 | 1.0 | 814 | `cest_v2x_pim_rx.parquet` |
| `/cest_v2x/spat_rx` | 8,143 | 8,143 | 10.0 | 0 | `cest_v2x_spat_rx.parquet` |
| `/cest_v2x/tcp_raw` | 12,467 | 12,467 | 15.3 | 0 | `cest_v2x_tcp_raw.parquet` |
| `/cest_v2x/tcp_tx_raw` | 8,142 | 8,142 | 10.0 | 0 | `cest_v2x_tcp_tx_raw.parquet` |
| `/cest_v2x/virtual_target_array` | 2,668 | 1,629 | 3.3 | 0 | `cest_v2x_virtual_target_array.parquet` |
| `/decision_maker_result` | 16,285 | 16,285 | 20.0 | 0 | `decision_maker_result.parquet` |
| `/dynamic_mlc_cmd1` | 8,143 | 8,143 | 10.0 | 0 | `dynamic_mlc_cmd1.parquet` |
| `/front_camera/image_raw/compressed` | 24,421 | 24,421 | 30.0 | 0 | `front_camera_image_raw_compressed.parquet` |
| `/gui_msg` | 8,143 | 8,143 | 10.0 | 0 | `gui_msg.parquet` |
| `/host_vehicle_filter_msg` | 40,714 | 40,714 | 50.0 | 0 | `host_vehicle_filter_msg.parquet` |
| `/ibeo_pointcloud` | 20,357 | 20,357 | 25.0 | 0 | `ibeo_pointcloud.parquet` |
| `/ibeo_status` | 20,357 | 20,357 | 25.0 | 0 | `ibeo_status.parquet` |
| `/ilgps_utm` | 20,356 | 20,356 | 25.0 | 0 | `ilgps_utm.parquet` |
| `/inlane_target_array` | 22,909 | 16,036 | 28.1 | 0 | `inlane_target_array.parquet` |
| `/int_motion_planner_result` | 16,100 | 16,100 | 19.8 | 0 | `int_motion_planner_result.parquet` |
| `/int_target_array` | 16,285 | 16,285 | 20.0 | 0 | `int_target_array.parquet` |
| `/left_target_array` | 19,926 | 16,036 | 24.5 | 0 | `left_target_array.parquet` |
| `/mpc_manager_result` | 20,356 | 20,356 | 25.0 | 0 | `mpc_manager_result.parquet` |
| `/ped_motion_planner_result` | 16,285 | 16,285 | 20.0 | 0 | `ped_motion_planner_result.parquet` |
| `/right_target_array` | 16,064 | 16,035 | 19.7 | 0 | `right_target_array.parquet` |
| `/route_manager_center_line` | 16,285 | 16,285 | 20.0 | 0 | `route_manager_center_line.parquet` |
| `/route_manager_lane` | 16,285 | 16,285 | 20.0 | 0 | `route_manager_lane.parquet` |
| `/route_manager_result` | 16,285 | 16,285 | 20.0 | 0 | `route_manager_result.parquet` |
| `/rt/fix` | 162,792 | 162,792 | 199.9 | 0 | `rt_fix.parquet` |
| `/rt/imu` | 162,792 | 162,792 | 199.9 | 0 | `rt_imu.parquet` |
| `/rt/nav_status` | 162,793 | 162,793 | 199.9 | 0 | `rt_nav_status.parquet` |
| `/rt/odom` | 162,792 | 162,792 | 199.9 | 0 | `rt_odom.parquet` |
| `/rt/pos_type` | 162,793 | 162,793 | 199.9 | 0 | `rt_pos_type.parquet` |
| `/rt/time_ref` | 16,278 | 16,278 | 20.0 | 0 | `rt_time_ref.parquet` |
| `/rt/vel` | 162,770 | 162,770 | 199.9 | 0 | `rt_vel.parquet` |
| `/svm/image_raw/compressed` | 8,387 | 8,387 | 10.3 | 0 | `svm_image_raw_compressed.parquet` |
| `/tf` | 40,700 | 40,700 | 50.0 | 0 | `tf.parquet` |
| `/vehicle_motion_planner_result` | 16,186 | 16,186 | 19.9 | 0 | `vehicle_motion_planner_result.parquet` |
| `/velodyne_pointcloud` | 16,123 | 16,123 | 19.8 | 0 | `velodyne_pointcloud.parquet` |

## 주행 요약 (RTK 오도메트리 `/rt/odom`, UTM)

- 주행 거리: **4.05 km** (연속 위치차 합)
- 속도: 평균 4.97 m/s, 이동 중 평균 7.41 m/s, 최대 11.41 m/s (41.1 km/h)
- 정차(<0.5 m/s) 비율: 33.0% of 162,792 샘플, 기록 시간 814.2 s
- 위치 공분산 중앙값: x 1.06e-03, y 9.87e-04

## 측위 품질

| pos_type | 비율 |
|---|---:|
| RTK_INTEGER | 99.08% |
| POINT_POSITION | 0.79% |
| RTK_FLOAT | 0.14% |

| nav_status | 비율 |
|---|---:|
| READY | 100.00% |

## 제어 명령 (`/acu_new_ioniqw_TX`)

- 조향 명령 SWA_cmd: 범위 [-304.5, 303.8] deg, 표준편차 39.72
- 가감속 명령 Ax_cmd: 범위 [-1.62, 1.00] m/s², 표준편차 0.492
- MDPS_Enable(조향 자동) 비율 0.0%, ACC_Enable 비율 0.0%

## 센서

- 전방 카메라: 24,421 프레임, 30.0 Hz, 평균 73 KB/프레임 (bgr8; jpeg compressed bgr8)
- Velodyne: 16,123 프레임, 19.8 Hz, 프레임당 점 수 평균 16,869 (min 11,814, max 23,398), 필드 ['x', 'y', 'z', 'intensity']

## V2X

- SPaT: 8,143 건, 교차로 ID 15개, 직진 phaseStatus 분포 {3: 3633, 0: 2289, 5: 1764, 9: 332, 7: 125}
- BSM(주변 차량): 3,510 건, 차량번호 4대, 속도 범위 [0.0, 163.8]
- PIM(경로 전달): 814 건, 문자열 필드 비UTF-8 바이트로 역직렬화 실패 → raw 보존, S5에서 디코딩

## 한계

- 단일 주행 814 s → 모델 일반화 주장 불가, 파이프라인·방법론 검증용
- 카메라·LiDAR·좌표 원본은 비공개. 본 카드의 수치는 집계값만 포함