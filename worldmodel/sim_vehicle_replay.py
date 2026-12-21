"""3차: Automobile_2d 시뮬레이터의 차량 모델 코드(src/env/vehicle.py)를 실제 제어 로그로 구동해 RTK 궤적과 비교.

- 시뮬레이터 코드는 수정 없이 import (참조 클론: ../Automobile_2d_ref). 조향은 CAN VDC2 실측 조향휠각/steer_ratio,
  속도는 CAN CCVS 실측(매 스텝 덮어씀 → 위치·heading 오차가 조향/yaw 모델만 반영).
- 설정 비교: A 승용차 기본(wheelbase 2.5, 지연 0, 언더스티어 0) / B 버스 축거만(4.1) / C bus_sejong.yaml 전체(4.1, 지연 0.2 s, K_us 0.012)
- 평가: 5 s 개루프 창(시작 상태 RTK) 종단 위치 오차 FDE, 평균 위치 오차 ADE, 종단 heading 오차. 전 구간(v>1 m/s).
출력: worldmodel/sim_vehicle_replay.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2] / "Automobile_2d_ref"
sys.path.insert(0, str(REPO))
from src.env.types import VehicleParams, VehicleState  # noqa: E402
from src.env.vehicle import Vehicle  # noqa: E402

DT = 0.05


def quat_to_yaw(x, y, z, w):
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


ex = Path("data/extracted")
odom = pd.read_parquet(ex / "rt_odom.parquet"); t0 = int(odom["bag_ns"].iloc[0])
odom["t"] = (odom["bag_ns"].to_numpy(np.int64) - t0) / 1e9
yaw_u = np.unwrap(quat_to_yaw(odom["pose.pose.orientation.x"], odom["pose.pose.orientation.y"], odom["pose.pose.orientation.z"], odom["pose.pose.orientation.w"]).to_numpy())
cd = pd.read_parquet(ex / "can_decoded.parquet"); can0 = int(pd.read_parquet(ex / "can_chassis_rx.parquet", columns=["bag_ns"])["bag_ns"].iloc[0]); off = (can0 - t0) / 1e9
vdc = cd[cd["src"] == "VDC2"]; ccvs = cd[cd["src"] == "CCVS"]
tg = np.arange(1, odom["t"].iloc[-1] - 1, DT)
X = np.interp(tg, odom["t"], odom["pose.pose.position.x"]); Y = np.interp(tg, odom["t"], odom["pose.pose.position.y"]); TH = np.interp(tg, odom["t"], yaw_u)
V = np.interp(tg, ccvs["t"].to_numpy() + off, ccvs["speed_kmh"].to_numpy() / 3.6)
SWA = np.interp(tg, vdc["t"].to_numpy() + off, vdc["swa_deg"].to_numpy())
SWA_OFF = 12.8  # kinematics_fit_can_L4.1: CAN 조향휠각 영점(deg)

bus = yaml.safe_load(open(REPO / "configs" / "vehicle" / "bus_sejong.yaml", encoding="utf-8"))["vehicle_params"]
configs = {
    "A 승용차 기본 (L 2.5, 지연 0, K_us 0)": dict(wheelbase=2.5, steer_delay_s=0.0, understeer_k=0.0),
    "B 버스 축거만 (L 4.1)": dict(wheelbase=4.1, steer_delay_s=0.0, understeer_k=0.0),
    "C bus_sejong.yaml (L 4.1, 지연 0.2, K_us 0.012)": dict(wheelbase=bus["wheelbase"], steer_delay_s=bus["steer_delay_s"], understeer_k=bus["understeer_k"]),
}
RATIO = bus["steer_ratio"]
W = int(5.0 / DT); stride = W // 2
rows = []
for name, kw in configs.items():
    params = VehicleParams(max_steer_rate=50.0, max_steer_angle=1.0, **kw)  # δ가 실측을 그대로 따르도록 슬루 제한 해제
    fde, ade, hde, n = [], [], [], 0
    for s in range(0, len(tg) - W - 1, stride):
        if (V[s: s + W] < 1.0).any():
            continue
        veh = Vehicle(params, VehicleState(x=X[s], y=Y[s], theta=TH[s], v=V[s], delta=np.deg2rad((SWA[s] - SWA_OFF) / RATIO)))
        errs = []
        for k in range(s, s + W):
            delta_t = np.deg2rad((SWA[k] - SWA_OFF) / RATIO)
            a_delta = (delta_t - veh.state.delta) / (params.max_steer_rate * DT)
            veh.step(np.array([a_delta, 0.0, 0.0]), DT)
            st = veh.state
            veh.state = VehicleState(x=st.x, y=st.y, theta=st.theta, v=V[k + 1], delta=st.delta)  # 속도는 실측으로 고정
            errs.append(np.hypot(st.x - X[k + 1], st.y - Y[k + 1]))
        fde.append(errs[-1]); ade.append(np.mean(errs)); hde.append(abs(wrap(veh.state.theta - TH[s + W]))); n += 1
    rows.append((name, n, np.mean(fde), np.median(fde), np.percentile(fde, 90), np.mean(ade), np.degrees(np.mean(hde))))

md = ["# 3차: Automobile_2d `vehicle.py` 실로그 구동 — 5 s 개루프 궤적 오차 (전 구간, v > 1 m/s)", "",
      f"- 시뮬레이터 코드: Automobile_2d `{REPO.name}` (commit Phase 10), 수정 없이 import. 조향 입력 = CAN VDC2 실측 조향휠각 / steer_ratio {RATIO}, 속도 = CAN 실측(매 스텝 고정)",
      f"- 창 5 s, 시작 상태 RTK, 지평 {W} 스텝, 창 수 {rows[0][1]}", "",
      "| 설정 | FDE 평균 (m) | FDE 중앙값 | FDE 90분위 | ADE 평균 | 종단 heading 오차 (deg) |", "|---|---:|---:|---:|---:|---:|"]
for name, n, f, fm, f9, a, h in rows:
    md.append(f"| {name} | {f:.2f} | {fm:.2f} | {f9:.2f} | {a:.2f} | {h:.2f} |")
md += ["", "## 해석", "",
       "- A→B: 축거만 바꿔도 heading·위치 오차가 크게 줄면 '차종에 맞는 축거'가 1순위 교정 항목",
       "- B→C: 지연·언더스티어 항(P1)이 추가로 오차를 줄이면 Phase 10 P1 구현이 실로그에서 검증된 것",
       "- 이 결과는 시뮬레이터의 실제 코드 경로(Vehicle.step → kinematic_bicycle_step, 지연 큐, L_eff)를 통과한 수치이므로 '시뮬레이터 차량 모델 실증'에 해당한다. 정책(PPO/Dreamer) 실증은 체크포인트가 있어야 가능"]
Path("worldmodel/sim_vehicle_replay.md").write_text("\n".join(md), encoding="utf-8"); print("\n".join(md))
