"""환경 월드모델의 물리 베이스라인: '정지 세계 + 자차 운동' 가정.

현재 프레임의 장애물 점군을 자차의 실제 상대 운동(RTK, 시점 s0→s0+k)으로 좌표 변환한 뒤 28빔을 다시 캐스팅하면
'움직이는 물체가 없다면 k스텝 뒤 raycast가 어떻게 보일지'가 나온다. 이것이 persistence보다 좋으면
환경 월드모델에도 물리 사전구조(ego-motion warp)를 넣어야 한다는 뜻. 검증 구간(시간 순 뒤 30%)에서 1 s·5 s 평가.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SUITE = [("front_long", 0.0, 15.0, 8, 150.0), ("front_left", 60.0, 45.0, 6, 60.0), ("front_right", -60.0, 45.0, 6, 60.0), ("rear", 180.0, 75.0, 8, 50.0)]
BEAM_AZ = np.array([((a + 180) % 360) - 180 for _, c, h, n, _ in SUITE for a in np.linspace(c - h, c + h, n)])
BEAM_RMAX = np.array([r for _, _, _, n, r in SUITE for _ in range(n)])
HALF = 2.0


def cast(x, y):
    r = np.hypot(x, y); az = np.degrees(np.arctan2(y, x)); out = BEAM_RMAX.copy()
    for k, (a, rmax) in enumerate(zip(BEAM_AZ, BEAM_RMAX)):
        m = np.abs(((az - a + 180) % 360) - 180) <= HALF
        if m.any():
            out[k] = min(rmax, r[m].min())
    return out / BEAM_RMAX


def quat_to_yaw(x, y, z, w):
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


ex = Path("data/extracted")
F = pd.read_parquet("data/derived/lidar_features.parquet").sort_values("bag_ns").reset_index(drop=True)
odom = pd.read_parquet(ex / "rt_odom.parquet")
to = odom["bag_ns"].to_numpy(np.int64); ox = odom["pose.pose.position.x"].to_numpy(); oy = odom["pose.pose.position.y"].to_numpy()
oyaw = np.unwrap(quat_to_yaw(odom["pose.pose.orientation.x"], odom["pose.pose.orientation.y"], odom["pose.pose.orientation.z"], odom["pose.pose.orientation.w"]).to_numpy())
tf = F["bag_ns"].to_numpy(np.int64)
px, py, pyaw = np.interp(tf, to, ox), np.interp(tf, to, oy), np.interp(tf, to, oyaw)
beams = [f"beam{k:02d}" for k in range(28)]
B = F[beams].to_numpy()
n = len(F); ntr = int(n * 0.7)
res = {}
for H in (20, 100):
    e_warp, e_pers = [], []
    for s0 in range(ntr, n - H - 1, H):
        P = np.load(ex / F["file"].iloc[s0])["points"] if "file" in F else None
        if P is None:
            vel = pd.read_parquet(ex / "velodyne_pointcloud.parquet", columns=["bag_ns", "file"])
            F["file"] = F["bag_ns"].map(dict(zip(vel["bag_ns"], vel["file"])))
            P = np.load(ex / F["file"].iloc[s0])["points"]
        m = (P[:, 2] > 0.3) & (P[:, 2] < 3.5); X0, Y0 = P[m, 0], P[m, 1]
        # 점군을 월드(UTM)로 올렸다가 k스텝 뒤 자차 프레임으로 내림
        c0, s0_ = np.cos(pyaw[s0]), np.sin(pyaw[s0])
        WX = px[s0] + c0 * X0 - s0_ * Y0; WY = py[s0] + s0_ * X0 + c0 * Y0
        for k in range(1, H + 1):
            j = s0 + k; ck, sk = np.cos(pyaw[j]), np.sin(pyaw[j])
            dx, dy = WX - px[j], WY - py[j]
            xe = ck * dx + sk * dy; ye = -sk * dx + ck * dy
            pred = cast(xe, ye)
            e_warp.append(np.abs(pred - B[j])); e_pers.append(np.abs(B[s0] - B[j]))
    res[H] = (np.mean(e_warp), np.mean(e_pers), len(e_warp) // H)
md = ["# 환경 물리 베이스라인: 정지 세계 + 자차 운동 warp (검증 구간)", "", "| 지평 | 창 수 | warp MAE (28빔 평균) | persistence MAE |", "|---|---:|---:|---:|"]
for H, (w, p, nw) in res.items():
    md.append(f"| {H*0.05:.0f} s | {nw} | {w:.4f} | {p:.4f} |")
md += ["", "- warp < persistence 이면 raycast 변화의 대부분이 '자차가 움직여서' 생긴 것이고, 환경 월드모델은 ego-motion warp를 사전구조로 두고 동적 물체·신규 가시 영역만 학습해야 한다",
       "- warp ≈ persistence 이면 20 Hz 5 s 안에서는 장면이 거의 안 변하므로 persistence가 사실상 상한이며, 이 데이터로 환경 월드모델을 평가하기 어렵다"]
Path("worldmodel/static_warp_results.md").write_text("\n".join(md), encoding="utf-8"); print("\n".join(md))
