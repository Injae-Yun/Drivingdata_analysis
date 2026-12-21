"""교정 드리프트 감시 데모: 매 프레임 근거리 바닥 점에 평면을 맞춰 LiDAR 좌표계의 피치·롤·높이가 시간에 따라 어떻게 흔들리는지 본다.

- 바닥 평면 z = a·x + b·y + c  → pitch ≈ atan(a) (전방 기울기), roll ≈ atan(b) (좌우 기울기), c = 바닥 높이 오프셋
- 입력: 거리 3~25 m, z < 0.6 m 점 → 최소제곱 + 잔차 10 cm 안쪽만 남겨 2회 재적합 (간이 RANSAC)
- 비교: IMU 자세(쿼터니언)에서 뽑은 차체 피치·롤의 변화, 자차 가감속(브레이킹 시 전방 숙임) → 빠른 성분은 차체 동역학, 느린 성분(30 s 중앙값)은 교정 드리프트 후보
출력: reports/ground_plane_drift.md, ground_plane_drift.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

ex = Path("data/extracted"); stride = int(sys.argv[1]) if len(sys.argv) > 1 else 2
vel = pd.read_parquet(ex / "velodyne_pointcloud.parquet").iloc[::stride].reset_index(drop=True)
t0 = int(vel["bag_ns"].iloc[0]); t = (vel["bag_ns"].to_numpy(np.int64) - t0) / 1e9
rows = []
for i, f in enumerate(vel["file"]):
    P = np.load(ex / f)["points"]; x, y, z = P[:, 0], P[:, 1], P[:, 2]
    r = np.hypot(x, y); m = (r > 3) & (r < 25) & (z < 0.6) & (z > -1.5)
    X = np.c_[x[m], y[m], np.ones(m.sum())]; Z = z[m]
    ok = np.ones(len(Z), bool)
    for _ in range(3):
        a, b, c = np.linalg.lstsq(X[ok], Z[ok], rcond=None)[0]
        res = Z - (a * X[:, 0] + b * X[:, 1] + c); ok = np.abs(res) < 0.10
        if ok.sum() < 200:
            break
    rows.append((t[i], np.degrees(np.arctan(a)), np.degrees(np.arctan(b)), c * 100, int(ok.sum()), float(np.std(res[ok]) * 100)))
G = pd.DataFrame(rows, columns=["t", "pitch_deg", "roll_deg", "height_cm", "n_inlier", "resid_cm"])

# IMU 자세·가감속
imu = pd.read_parquet(ex / "rt_imu.parquet"); imu["t"] = (imu["bag_ns"].to_numpy(np.int64) - t0) / 1e9
qx, qy, qz, qw = [imu[f"orientation.{k}"].to_numpy() for k in "xyzw"]
imu_pitch = np.degrees(np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1)))
imu_roll = np.degrees(np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
G["imu_pitch"] = np.interp(G["t"], imu["t"], imu_pitch); G["imu_roll"] = np.interp(G["t"], imu["t"], imu_roll)
odom = pd.read_parquet(ex / "rt_odom.parquet", columns=["bag_ns", "twist.twist.linear.x"]); odom["t"] = (odom["bag_ns"].to_numpy(np.int64) - t0) / 1e9
G["v"] = np.interp(G["t"], odom["t"], odom["twist.twist.linear.x"]); G["ax"] = np.gradient(G["v"], G["t"])
win = int(30 / (0.05 * stride)) | 1
for c in ("pitch_deg", "roll_deg", "height_cm"):
    G[c + "_slow"] = median_filter(G[c].to_numpy(), size=win, mode="nearest")
    G[c + "_fast"] = G[c] - G[c + "_slow"]
G.to_parquet("data/derived/ground_plane.parquet", index=False)

def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[m], b[m])[0, 1])

md = ["# 교정 드리프트 감시 데모 — LiDAR 바닥 평면 적합 (매 프레임)", "",
      f"- 프레임 {len(G):,} (stride {stride}), 평면 적합 inlier 평균 {G['n_inlier'].mean():,.0f}점, 잔차 표준편차 평균 {G['resid_cm'].mean():.1f} cm",
      "", "| 성분 | 평균 | 표준편차 | 느린 성분(30 s 중앙값) 범위 | 빠른 성분 표준편차 |", "|---|---:|---:|---:|---:|"]
for c, u in (("pitch_deg", "°"), ("roll_deg", "°"), ("height_cm", "cm")):
    md.append(f"| {c} | {G[c].mean():+.2f}{u} | {G[c].std():.2f}{u} | {G[c+'_slow'].min():+.2f} ~ {G[c+'_slow'].max():+.2f}{u} | {G[c+'_fast'].std():.2f}{u} |")
md += ["", f"- 빠른 피치 성분 vs 자차 가감속 상관: {corr(G['pitch_deg_fast'].to_numpy(), G['ax'].to_numpy()):+.3f} (브레이킹 시 차체가 앞으로 숙이면 바닥이 들려 보임 → 음의 상관이 정상)",
       f"- 빠른 피치 성분 vs IMU 피치 변화 상관: {corr(G['pitch_deg_fast'].to_numpy(), (G['imu_pitch']-median_filter(G['imu_pitch'].to_numpy(), size=win, mode='nearest')).to_numpy()):+.3f}",
       f"- 빠른 롤 성분 vs IMU 롤 변화 상관: {corr(G['roll_deg_fast'].to_numpy(), (G['imu_roll']-median_filter(G['imu_roll'].to_numpy(), size=win, mode='nearest')).to_numpy()):+.3f}",
       "", "## 읽는 법", "",
       "- **느린 성분**이 0 근처에서 일정하면 LiDAR 외부 파라미터(장착 각도·높이)가 주행 중 틀어지지 않은 것. 느린 성분이 시간에 따라 흘러가면 교정 드리프트 또는 노면 경사 변화(언덕)이며, 둘을 가르려면 IMU 피치의 느린 성분과 비교한다.",
       "- **빠른 성분**은 차체 동역학(가감속 피칭, 코너링 롤)과 노면 요철이다. IMU 자세 변화와 상관이 높으면 센서가 아니라 차체가 움직인 것.",
       "- 1°의 피치 오차는 50 m 앞에서 87 cm 높이 오차가 된다. 이 그래프가 운행 중 계속 그려지고 있으면 '교정이 틀어졌다'를 사람이 어지럼을 느끼듯 감지할 수 있다."]
Path("reports/ground_plane_drift.md").write_text("\n".join(md), encoding="utf-8"); print("\n".join(md))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
ax[0].plot(G["t"], G["pitch_deg"], lw=0.5, alpha=0.6, label="plane pitch (per frame)"); ax[0].plot(G["t"], G["pitch_deg_slow"], lw=2, label="slow (30 s median) = calibration/slope")
ax[0].plot(G["t"], G["imu_pitch"] - G["imu_pitch"].mean() + G["pitch_deg"].mean(), lw=0.6, alpha=0.7, label="IMU pitch (offset-aligned)"); ax[0].set_ylabel("pitch (deg)"); ax[0].legend(fontsize=8, loc="upper right"); ax[0].set_title("LiDAR ground-plane fit vs IMU: is it the sensor or the vehicle body?")
ax[1].plot(G["t"], G["roll_deg"], lw=0.5, alpha=0.6, label="plane roll"); ax[1].plot(G["t"], G["roll_deg_slow"], lw=2, label="slow")
ax[1].plot(G["t"], G["imu_roll"] - G["imu_roll"].mean() + G["roll_deg"].mean(), lw=0.6, alpha=0.7, label="IMU roll (offset-aligned)"); ax[1].set_ylabel("roll (deg)"); ax[1].legend(fontsize=8, loc="upper right")
ax[2].plot(G["t"], G["height_cm"], lw=0.5, alpha=0.6, label="plane height offset"); ax[2].plot(G["t"], G["height_cm_slow"], lw=2, label="slow"); ax[2].set_ylabel("ground z (cm)"); ax[2].legend(fontsize=8, loc="upper right")
ax[3].plot(G["t"], G["v"], lw=0.6, label="speed (m/s)"); ax[3].plot(G["t"], G["ax"] * 5, lw=0.5, alpha=0.6, label="accel ×5 (m/s²)"); ax[3].set_ylabel("ego"); ax[3].set_xlabel("t (s)"); ax[3].legend(fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig("reports/ground_plane_drift.png", dpi=110)
