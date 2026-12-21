"""바닥 평면 적합 v2: 차량 경로 중심선을 따르는 노면 복도 + 하단 포락선(lower envelope)만 사용.

v1(ground_plane_drift.py): 반경 3~25 m, z<0.6의 모든 점 → 연석·승강장·배수 경사가 섞임
v2: route_manager_center_line(차량 프레임, 1 m 간격)에서 횡거리 < 1.6 m, 경로거리 −20~+30 m인 점만 쓰고,
    경로 1 m 구간마다 가장 낮은 점 5개(하단 포락선)만 남겨 평면 적합 → 노면 위 물체(차·사람·풀)와 측면 구조물 제거
출력: reports/ground_plane_corridor.md, ground_plane_corridor.png (v1 vs v2 비교)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

ex = Path("data/extracted"); stride = int(sys.argv[1]) if len(sys.argv) > 1 else 2
vel = pd.read_parquet(ex / "velodyne_pointcloud.parquet").iloc[::stride].reset_index(drop=True)
cl = pd.read_parquet(ex / "route_manager_center_line.parquet", columns=["bag_ns", "x", "y"]); cts = cl["bag_ns"].to_numpy(np.int64)
t0 = int(vel["bag_ns"].iloc[0]); t = (vel["bag_ns"].to_numpy(np.int64) - t0) / 1e9
rows = []
for i, (b, f) in enumerate(zip(vel["bag_ns"].to_numpy(np.int64), vel["file"])):
    P = np.load(ex / f)["points"]; x, y, z = P[:, 0], P[:, 1], P[:, 2]
    j = min(np.searchsorted(cts, b), len(cts) - 1)
    if j > 0 and abs(cts[j - 1] - b) < abs(cts[j] - b):
        j -= 1
    cx = np.asarray(cl["x"].iloc[j])[:130]; cy = np.asarray(cl["y"].iloc[j])[:130]
    s_path = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(cx), np.diff(cy)))]); s_path -= s_path[np.argmin(np.hypot(cx, cy))]
    pre = (np.abs(x) < 35) & (np.abs(y) < 12) & (z < 0.6) & (z > -1.5)
    dd, ii = cKDTree(np.c_[cx, cy]).query(np.c_[x[pre], y[pre]])
    inc = (dd < 1.8) & (s_path[ii] > -25) & (s_path[ii] < 35)
    xs, ys, zs, seg = x[pre][inc], y[pre][inc], z[pre][inc], ii[inc]
    # v3 하단 분위 중앙값: 경로 구간(중심선 정점 인덱스)별 하위 20% 점의 중앙값 높이·평균 위치를 표본 1개로 (극값 5점 대신)
    SX, SY, SZ = [], [], []
    for k in np.unique(seg):
        idx = np.where(seg == k)[0]
        if len(idx) >= 5:
            lo = idx[zs[idx] <= np.percentile(zs[idx], 20)]
            SX.append(xs[lo].mean()); SY.append(ys[lo].mean()); SZ.append(np.median(zs[lo]))
    # 표본이 경로 위에 일렬로 놓이므로 롤은 식별 불가 → 피치·높이만 2-파라미터 적합 (z = a·x + c), 롤은 v1(차로 폭 전체)에서 가져옴
    X = np.c_[SX, np.ones(len(SZ))]; Z = np.asarray(SZ)
    if len(Z) < 10:
        rows.append((t[i], np.nan, np.nan, np.nan, int(len(Z)))); continue
    # Theil–Sen 초기 적합(쌍별 기울기 중앙값 + 절편 중앙값): 분리대 봉 같은 +45 cm 이상치 2개가 최소제곱 시작점을 끌어올려
    # 트리밍이 잘못된 부분집합(앞쪽만)에 갇히는 문제를 막는다. 이후 잔차 5 cm 트리밍 + 최소제곱 마무리
    xs_, zs_ = X[:, 0], Z
    ii_, jj_ = np.triu_indices(len(xs_), 1); dx_ = xs_[jj_] - xs_[ii_]; good = np.abs(dx_) > 0.5
    a = float(np.median((zs_[jj_] - zs_[ii_])[good] / dx_[good])); c = float(np.median(zs_ - a * xs_))
    ok = np.abs(Z - (a * xs_ + c)) < 0.05
    for _ in range(2):
        if ok.sum() < 6:
            break
        a, c = np.linalg.lstsq(X[ok], Z[ok], rcond=None)[0]
        ok = np.abs(Z - (a * xs_ + c)) < 0.05
    rows.append((t[i], np.degrees(np.arctan(a)), np.nan, c * 100, int(ok.sum())))
G2 = pd.DataFrame(rows, columns=["t", "pitch_deg", "roll_deg", "height_cm", "n"])
G1 = pd.read_parquet("data/derived/ground_plane.parquet")
win = int(30 / (0.05 * stride)) | 1
for G in (G1, G2):
    for c in ("pitch_deg", "roll_deg", "height_cm"):
        v = G[c].to_numpy(); fin = np.isfinite(v)
        filled = np.interp(np.arange(len(v)), np.where(fin)[0], v[fin]) if fin.sum() > 10 else v
        sl = median_filter(filled, size=win, mode="nearest"); sl[~fin] = np.nan  # 결측은 메우지 않고 비움
        G[c + "_slow"] = sl
G2v2 = pd.read_parquet("data/derived/ground_plane_corridor.parquet")
G2["roll_deg"] = np.interp(G2["t"], G1["t"], G1["roll_deg"])  # 롤은 v1 전체 폭 적합값
G2.to_parquet("data/derived/ground_plane_corridor_v3.parquet", index=False)
odom = pd.read_parquet(ex / "rt_odom.parquet", columns=["bag_ns", "twist.twist.linear.x"]); odom["t"] = (odom["bag_ns"].to_numpy(np.int64) - t0) / 1e9
v = np.interp(G2["t"], odom["t"], odom["twist.twist.linear.x"]); stopped = v < 0.3

md = ["# 바닥 평면 적합 v3 — 피치·높이: 경로 복도 구간별 하위 20% 중앙값(2-파라미터) · 롤: v1 차로 폭 전체 (v2 최저 5점과 비교)", "",
      f"- 프레임 {len(G2):,}, v3 유효 프레임 {int(G2['pitch_deg'].notna().sum()):,} ({G2['pitch_deg'].notna().mean()*100:.1f}%), 구간 표본 평균 {G2['n'].mean():.0f} (v1 점 {G1['n_inlier'].mean():,.0f})", "",
      "| 성분 | v1 전체점 std | v2 최저5점 std | **v3 하위20% 중앙값 std** | 정차 중 std v1 / v2 / v3 | v3 느린 성분 범위 |", "|---|---:|---:|---:|---:|---:|"]
for c, u in (("pitch_deg", "°"), ("roll_deg", "°"), ("height_cm", "cm")):
    md.append(f"| {c} | {G1[c].std():.2f}{u} | {G2v2[c].std():.2f}{u} | **{G2[c].std():.2f}{u}** | {G1.loc[stopped, c].std():.2f} / {G2v2.loc[stopped, c].std():.2f} / {G2.loc[stopped, c].std():.2f} | {G2[c+'_slow'].min():+.2f}~{G2[c+'_slow'].max():+.2f} |")
md += ["", "## 해석", "",
       "- v2는 차량이 실제로 지나갈 노면만 보므로 정류장 승강장·연석·배수 경사의 영향이 빠진다. 정차 중 표준편차가 v1보다 작아지면 그 효과가 확인된 것",
       "- 하단 포락선은 노면 위에 있는 물체(앞차·보행자·풀)를 자동으로 배제한다. 대신 점 수가 적어 잡음은 약간 커질 수 있다",
       "- 남는 느린 성분이 교정 오프셋(상수)인지 노면 경사인지는 여전히 IMU 느린 성분과 함께 봐야 한다"]
Path("reports/ground_plane_corridor_v3.md").write_text("\n".join(md), encoding="utf-8"); print("\n".join(md))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
for k, (c, lab) in enumerate((("pitch_deg", "pitch (deg)"), ("roll_deg", "roll (deg)"), ("height_cm", "ground z (cm)"))):
    ax[k].plot(G1["t"], G1[c], lw=0.5, alpha=0.5, color="tab:blue", label="v1 all near points")
    ax[k].plot(G2v2["t"], G2v2[c], lw=0.5, alpha=0.5, color="tab:orange", label="v2 corridor, lowest-5 points")
    ax[k].plot(G2["t"], G2[c], lw=0.7, alpha=0.9, color="tab:red", label="v3 corridor lower-20% median (pitch/height); roll from v1 full width")
    ax[k].plot(G2["t"], G2[c + "_slow"], lw=2, color="darkred", label="v3 slow (30 s median)")
    ax[k].fill_between(G2["t"], ax[k].get_ylim()[0] if k else -5, ax[k].get_ylim()[1] if k else 5, where=stopped, color="gray", alpha=0.12, label="stopped" if k == 0 else None)
    ax[k].set_ylabel(lab); ax[k].legend(fontsize=8, loc="upper right")
ax[0].set_title("ground plane: v1 all points / v2 corridor lowest-5 / v3 corridor lower-20% median per 1 m segment")
ax[2].set_xlabel("t (s)")
fig.tight_layout(); fig.savefig("reports/ground_plane_corridor_v3.png", dpi=110)
