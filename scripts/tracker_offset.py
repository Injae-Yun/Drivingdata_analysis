"""추적기 타깃 ↔ LiDAR 장애물 오프셋 진단: 좌표 기준점 차이 / Frenet 좌표 가설 / 시간 정렬.

각 타깃(2~30 m)에 대해 (a) 차량 프레임 그대로, (b) 중심선 기준 Frenet(s=pos_x, d=pos_y)→(x,y) 변환 후,
가장 가까운 장애물 점까지의 (dx, dy) 분포와 반경 2.5 m 확인율을 비교. 시간 오프셋은 ±200 ms 스윕.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ex = Path(sys.argv[1] if len(sys.argv) > 1 else "data/extracted")
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 10
vel = pd.read_parquet(ex / "velodyne_pointcloud.parquet").iloc[::stride].reset_index(drop=True)
cl = pd.read_parquet(ex / "route_manager_center_line.parquet", columns=["bag_ns", "x", "y"]); cl_ts = cl["bag_ns"].to_numpy(np.int64)
tg = pd.concat([pd.read_parquet(ex / f"{n}_target_array.parquet") for n in ["inlane", "left", "right"]])
tg = tg[(tg["_idx"] >= 0) & (tg["target_array.pos_x"] > 2) & (tg["target_array.pos_x"] < 30)]
tg_ts = np.sort(tg["bag_ns"].unique())


def nearest_ts(ts_arr, t):
    j = min(np.searchsorted(ts_arr, t), len(ts_arr) - 1)
    if j > 0 and abs(ts_arr[j - 1] - t) < abs(ts_arr[j] - t):
        j -= 1
    return ts_arr[j]


def frenet_to_xy(cx, cy, s, d):
    sp = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(cx), np.diff(cy)))]); sp -= sp[np.argmin(np.abs(cx) + np.abs(cy))]
    k = np.clip(np.searchsorted(sp, s), 1, len(sp) - 1)
    tx, ty = cx[k] - cx[k - 1], cy[k] - cy[k - 1]; n = np.hypot(tx, ty) + 1e-9; tx, ty = tx / n, ty / n
    px, py = np.interp(s, sp, cx), np.interp(s, sp, cy)
    return px - ty * d, py + tx * d  # 좌측 양수


rows = []
for toff_ms in [-200, -100, -50, 0, 50, 100, 200]:
    res = []
    for _, row in vel.iterrows():
        t = int(row["bag_ns"]) + toff_ms * 1_000_000
        tt = nearest_ts(tg_ts, t)
        if abs(tt - t) > 60_000_000:
            continue
        g = tg[tg["bag_ns"] == tt]
        P = np.load(ex / row["file"])["points"]; m = (P[:, 2] > 0.3) & (P[:, 2] < 3.5)
        if m.sum() < 10:
            continue
        tree = cKDTree(P[m, :2])
        j = cl_ts[min(np.searchsorted(cl_ts, int(row["bag_ns"])), len(cl_ts) - 1)]
        crow = cl[cl["bag_ns"] == j].iloc[0]; cx = np.asarray(crow["x"])[:130]; cy = np.asarray(crow["y"])[:130]
        for _, trow in g.iterrows():
            sx, sy = trow["target_array.pos_x"], trow["target_array.pos_y"]
            d0, i0 = tree.query([sx, sy]); p0 = P[m][i0, :2]
            fx, fy = frenet_to_xy(cx, cy, sx, sy); d1, i1 = tree.query([fx, fy]); p1 = P[m][i1, :2]
            res.append((toff_ms, sx, sy, d0, p0[0] - sx, p0[1] - sy, d1, p1[0] - fx, p1[1] - fy, len(tree.query_ball_point([sx, sy], 2.5)), len(tree.query_ball_point([fx, fy], 2.5))))
    R = pd.DataFrame(res, columns=["toff", "sx", "sy", "d_xy", "dx_xy", "dy_xy", "d_fr", "dx_fr", "dy_fr", "n_xy", "n_fr"])
    rows.append(R)
R = pd.concat(rows)
print("n targets per offset:", R.groupby("toff").size().to_dict())
print("\n== 시간 오프셋 스윕 (확인율 = 반경 2.5 m 안 점 ≥5) ==")
print(R.groupby("toff").agg(conf_xy=("n_xy", lambda v: (v >= 5).mean()), conf_fr=("n_fr", lambda v: (v >= 5).mean()), med_d_xy=("d_xy", "median"), med_d_fr=("d_fr", "median")).round(3).to_string())
R0 = R[R["toff"] == 0]
print("\n== toff=0: 최근접 점 오프셋 (dx, dy) 분위 — 차량 프레임 그대로 ==")
print(R0[["dx_xy", "dy_xy", "d_xy"]].describe(percentiles=[.1, .25, .5, .75, .9]).round(2).to_string())
print("\n== toff=0: Frenet 변환 후 ==")
print(R0[["dx_fr", "dy_fr", "d_fr"]].describe(percentiles=[.1, .25, .5, .75, .9]).round(2).to_string())
print("\n== dx 히스토그램 (차량 프레임, 1 m bin) ==")
h, e = np.histogram(R0["dx_xy"].clip(-15, 15), bins=np.arange(-15, 16, 1)); print(dict(zip(e[:-1].astype(int), h)))
print("\n== 타깃 pos_y 분포 ==", R0["sy"].describe(percentiles=[.1, .5, .9]).round(2).to_dict())
