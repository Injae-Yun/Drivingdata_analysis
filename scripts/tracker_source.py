"""추적기 타깃 확인율: 확인 소스(Velodyne 장애물 점 / ibeo 점)와 반경·임계 민감도."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ex = Path(sys.argv[1] if len(sys.argv) > 1 else "data/extracted")
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 10
vel = pd.read_parquet(ex / "velodyne_pointcloud.parquet"); ibeo = pd.read_parquet(ex / "ibeo_pointcloud.parquet")
ib_ts = ibeo["bag_ns"].to_numpy(np.int64)
tg = pd.concat([pd.read_parquet(ex / f"{n}_target_array.parquet").assign(src=n) for n in ["inlane", "left", "right"]])
tg = tg[(tg["_idx"] >= 0) & (tg["target_array.pos_x"] > 2) & (tg["target_array.pos_x"] < 80)]
tg_ts = np.sort(tg["bag_ns"].unique())


def nearest(ts_arr, t):
    j = min(np.searchsorted(ts_arr, t), len(ts_arr) - 1)
    if j > 0 and abs(ts_arr[j - 1] - t) < abs(ts_arr[j] - t):
        j -= 1
    return j


out = []
for i, row in vel.iloc[::stride].iterrows():
    t = int(row["bag_ns"])
    jt = nearest(tg_ts, t); tt = tg_ts[jt]
    if abs(tt - t) > 60_000_000:
        continue
    g = tg[tg["bag_ns"] == tt]
    if not len(g):
        continue
    P = np.load(ex / row["file"])["points"]; m = (P[:, 2] > 0.3) & (P[:, 2] < 3.5)
    tv = cKDTree(P[m, :2]) if m.sum() else None
    ji = nearest(ib_ts, t); Q = np.load(ex / ibeo["file"].iloc[ji])["points"]
    ti = cKDTree(Q[:, :2]) if len(Q) else None
    for _, r in g.iterrows():
        p = [r["target_array.pos_x"], r["target_array.pos_y"]]
        rec = {"src": r["src"], "x": p[0], "y": p[1], "vx": r["target_array.vx"]}
        for rad in (2.5, 4.0):
            rec[f"vel_n{rad}"] = len(tv.query_ball_point(p, rad)) if tv else 0
            rec[f"ib_n{rad}"] = len(ti.query_ball_point(p, rad)) if ti else 0
        rec["vel_dmin"] = tv.query(p)[0] if tv else np.nan; rec["ib_dmin"] = ti.query(p)[0] if ti else np.nan
        out.append(rec)
R = pd.DataFrame(out)
R["rbin"] = pd.cut(R["x"], [0, 20, 40, 60, 80])
R["moving"] = R["vx"].abs() > 1.0
print("targets:", len(R), "| by src", R["src"].value_counts().to_dict(), "| moving share", R["moving"].mean().round(3))
tab = R.groupby("rbin", observed=True).agg(n=("x", "size"),
    vel_r2_5_ge1=("vel_n2.5", lambda v: (v >= 1).mean()), vel_r2_5_ge5=("vel_n2.5", lambda v: (v >= 5).mean()), vel_r4_ge5=("vel_n4.0", lambda v: (v >= 5).mean()),
    ib_r2_5_ge1=("ib_n2.5", lambda v: (v >= 1).mean()), ib_r4_ge1=("ib_n4.0", lambda v: (v >= 1).mean()), ib_r4_ge3=("ib_n4.0", lambda v: (v >= 3).mean()),
    vel_dmin_med=("vel_dmin", "median"), ib_dmin_med=("ib_dmin", "median"))
print(tab.round(3).to_string())
print("\n== 이동 타깃 vs 정지 타깃 (반경 4 m, velodyne≥5 / ibeo≥1) ==")
print(R.groupby("moving").agg(n=("x", "size"), vel=("vel_n4.0", lambda v: (v >= 5).mean()), ib=("ib_n4.0", lambda v: (v >= 1).mean())).round(3).to_string())
print("\n== 소스별 ==")
print(R.groupby("src").agg(n=("x", "size"), vel=("vel_n4.0", lambda v: (v >= 5).mean()), ib=("ib_n4.0", lambda v: (v >= 1).mean()), x_med=("x", "median")).round(3).to_string())
