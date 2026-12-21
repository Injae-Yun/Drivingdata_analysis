"""LiDAR 프레임 구조 점검: 채널(고도각) 수, 시야각, 거리 분포, 지면 높이(센서 장착 높이), target_array 스키마."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ex = Path(sys.argv[1] if len(sys.argv) > 1 else "data/extracted")
vel = pd.read_parquet(ex / "velodyne_pointcloud.parquet")
ibeo = pd.read_parquet(ex / "ibeo_pointcloud.parquet")
print("velodyne frames", len(vel), "| ibeo frames", len(ibeo), "ibeo fields", list(ibeo["fields"].iloc[0]), "npts mean", round(ibeo["n_points"].mean()))
for name, df in [("velodyne", vel), ("ibeo", ibeo)]:
    for frac in (0.25, 0.5, 0.75):
        f = ex / df["file"].iloc[int(len(df) * frac)]
        z = np.load(f); P = z["points"]; x, y, zz = P[:, 0], P[:, 1], P[:, 2]
        r = np.hypot(x, y); el = np.degrees(np.arctan2(zz, r)); az = np.degrees(np.arctan2(y, x))
        print(f"== {name} frame@{frac} {P.shape} fields {list(z['fields'])}")
        print("   range min %.1f p50 %.1f p95 %.1f max %.1f | z p1 %.2f p5 %.2f p50 %.2f p99 %.2f" % (r.min(), np.median(r), np.percentile(r, 95), r.max(), *np.percentile(zz, [1, 5, 50, 99])))
        print("   az %.0f..%.0f | x %.0f..%.0f | y %.0f..%.0f" % (az.min(), az.max(), x.min(), x.max(), y.min(), y.max()))
        if name == "velodyne":
            # 채널 추정: 거리 10~40 m 점의 고도각 히스토그램 피크
            m = (r > 5) & (r < 60)
            h, edges = np.histogram(el[m], bins=np.arange(-30, 20, 0.25))
            peaks = edges[:-1][h > h.max() * 0.05]
            print("   elevation peaks (deg):", np.round(peaks, 2).tolist()[:40], "| n_peaks", len(peaks))
            print("   intensity p50/p99", np.percentile(P[:, 3], [50, 99]))
        # 지면: 근거리(5~15 m) 최저 z 분위
        m2 = (r > 5) & (r < 15)
        print("   near-field z p2 %.2f (지면 추정 → 센서 높이 ≈ %.2f m)" % (np.percentile(zz[m2], 2), -np.percentile(zz[m2], 2)))
for t in ["inlane_target_array", "int_target_array", "left_target_array", "right_target_array", "cest_v2x_virtual_target_array"]:
    df = pd.read_parquet(ex / f"{t}.parquet")
    nz = df[df["_idx"] >= 0] if "_idx" in df else df
    print(f"== {t} rows {len(df)} with-targets {len(nz)} cols {list(df.columns)}")
    if len(nz):
        print("   sample:", {k: v for k, v in nz.iloc[0].to_dict().items() if k != "bag_ns"})
        num = nz.select_dtypes("number")
        print("   describe:\n" + num.describe().T[["mean", "min", "max"]].round(2).to_string())
