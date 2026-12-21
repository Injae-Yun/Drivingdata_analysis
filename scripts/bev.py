"""S4. LiDAR BEV: 지면 제거 → 점유 격자 누적 → Automobile_2d 28빔 raycast 에뮬레이션 → 전방 최근접 장애물·TTC → 차량 자체 추적기(target_array) 대조.

입력: data/extracted/velodyne_pointcloud.parquet + npz (vehicle 프레임, 지면 z≈0), inlane/left/right_target_array.parquet, rt_odom.parquet
출력: reports/bev.md, bev.png (자차 프레임 누적 점유율·빔 적중률·추적기 대조·TTC 분포 — 절대 좌표·원시 점 없음)
      data/derived/lidar_features.parquet (프레임별 28빔 거리, d_front, 클러스터 수 등 집계 피처)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

# Automobile_2d default_adas_suite 근사: (중심 방위각 deg, 반폭 deg, 빔 수, 최대거리 m)
SUITE = [("front_long", 0.0, 15.0, 8, 150.0), ("front_left", 60.0, 45.0, 6, 60.0),
         ("front_right", -60.0, 45.0, 6, 60.0), ("rear", 180.0, 75.0, 8, 50.0)]


def beam_table():
    rows = []
    for name, c, half, n, rmax in SUITE:
        for a in np.linspace(c - half, c + half, n):
            rows.append((name, ((a + 180) % 360) - 180, rmax))
    return rows


BEAMS = beam_table()
BEAM_AZ = np.array([b[1] for b in BEAMS]); BEAM_RMAX = np.array([b[2] for b in BEAMS])
BEAM_HALF = 2.0  # 빔 각도 반폭(deg): 이 안의 최근접 점을 적중으로 간주


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("extracted", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--derived", type=Path, default=Path("data/derived"))
    ap.add_argument("--zmin", type=float, default=0.3, help="장애물 최소 높이(m), 지면 제거")
    ap.add_argument("--zmax", type=float, default=3.5)
    ap.add_argument("--cell", type=float, default=0.5)
    ap.add_argument("--half-width", type=float, default=1.7, help="경로 복도 반폭(m) = 버스 반폭 1.02 + 여유")
    ap.add_argument("--trk-radius", type=float, default=4.0, help="추적기 타깃 확인 반경(m). 추적기는 객체 중심을 보고하고 LiDAR는 근접면을 보므로 버스급 객체 반길이+여유")
    ap.add_argument("--stride", type=int, default=1, help="프레임 간격(테스트용)")
    args = ap.parse_args()
    ex = args.extracted
    args.out.mkdir(parents=True, exist_ok=True); args.derived.mkdir(parents=True, exist_ok=True)

    vel = pd.read_parquet(ex / "velodyne_pointcloud.parquet").iloc[:: args.stride].reset_index(drop=True)
    odom = pd.read_parquet(ex / "rt_odom.parquet", columns=["bag_ns", "twist.twist.linear.x"])
    cl = pd.read_parquet(ex / "route_manager_center_line.parquet", columns=["bag_ns", "x", "y"])
    cl_ts = cl["bag_ns"].to_numpy(np.int64)
    v_at = np.interp(vel["bag_ns"].to_numpy(np.int64), odom["bag_ns"].to_numpy(np.int64), odom["twist.twist.linear.x"].to_numpy())

    # 추적기: 프레임별 최근접 inlane 타깃 (pos_x>0) 및 전체 타깃 수
    tr = {}
    for name in ["inlane", "left", "right"]:
        df = pd.read_parquet(ex / f"{name}_target_array.parquet")
        df = df[df["_idx"] >= 0] if "_idx" in df else df.iloc[0:0]
        tr[name] = df
    inl = tr["inlane"]
    inl_front = inl[inl["target_array.pos_x"] > 0].groupby("bag_ns").agg(xmin=("target_array.pos_x", "min"), vx=("target_array.vx", "first"))
    alltg = pd.concat([tr[n][["bag_ns", "target_array.pos_x", "target_array.pos_y"]].assign(src=n) for n in tr], ignore_index=True)
    alltg = alltg[(alltg["target_array.pos_x"] > 2) & (alltg["target_array.pos_x"] < 80) & (alltg["target_array.pos_y"].abs() < 15)]
    tg_by_ts = {k: g[["target_array.pos_x", "target_array.pos_y"]].to_numpy() for k, g in alltg.groupby("bag_ns")}
    confirm_rows = []
    all_cnt = pd.concat([tr[n][["bag_ns"]] for n in tr]).groupby("bag_ns").size()
    tr_ts = np.sort(np.unique(np.concatenate([tr[n]["bag_ns"].to_numpy(np.int64) for n in tr] + [pd.read_parquet(ex / "inlane_target_array.parquet", columns=["bag_ns"])["bag_ns"].to_numpy(np.int64)])))

    # BEV 격자
    xr, yr = (-30.0, 80.0), (-30.0, 30.0)
    nx, ny = int((xr[1] - xr[0]) / args.cell), int((yr[1] - yr[0]) / args.cell)
    occ_sum = np.zeros((nx, ny)); n_frames = 0
    feats = []
    t0 = time.time()
    for i, row in vel.iterrows():
        P = np.load(ex / row["file"])["points"]
        z = P[:, 2]; m = (z > args.zmin) & (z < args.zmax)
        x, y = P[m, 0], P[m, 1]
        r = np.hypot(x, y); az = np.degrees(np.arctan2(y, x))
        # 1) 점유 격자
        ix = ((x - xr[0]) / args.cell).astype(int); iy = ((y - yr[0]) / args.cell).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        grid = np.zeros((nx, ny), bool); grid[ix[ok], iy[ok]] = True
        occ_sum += grid; n_frames += 1
        # 2) 28빔 raycast
        dist = BEAM_RMAX.copy()
        for k, (a, rmax) in enumerate(zip(BEAM_AZ, BEAM_RMAX)):
            d = np.abs(((az - a + 180) % 360) - 180) <= BEAM_HALF
            if d.any():
                dist[k] = min(rmax, r[d].min())
        # 3) 경로 복도 최근접: 차량 자체 경로 중심선(1 m 간격 폴리라인)에 투영 → 횡오프셋 < half_width, 경로거리 s > 2 m
        j = np.searchsorted(cl_ts, int(row["bag_ns"])); j = min(max(j, 0), len(cl_ts) - 1)
        if j > 0 and abs(cl_ts[j - 1] - int(row["bag_ns"])) < abs(cl_ts[j] - int(row["bag_ns"])):
            j -= 1
        cx = np.asarray(cl["x"].iloc[j])[:130]; cy = np.asarray(cl["y"].iloc[j])[:130]  # 260점 프레임은 1차 경로만
        s_path = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(cx), np.diff(cy)))]); s_path -= s_path[np.argmin(np.abs(cx) + np.abs(cy))]
        ahead = (x > -1) & (x < 82) & (np.abs(y) < 12)
        if ahead.any():
            dd, ii = cKDTree(np.c_[cx, cy]).query(np.c_[x[ahead], y[ahead]])
            inc = (dd < args.half_width + 0.3) & (s_path[ii] > 2.0)
            d_front = float(s_path[ii][inc].min()) if inc.any() else np.nan
        else:
            d_front = np.nan
        # 3b) 추적기 타깃 확인: 반경 trk_radius 안 장애물 점 수
        tj = tr_ts[min(np.searchsorted(tr_ts, int(row["bag_ns"])), len(tr_ts) - 1)]
        tgs = tg_by_ts.get(int(tj))
        if tgs is not None and len(x):
            tree_obs = cKDTree(np.c_[x, y])
            for px, py in tgs:
                npts = len(tree_obs.query_ball_point([px, py], args.trk_radius))
                confirm_rows.append({"bag_ns": int(row["bag_ns"]), "pos_x": float(px), "pos_y": float(py), "npts": int(npts)})
        # 4) 전방 ROI 클러스터 수 (x 0..60, |y|<10, 연결 성분)
        roi = grid[int((0 - xr[0]) / args.cell): int((60 - xr[0]) / args.cell), int((-10 - yr[0]) / args.cell): int((10 - yr[0]) / args.cell)]
        n_clu = int(ndimage.label(roi, structure=np.ones((3, 3)))[1])
        feats.append({"bag_ns": int(row["bag_ns"]), "n_pts": int(len(P)), "n_obst": int(m.sum()), "d_front": d_front, "n_clusters": n_clu,
                      "v": float(v_at[i]), **{f"beam{k:02d}": float(dist[k] / BEAM_RMAX[k]) for k in range(len(BEAMS))}})
        if i % 2000 == 0:
            print(f"  frame {i}/{len(vel)} {time.time()-t0:.0f}s", flush=True)
    F = pd.DataFrame(feats)
    # 추적기 매칭 (최근접 시각, 60 ms 이내)
    idx = np.searchsorted(tr_ts, F["bag_ns"].to_numpy(np.int64))
    idx = np.clip(idx, 0, len(tr_ts) - 1)
    near = tr_ts[idx]
    prev = tr_ts[np.clip(idx - 1, 0, len(tr_ts) - 1)]
    pick = np.where(np.abs(near - F["bag_ns"].to_numpy(np.int64)) <= np.abs(prev - F["bag_ns"].to_numpy(np.int64)), near, prev)
    F["tr_ns"] = pick
    F["tr_dt_ms"] = (F["tr_ns"] - F["bag_ns"]) / 1e6
    F = F.merge(inl_front.rename(columns={"xmin": "trk_x", "vx": "trk_vx"}), left_on="tr_ns", right_index=True, how="left")
    F = F.merge(all_cnt.rename("trk_n").to_frame(), left_on="tr_ns", right_index=True, how="left")
    F["trk_n"] = F["trk_n"].fillna(0).astype(int)
    F["ttc"] = np.where(F["v"] > 1.0, F["d_front"] / F["v"], np.nan)
    Cf = pd.DataFrame(confirm_rows)
    Cf["confirmed"] = Cf["npts"] >= 5
    Cf["rbin"] = pd.cut(Cf["pos_x"], [0, 20, 40, 60, 80], labels=["2–20", "20–40", "40–60", "60–80"])
    Cf.to_parquet(args.derived / "tracker_confirm.parquet", index=False)
    F.to_parquet(args.derived / "lidar_features.parquet", index=False)

    occ = occ_sum / max(n_frames, 1)
    np.save(args.derived / "bev_occupancy_mean.npy", occ)

    # ---- 집계 ----
    hit = (F[[f"beam{k:02d}" for k in range(len(BEAMS))]] < 0.999).mean()
    beam_mean = F[[f"beam{k:02d}" for k in range(len(BEAMS))]].mean()
    both = F.dropna(subset=["d_front", "trk_x"])
    both = both[(both["trk_x"] < 60) & (np.abs(both["tr_dt_ms"]) < 60)]
    resid = both["d_front"] - both["trk_x"]
    agree = (np.abs(resid) < 3.0).mean() if len(both) else np.nan
    conf_tab = Cf.groupby("rbin", observed=True)["confirmed"].agg(["size", "mean"])
    # 추적기 타깃 있는데 LiDAR 복도에 60 m 내 장애물 없음 / 반대
    trk_only = F[(F["trk_x"] < 60) & (F["d_front"].isna() | (F["d_front"] > 60))]
    lidar_only = F[(F["d_front"] < 30) & F["trk_x"].isna()]
    moving = F["v"] > 1.0
    ttc = F.loc[moving, "ttc"].dropna()

    md = ["# S4. LiDAR BEV · raycast 에뮬레이션 · 추적기 대조 (Velodyne, 자차 프레임)", "",
          f"- 프레임 {n_frames:,} (stride {args.stride}), 프레임당 점 평균 {F['n_pts'].mean():,.0f}, 지면 제거(z∈({args.zmin},{args.zmax}) m) 후 장애물 점 평균 {F['n_obst'].mean():,.0f} ({F['n_obst'].mean()/F['n_pts'].mean()*100:.0f}%)",
          f"- 격자 {args.cell} m, x {xr} y {yr} (자차 프레임, x 전방·y 좌측). 누적 점유율은 `data/derived/bev_occupancy_mean.npy`(집계값)", "",
          "## 28빔 raycast 에뮬레이션 (Automobile_2d ADAS 프리셋 근사)", "",
          "| 스위트 | 빔 수 | 최대거리 | 적중률 평균 | 정규화 거리 평균 |", "|---|---:|---:|---:|---:|"]
    k0 = 0
    for name, c, half, n, rmax in SUITE:
        ks = [f"beam{k:02d}" for k in range(k0, k0 + n)]; k0 += n
        md.append(f"| {name} (중심 {c:+.0f}°, ±{half:.0f}°) | {n} | {rmax:.0f} m | {hit[ks].mean()*100:.1f}% | {beam_mean[ks].mean():.3f} |")
    md += ["", "- 적중률 = 빔 최대거리 안에 장애물 점이 있는 프레임 비율. 시뮬레이터의 raycast 관측이 실도로에서 어떤 분포를 갖는지(대부분 포화 vs 근거리 적중)를 보여준다", "",
           "## 전방 복도 최근접 장애물 vs 차량 자체 추적기(inlane target)", "",
           f"- 복도 |y| < {args.half_width} m, x > 2 m. LiDAR 최근접 d_front 존재 프레임 {F['d_front'].notna().mean()*100:.1f}%, 추적기 전방 타깃(<60 m) 존재 프레임 {(F['trk_x']<60).mean()*100:.1f}%",
           f"- 둘 다 있는 프레임 n={len(both):,}: 잔차(d_front − 추적기 pos_x) 평균 {resid.mean():+.2f} m, 중앙값 {resid.median():+.2f} m, |잔차|<3 m 일치율 **{agree*100:.1f}%**",
           f"- 추적기만 보고(LiDAR 복도 60 m 내 없음) {len(trk_only):,} 프레임 / LiDAR 복도 30 m 내 장애물인데 추적기 타깃 없음 {len(lidar_only):,} 프레임 (추적기는 차로 기반·동적 객체 위주, LiDAR 복도는 정지 구조물 포함 → 불일치는 결함이 아니라 정의 차이)",
           f"- 추적기 pos_x는 바운딩박스 중심이 아닌 근접면 기준 여부 미확인 → 잔차 부호 해석 주의", "",
           "## 추적기 타깃의 LiDAR 확인율 (타깃 위치 반경 %.1f m 안에 장애물 점 ≥5)" % args.trk_radius, "",
           "| 거리 구간 (m) | 타깃 수 | 확인율 |", "|---|---:|---:|",
           *[f"| {k} | {int(r['size']):,} | {r['mean']*100:.1f}% |" for k, r in conf_tab.iterrows()],
           f"| 전체 | {len(Cf):,} | {Cf['confirmed'].mean()*100:.1f}% |", "",
           "- 진단(`tracker_offset.py`, `tracker_source.py`): 시간 오프셋 ±200 ms·Frenet 좌표 가설은 확인율에 영향 없음, 일정한 좌표 오프셋도 없음. 최근접 점 dx 분포에 −4~−5 m 봉우리 → 추적기는 객체 중심, LiDAR는 근접면(같은 테스트베드의 7.7 m 버스). ibeo 점으로도 60~80 m 구간 확인율 ≈ 0 → 원거리 타깃은 LiDAR가 아닌 소스(V2X BSM·지도 가상 타깃·예측 상태)", "",
           "## 전방 ROI 클러스터 수 vs 추적기 타깃 수", "",
           f"- LiDAR 연결성분(x 0~60, |y|<10, {args.cell} m 격자) 평균 {F['n_clusters'].mean():.1f}개 vs 추적기 타깃 평균 {F['trk_n'].mean():.2f}개, 상관 {F[['n_clusters','trk_n']].corr().iloc[0,1]:.3f}", "",
           "## 주행 중 TTC (정지 장애물 가정 d_front / v)", "",
           f"- 이동 중(v>1 m/s) 프레임 {int(moving.sum()):,}, d_front 존재 {len(ttc):,}: TTC 중앙값 {ttc.median():.1f} s, 10분위 {ttc.quantile(0.1):.1f} s, < 2 s 비율 {(ttc<2).mean()*100:.1f}%",
           "- 복도 안 정지 구조물(연석·표지판 등)도 포함되므로 실제 충돌 위험이 아니라 Automobile_2d TTCSafetyShield(임계 2 s)가 실도로 관측에서 얼마나 자주 개입할지를 가늠하는 지표", "",
           "## 한계", "", "- 포인트클라우드는 이미 차량 프레임으로 변환돼 있어 센서 채널·장착 위치 복원 불가. 지면 제거는 z 임계만 사용(경사로에서 오탐 가능)",
           "- 단일 주행 814 s. 추적기 대조는 정의 차이를 분리하지 못한 1차 결과"]
    (args.out / "bev.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(13, 10))
    im = axs[0, 0].imshow(np.log10(occ.T + 1e-4), origin="lower", extent=[xr[0], xr[1], yr[0], yr[1]], cmap="magma", aspect="equal")
    axs[0, 0].set_title("mean occupancy (log10), ego frame"); axs[0, 0].set_xlabel("x forward (m)"); axs[0, 0].set_ylabel("y left (m)"); fig.colorbar(im, ax=axs[0, 0], shrink=0.7)
    ax = plt.subplot(2, 2, 2, projection="polar")
    ax.bar(np.radians(BEAM_AZ), hit.to_numpy(), width=np.radians(4), alpha=0.8); ax.set_theta_zero_location("N"); ax.set_theta_direction(-1); ax.set_title("beam hit rate (28-beam ADAS suite)")
    axs[1, 0].scatter(both["trk_x"], both["d_front"], s=3, alpha=0.3); axs[1, 0].plot([0, 60], [0, 60], "k--", lw=1)
    axs[1, 0].set_xlabel("tracker inlane target pos_x (m)"); axs[1, 0].set_ylabel("LiDAR corridor nearest (m)"); axs[1, 0].set_title(f"tracker vs LiDAR (|res|<3m: {agree*100:.0f}%)")
    axs[1, 1].hist(ttc.clip(upper=20), bins=40); axs[1, 1].axvline(2.0, color="r", ls="--", label="shield threshold 2 s"); axs[1, 1].set_xlabel("TTC (s, static assumption)"); axs[1, 1].legend(); axs[1, 1].set_title("TTC while moving")
    fig.tight_layout(); fig.savefig(args.out / "bev.png", dpi=120)


if __name__ == "__main__":
    main()
