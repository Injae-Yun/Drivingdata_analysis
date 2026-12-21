"""S5. V2X·판단 로그 분석.

1) SPaT 신호 상태 vs 자차 정지·통과 거동: V2X 가상 타깃(정지선, UTM) 기준 거리와 통과 시점의 신호 phase
   (J2735 MovementPhaseState: 3 stop-and-remain=적색, 5 permissive-movement=녹색, 7 permissive-clearance=황색, 9 caution-conflicting, 0 unavailable)
2) BSM 주변 차량(같은 테스트베드 자율주행 버스) 상대 위치 → 선행차 간격을 LiDAR 복도 거리와 교차 검증
3) 판단 로그: 차로변경 실행(lc_execution) 이벤트 수, 속도 제한 모드
출력: reports/v2x_events.md, v2x_events.png (집계·상대 거리만, 절대 좌표·번호판 없음)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

ex = Path("data/extracted")
PHASE = {0: "unavail", 3: "red", 5: "green", 7: "yellow", 9: "caution"}


def quat_to_yaw(x, y, z, w):
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


odom = pd.read_parquet(ex / "rt_odom.parquet")
t0 = int(odom["bag_ns"].iloc[0])
odom["t"] = (odom["bag_ns"].to_numpy(np.int64) - t0) / 1e9
odom["yaw"] = quat_to_yaw(odom["pose.pose.orientation.x"], odom["pose.pose.orientation.y"], odom["pose.pose.orientation.z"], odom["pose.pose.orientation.w"])
ego_x = lambda t: np.interp(t, odom["t"], odom["pose.pose.position.x"])  # noqa: E731
ego_y = lambda t: np.interp(t, odom["t"], odom["pose.pose.position.y"])  # noqa: E731
ego_v = lambda t: np.interp(t, odom["t"], odom["twist.twist.linear.x"])  # noqa: E731
ego_yaw = lambda t: np.interp(t, odom["t"], np.unwrap(odom["yaw"].to_numpy()))  # noqa: E731

# ---------- 1) SPaT vs 정지선 ----------
sp = pd.read_parquet(ex / "cest_v2x_spat_rx.parquet"); sp["t"] = (sp["bag_ns"].to_numpy(np.int64) - t0) / 1e9
vt = pd.read_parquet(ex / "cest_v2x_virtual_target_array.parquet"); vt = vt[vt["_idx"] >= 0].copy(); vt["t"] = (vt["bag_ns"].to_numpy(np.int64) - t0) / 1e9
vt = vt.rename(columns={"target_array.pos_x": "sx", "target_array.pos_y": "sy", "target_array.intersection_id": "iid", "target_array.signal_group_id": "sg"})
vt = vt[(vt["iid"] > 0) & (vt["iid"] < 65535)]
# 정지선별(고유 위치) 에피소드: 자차 거리(경로 방향 부호: 전방 양수)
vt["sx"] = vt["sx"].round(0); vt["sy"] = vt["sy"].round(0)  # 같은 정지선의 미세 좌표 차이 병합(1 m)
stops = vt.groupby(["sx", "sy", "iid", "sg"]).agg(t_first=("t", "min"), t_last=("t", "max"), n=("t", "size")).reset_index()
events = []
for _, s in stops.iterrows():
    tt = np.arange(s["t_first"] - 5, min(s["t_last"] + 15, odom["t"].iloc[-1]), 0.1)
    dx, dy = s["sx"] - ego_x(tt), s["sy"] - ego_y(tt)
    yaw = ego_yaw(tt)
    lon = dx * np.cos(yaw) + dy * np.sin(yaw)  # 자차 전방 방향 거리
    lat = -dx * np.sin(yaw) + dy * np.cos(yaw)
    v = ego_v(tt)
    # 통과 시점: lon이 양→음으로 바뀌는 첫 시각
    cross = np.where((lon[:-1] > 0) & (lon[1:] <= 0))[0]
    t_cross = tt[cross[0]] if len(cross) else np.nan
    # 신호 phase 조회 (해당 교차로, 가장 가까운 SPaT)
    spi = sp[sp["intersectionID"] == s["iid"]]
    def phase_at(tq):
        if not len(spi) or np.isnan(tq):
            return None
        k = (spi["t"] - tq).abs().idxmin()
        row = spi.loc[k]
        if abs(row["t"] - tq) > 2:
            return None
        if row["straightSignal.signalGroupID"] == s["sg"]:
            return int(row["straightSignal.phaseStatus"])
        if row["leftSignal.signalGroupID"] == s["sg"]:
            return int(row["leftSignal.phaseStatus"])
        return int(row["straightSignal.phaseStatus"])
    # 정지선 전 정지: lon>0 구간에서 v<0.5인 최소 lon
    m = (lon > 0) & (v < 0.5)
    d_stop = float(lon[m].min()) if m.any() else np.nan
    ph_cross = phase_at(t_cross)
    # 접근 중(lon 0~60) 적색 비율
    appr = (lon > 0) & (lon < 60)
    ph_appr = [phase_at(x) for x in tt[appr][::10]]
    red_share = np.mean([p == 3 for p in ph_appr if p is not None]) if any(p is not None for p in ph_appr) else np.nan
    events.append({"iid": int(s["iid"]), "sg": int(s["sg"]), "n_msgs": int(s["n"]), "t_cross": t_cross, "phase_at_cross": PHASE.get(ph_cross, ph_cross),
                   "stopped_before_line_m": d_stop, "red_share_on_approach": red_share, "lateral_at_cross": float(lat[cross[0]]) if len(cross) else np.nan})
E = pd.DataFrame(events)

# ---------- 2) BSM 상대 위치 vs LiDAR ----------
bsm = pd.read_parquet(ex / "cest_v2x_bsm_rx.parquet"); bsm = bsm[bsm["latitude"] > 1].copy(); bsm["t"] = (bsm["bag_ns"].to_numpy(np.int64) - t0) / 1e9
tf = Transformer.from_crs("EPSG:4326", "EPSG:32652", always_xy=True)
bx, by = tf.transform(bsm["longitude"].to_numpy(), bsm["latitude"].to_numpy())
yaw = ego_yaw(bsm["t"].to_numpy()); dx = bx - ego_x(bsm["t"].to_numpy()); dy = by - ego_y(bsm["t"].to_numpy())
bsm["lon"] = dx * np.cos(yaw) + dy * np.sin(yaw); bsm["lat_off"] = -dx * np.sin(yaw) + dy * np.cos(yaw)
bsm["veh"] = pd.factorize(bsm["vehicleNumber"])[0]  # 번호판은 쓰지 않고 익명 ID
lead = bsm[(bsm["lon"] > 0) & (bsm["lon"] < 60) & (bsm["lat_off"].abs() < 2.5)]
F = pd.read_parquet("data/derived/lidar_features.parquet"); F["t"] = (F["bag_ns"].to_numpy(np.int64) - t0) / 1e9
d_lidar = np.interp(lead["t"], F["t"], F["d_front"].fillna(np.nan).to_numpy())
lead = lead.assign(d_lidar=d_lidar); cmp_ = lead.dropna(subset=["d_lidar"]); cmp_ = cmp_[cmp_["d_lidar"] < 60]
resid = cmp_["lon"] - cmp_["d_lidar"]

# ---------- 3) 판단 로그 ----------
dm = pd.read_parquet(ex / "decision_maker_result.parquet")
lc = dm["lc_execution"].to_numpy(); lc_events = int(((lc[1:] == 1) & (lc[:-1] == 0)).sum())
lim = dm["limit_mode"].to_numpy(); lim_events = int(((lim[1:] == 1) & (lim[:-1] == 0)).sum())
gui = pd.read_parquet(ex / "gui_msg.parquet")

md = ["# S5. V2X 신호·주변차량·판단 로그 분석", "",
      "## 1) SPaT 신호 vs 정지선 통과 거동", "",
      f"- V2X 가상 타깃(정지선) 고유 위치 {len(stops)}개 / 교차로 {stops['iid'].nunique()}개. SPaT 수신 {len(sp):,}건, 교차로 ID {sp['intersectionID'].nunique()}개",
      f"- 정지선 통과 이벤트 {E['t_cross'].notna().sum()}건: 통과 시점 phase 분포 {E.loc[E['t_cross'].notna(), 'phase_at_cross'].value_counts(dropna=False).to_dict()}",
      f"- **적색(stop-and-remain)에서 통과한 이벤트: {int((E['phase_at_cross']=='red').sum())}건** / 접근 중 적색이 있었던 정지선 {int((E['red_share_on_approach']>0).sum())}곳 중 정지선 앞 정지(v<0.5) 확인 {int(((E['red_share_on_approach']>0)&E['stopped_before_line_m'].notna()).sum())}곳, 정지 위치(정지선 전방 거리) 중앙값 {E.loc[E['red_share_on_approach']>0,'stopped_before_line_m'].median():.1f} m",
      "", "| 교차로 | 신호그룹 | 통과 phase | 접근 중 적색 비율 | 정지선 전 정지 거리 (m) |", "|---|---|---|---:|---:|",
      *[f"| {r.iid} | {r.sg} | {r.phase_at_cross} | {r.red_share_on_approach if pd.isna(r.red_share_on_approach) else round(r.red_share_on_approach,2)} | {'' if pd.isna(r.stopped_before_line_m) else round(r.stopped_before_line_m,1)} |" for r in E.sort_values('t_cross').itertuples()],
      "", "- 정지선 위치는 차량 SW가 V2X로 생성한 가상 타깃(UTM)이며, 통과 phase는 같은 교차로의 최근접 SPaT(2 s 이내)에서 신호그룹을 맞춰 읽음. 신호그룹 매칭이 불확실한 경우 직진 신호로 대체",
      "", "## 2) BSM 주변 자율주행 버스 상대 위치 vs LiDAR", "",
      f"- BSM 수신 {len(bsm):,}건, 차량 {bsm['veh'].nunique()}대(익명화). 자차 전방 60 m·측방 2.5 m 이내 '선행' 관측 {len(lead):,}건",
      f"- 선행 관측 중 LiDAR 복도 거리가 있는 {len(cmp_):,}건: (V2X 종방향 거리 − LiDAR 거리) 평균 {resid.mean():+.2f} m, 중앙값 {resid.median():+.2f} m, 표준편차 {resid.std():.2f} m",
      "- 잔차 중앙값 = BSM 기준점(GNSS 안테나·차량 중심)과 LiDAR 근접면 차이 + 두 측위의 오차. 표준편차는 V2X 위치·시각 동기 품질의 상한",
      "", "## 3) 판단 로그", "",
      f"- 차로변경 실행(lc_execution) 이벤트 {lc_events}회 (프레임 {int((lc==1).sum()):,}, {int((lc==1).sum())/len(lc)*100:.1f}%), 속도 제한 모드 진입 {lim_events}회",
      f"- GUI: Automation_on {gui['Automation_on'].mean()*100:.0f}%, V2X_go 신호 {gui['V2X_go_signal'].mean()*100:.1f}%, v2x_drivingState 값 {gui['v2x_drivingState'].unique().tolist()}",
      "", "## 한계", "", "- PIM(경로 전달) 814건은 문자열 비UTF-8로 역직렬화 실패 → 경로 vs 실제 궤적 비교는 미수행(수동 파서 필요)",
      "- 단일 주행. SPaT 신호그룹↔정지선 매칭은 차량 SW 규약을 모르는 상태의 추정"]
Path("reports/v2x_events.md").write_text("\n".join(md), encoding="utf-8")
E.to_csv("data/derived/stopline_events.csv", index=False)
print("\n".join(md))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(cmp_["d_lidar"], cmp_["lon"], s=4, alpha=0.4); ax[0].plot([0, 60], [0, 60], "k--", lw=1); ax[0].set_xlabel("LiDAR corridor distance (m)"); ax[0].set_ylabel("V2X BSM longitudinal distance (m)"); ax[0].set_title(f"lead vehicle: V2X vs LiDAR (median resid {resid.median():+.1f} m)")
ax[1].hist(resid.clip(-15, 15), bins=40); ax[1].set_xlabel("V2X − LiDAR (m)"); ax[1].set_title("residual")
ph = E.loc[E["t_cross"].notna(), "phase_at_cross"].astype(str).value_counts(); ax[2].bar(ph.index, ph.values); ax[2].set_title("signal phase at stop-line crossing")
fig.tight_layout(); fig.savefig("reports/v2x_events.png", dpi=120)
