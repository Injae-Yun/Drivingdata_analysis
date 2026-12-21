"""S4 보강: 경로 복도 최근접 거리의 시간 변화율(range rate)로 접근 속도를 구해 TTC를 재계산하고,
선행차 추종(platooning) 구간을 식별한다. 입력: data/derived/lidar_features.parquet → reports/bev_ttc.md, bev_ttc.png"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

F = pd.read_parquet(Path("data/derived/lidar_features.parquet")).sort_values("bag_ns").reset_index(drop=True)
t = (F["bag_ns"].to_numpy(np.int64) - F["bag_ns"].iloc[0]) / 1e9
d = F["d_front"].to_numpy(); v = F["v"].to_numpy()
# 거리 시계열: 결측(복도 내 장애물 없음)은 끊긴 구간으로 취급. 1 s 창(약 20프레임) 선형회귀로 range rate
rr = np.full_like(d, np.nan)
W = 10
for i in range(W, len(d) - W):
    seg = slice(i - W, i + W + 1)
    dd = d[seg]; tt = t[seg]; ok = np.isfinite(dd)
    if ok.sum() >= 15 and (dd[ok].max() - dd[ok].min()) < 15:  # 같은 객체를 보고 있다고 간주
        rr[i] = np.polyfit(tt[ok], dd[ok], 1)[0]
closing = -rr  # 양수 = 접근
moving = v > 1.0
has = moving & np.isfinite(d) & np.isfinite(closing)
ttc_static = np.where(has, d / v, np.nan)
ttc_rr = np.where(has & (closing > 0.3), d / np.maximum(closing, 1e-3), np.nan)
follow = has & (d < 8) & (np.abs(closing) < 0.5) & (v > 2)  # 가까운 거리에서 상대속도 ~0 = 선행차 추종
share_follow = follow.sum() / max(moving.sum(), 1)

md = ["# S4 보강. range rate 기반 TTC · 선행차 추종 구간", "",
      f"- 이동 중 프레임 {int(moving.sum()):,}, 복도 최근접 거리와 1 s 창 range rate가 모두 있는 프레임 {int(has.sum()):,}",
      f"- 정지 장애물 가정 TTC(d/v): 중앙값 {np.nanmedian(ttc_static):.1f} s, <2 s 비율 {np.nanmean(ttc_static[has] < 2)*100:.1f}%",
      f"- **접근 속도 기반 TTC**(d / closing, closing > 0.3 m/s인 프레임 {int(np.isfinite(ttc_rr).sum()):,}): 중앙값 {np.nanmedian(ttc_rr):.1f} s, <2 s 비율 {np.nanmean(ttc_rr[np.isfinite(ttc_rr)] < 2)*100:.1f}% (이동 프레임 대비 {np.sum(np.nan_to_num(ttc_rr, nan=99) < 2)/max(moving.sum(),1)*100:.1f}%)",
      f"- 선행차 추종(거리 < 8 m, |상대속도| < 0.5 m/s, v > 2 m/s) 프레임 {int(follow.sum()):,} = 이동 프레임의 **{share_follow*100:.1f}%**, 추종 중 평균 거리 {np.nanmean(d[follow]):.1f} m · 평균 속도 {np.nanmean(v[follow]):.1f} m/s",
      "", "## 해석", "",
      "- 정지 가정 TTC가 짧게 나온 주원인은 선행 자율주행 버스를 수 m 간격으로 따라간 군집 주행 구간이다. 상대속도를 반영하면 임계 2 s 미만 비율이 크게 줄어든다.",
      "- Automobile_2d TTCSafetyShield(TTC<2 s 즉시 제동)는 정지 가정이 아니라 상대속도 기반 TTC여야 실도로 추종 구간에서 불필요하게 개입하지 않는다 → 시뮬레이터 안전 필터 설계에 반영할 항목.",
      "- range rate는 LiDAR 최근접 거리의 시간 미분이라 다른 객체로 바뀌는 순간(점프 15 m 이상)은 제외했다. 단일 주행 결과."]
Path("reports/bev_ttc.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(t, d, lw=0.6, label="corridor nearest d (m)"); ax[0].plot(t, v, lw=0.6, alpha=0.7, label="ego speed (m/s)")
ax[0].fill_between(t, 0, 80, where=follow, color="orange", alpha=0.2, label="following")
ax[0].set_ylim(0, 80); ax[0].set_xlabel("t (s)"); ax[0].legend(fontsize=8); ax[0].set_title("corridor distance & following segments")
ax[1].hist(np.clip(ttc_static[has], 0, 20), bins=40, alpha=0.6, label="static assumption"); ax[1].hist(np.clip(ttc_rr[np.isfinite(ttc_rr)], 0, 20), bins=40, alpha=0.6, label="range-rate based")
ax[1].axvline(2, color="r", ls="--"); ax[1].set_xlabel("TTC (s)"); ax[1].legend(); ax[1].set_title("TTC distributions")
m = has
ax[2].scatter(d[m], closing[m], s=2, alpha=0.2); ax[2].axhline(0, color="k", lw=0.8); ax[2].set_xlabel("distance (m)"); ax[2].set_ylabel("closing speed (m/s)"); ax[2].set_title("distance vs closing speed")
fig.tight_layout(); fig.savefig("reports/bev_ttc.png", dpi=120)
