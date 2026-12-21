"""속도 구간별 yaw 응답 이득 → 언더스티어 구배 추정.

기하(Ackermann) 모델: yaw_rate = v·δ / L
실차 정상상태 모델:   yaw_rate = v·δ / (L + K_us·v²)   (K_us > 0 언더스티어)
→ 이득 g(v) = (측정 yaw_rate) / (v·δ/L) = L / (L + K_us·v²) 를 속도 구간별로 추정하고,
   1/g − 1 = (K_us/L)·v² 선형 회귀로 K_us 산출.
입력: can_decoded.parquet (VDC2 조향휠각, CCVS 속도), rt_imu (yaw rate). δ = (SWA − off)/ratio_sw, ratio_sw = MPC 조향비 17.7
출력: reports/understeer.md, understeer.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("extracted", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--wheelbase", type=float, default=4.1)
    ap.add_argument("--ratio", type=float, default=17.68, help="차량 SW(MPC) 조향비")
    ap.add_argument("--delay", type=float, default=0.20)
    args = ap.parse_args()
    ex = args.extracted
    L, dt = args.wheelbase, 0.05

    cd = pd.read_parquet(ex / "can_decoded.parquet")
    can0 = int(pd.read_parquet(ex / "can_chassis_rx.parquet", columns=["bag_ns"])["bag_ns"].iloc[0])
    imu = pd.read_parquet(ex / "rt_imu.parquet", columns=["bag_ns", "angular_velocity.z"])
    t0 = int(imu["bag_ns"].iloc[0])
    off = (can0 - t0) / 1e9
    vdc = cd[cd["src"] == "VDC2"]; ccvs = cd[cd["src"] == "CCVS"]
    tg = np.arange(5, 800, dt)
    swa = np.interp(tg - args.delay, vdc["t"].to_numpy() + off, vdc["swa_deg"].to_numpy())
    v = np.interp(tg, ccvs["t"].to_numpy() + off, ccvs["speed_kmh"].to_numpy() / 3.6)
    gz = np.interp(tg, (imu["bag_ns"].to_numpy(np.int64) - t0) / 1e9, imu["angular_velocity.z"].to_numpy())

    # 조향 영점: 직진·정속 구간에서 yaw≈0일 때의 SWA 중앙값 대신, 전체 최소제곱 절편으로 추정
    m0 = v > 1.0
    A = np.vstack([v[m0] * np.deg2rad(swa[m0]) / (args.ratio * L), v[m0] / (args.ratio * L)]).T
    g_all, c = np.linalg.lstsq(A, gz[m0], rcond=None)[0]
    swa_off = -np.rad2deg(c / g_all)  # deg
    delta = np.deg2rad(swa - swa_off) / args.ratio
    pred = v * delta / L  # 기하 모델 yaw rate

    bins = [1, 3, 5, 7, 9, 12]
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (v >= lo) & (v < hi) & (np.abs(pred) > 0.01)
        if m.sum() < 50:
            continue
        g = float(np.sum(pred[m] * gz[m]) / np.sum(pred[m] ** 2))
        r = float(np.corrcoef(pred[m], gz[m])[0, 1])
        rows.append((lo, hi, int(m.sum()), float(v[m].mean()), g, r))
    vm = np.array([r[3] for r in rows]); g = np.array([r[4] for r in rows])
    # g = g0 / (1 + k v²)  →  1/g = a + b v²,  g0 = 1/a, k = b/a, K_us = k·L  (g0: 저속 상수 이득 = 조향비 가정 오차)
    A = np.vstack([np.ones_like(vm), vm ** 2]).T
    a, b = np.linalg.lstsq(A, 1 / g, rcond=None)[0]
    g0 = float(1 / a); k = float(b / a); K_us = k * L
    ratio_geom = args.ratio / g0  # 저속 이득으로 환산한 실제 기하 조향비
    md = ["# 속도 구간별 yaw 응답 이득 · 언더스티어 구배 (CAN 실측 조향각 기준)", "",
          f"- 축거 {L} m, 차량 SW 조향비 {args.ratio}, 조향→yaw 지연 {args.delay} s, 조향 영점 {swa_off:.2f} deg (최소제곱 절편)",
          "- 이득 g = 측정 yaw rate / 기하 모델 yaw rate (v·δ/L). g<1이면 기하 모델보다 덜 돈다", "",
          "| 속도 구간 (m/s) | n | 평균 v | 이득 g | 상관 |", "|---|---:|---:|---:|---:|"]
    for lo, hi, n, vmean, gg, r in rows:
        md.append(f"| {lo}–{hi} | {n:,} | {vmean:.1f} | {gg:.3f} | {r:.3f} |")
    md += ["", f"- 2-파라미터 회귀 g = g0/(1 + K_us/L·v²): **저속 이득 g0 = {g0:.3f}** (→ 실제 기하 조향비 ≈ {ratio_geom:.1f} vs SW 가정 {args.ratio}), **K_us ≈ {K_us:.4f} s²/m** (= {np.rad2deg(K_us*9.81):.2f} deg/g)",
           "- g0 < 1은 속도와 무관한 상수 → 차량 SW의 조향비 가정과 실제 기하의 차이(또는 축거 가정 오차). 속도 의존 하락분이 언더스티어",
           "- 단일 주행·저속(≤11 m/s) 구간이므로 고속 외삽 금지"]
    (args.out / "understeer.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(vm, g, "o-"); vv = np.linspace(0, 12, 50); ax[0].plot(vv, g0 / (1 + k * vv ** 2), "--", label=f"fit g0={g0:.2f}, K_us={K_us:.4f}")
    ax[0].set_xlabel("speed (m/s)"); ax[0].set_ylabel("yaw gain vs Ackermann"); ax[0].set_ylim(0, 1.2); ax[0].legend(); ax[0].set_title("gain by speed bin")
    m = (v > 1) & (np.abs(pred) > 0.01)
    ax[1].scatter(pred[m], gz[m], s=2, alpha=0.2, c=v[m]); lim = [-0.35, 0.35]; ax[1].plot(lim, lim, "k--", lw=1)
    ax[1].set_xlabel("Ackermann yaw rate (rad/s)"); ax[1].set_ylabel("measured yaw rate"); ax[1].set_title("colored by speed")
    fig.tight_layout(); fig.savefig(args.out / "understeer.png", dpi=130)


if __name__ == "__main__":
    main()
