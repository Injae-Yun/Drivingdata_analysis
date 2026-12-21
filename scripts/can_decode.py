"""CAN 프레임에서 J1939 표준 PGN 신호를 디코딩 (can_probe.py 결과로 확인된 필드만).

- PGN 61449 VDC2 (0x18F0090B): B0-1 조향휠 각도 (1/1024 rad, −31.374 rad), B3-4 yaw rate (1/8192 rad/s, −3.92), B5-6 횡가속 (1/2048 m/s², −15.687)
- PGN 65265 CCVS (0x18FEF1xx): B1-2 휠 기반 차속 (1/256 km/h)
- PGN 65215 EBC2 (0x18FEBF0B): B0-1 전축 속도 (1/256 km/h), B2 좌전륜 상대 (1/16 km/h −7.8125), B3 우전륜 상대
스케일 검증: SWA_cmd(deg), IMU yaw rate, RTK 속도와 회귀 → 기울기≈1이면 표준 스케일 확인
출력: data/extracted/can_decoded.parquet, reports/can_decode.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

VDC2_ID = 0x18F0090B
CCVS_IDS = (0x18FEF1EF, 0x18FEF100)
EBC2_ID = 0x18FEBF0B


def u16le(d: np.ndarray, b: int) -> np.ndarray:
    return d[:, b].astype(np.uint16) | (d[:, b + 1].astype(np.uint16) << 8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("extracted", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/can_decode.md"))
    args = ap.parse_args()
    ex = args.extracted
    can = pd.read_parquet(ex / "can_chassis_rx.parquet", columns=["bag_ns", "id", "dlc", "data"])
    can = can[can["dlc"] == 8]
    t0 = can["bag_ns"].iloc[0]

    def frames(cid):
        sub = can[can["id"] == cid]
        return (sub["bag_ns"].to_numpy(np.int64) - t0) / 1e9, np.stack(sub["data"].to_numpy()).astype(np.uint8)

    t_v, d_v = frames(VDC2_ID)
    vdc2 = pd.DataFrame({"t": t_v,
                         "swa_rad": u16le(d_v, 0) / 1024.0 - 31.374,
                         "yaw_rate": u16le(d_v, 3) / 8192.0 - 3.92,
                         "lat_acc": u16le(d_v, 5) / 2048.0 - 15.687})
    vdc2["swa_deg"] = np.rad2deg(vdc2["swa_rad"])
    t_c, d_c = frames(CCVS_IDS[0])
    ccvs = pd.DataFrame({"t": t_c, "speed_kmh": u16le(d_c, 1) / 256.0})
    t_e, d_e = frames(EBC2_ID)
    ebc2 = pd.DataFrame({"t": t_e, "front_axle_kmh": u16le(d_e, 0) / 256.0,
                         "fl_rel_kmh": d_e[:, 2] / 16.0 - 7.8125, "fr_rel_kmh": d_e[:, 3] / 16.0 - 7.8125,
                         "rl_rel_kmh": d_e[:, 4] / 16.0 - 7.8125, "rr_rel_kmh": d_e[:, 5] / 16.0 - 7.8125})

    # 검증용 기준
    tx = pd.read_parquet(ex / "acu_new_ioniqw_TX.parquet", columns=["bag_ns", "SWA_cmd"])
    imu = pd.read_parquet(ex / "rt_imu.parquet", columns=["bag_ns", "angular_velocity.z"])
    odom = pd.read_parquet(ex / "rt_odom.parquet", columns=["bag_ns", "twist.twist.linear.x"])
    for df in (tx, imu, odom):
        df["t"] = (df["bag_ns"].to_numpy(np.int64) - t0) / 1e9
    tg = np.arange(5, 800, 0.05)
    swa_cmd = np.interp(tg, tx["t"], tx["SWA_cmd"]); swa_can = np.interp(tg, vdc2["t"], vdc2["swa_deg"])
    gz = np.interp(tg, imu["t"], imu["angular_velocity.z"]); yr_can = np.interp(tg, vdc2["t"], vdc2["yaw_rate"])
    v_rtk = np.interp(tg, odom["t"], odom["twist.twist.linear.x"]) * 3.6; v_can = np.interp(tg, ccvs["t"], ccvs["speed_kmh"])
    v_ebc = np.interp(tg, ebc2["t"], ebc2["front_axle_kmh"])

    def fit(a, b):  # b ≈ k·a + c
        k, c = np.polyfit(a, b, 1); r = np.corrcoef(a, b)[0, 1]; return k, c, r

    rows = []
    for name, a, b, unit in [("조향휠 각 VDC2 vs SWA_cmd", swa_cmd, swa_can, "deg"),
                             ("yaw rate VDC2 vs IMU", gz, yr_can, "rad/s"),
                             ("차속 CCVS vs RTK", v_rtk, v_can, "km/h"),
                             ("전축 속도 EBC2 vs RTK", v_rtk, v_ebc, "km/h")]:
        k, c, r = fit(a, b)
        rows.append(f"| {name} | {k:.4f} | {c:+.3f} {unit} | {r:.4f} | {np.sqrt(np.mean((b-(k*a+c))**2)):.3f} {unit} |")
    # 조향 명령 대비 실제 조향각 추종 이득 (지연 보정 후)
    best = max(((np.corrcoef(swa_cmd[:len(tg)-d], swa_can[d:])[0, 1], d) for d in range(0, 11)), key=lambda x: x[0])
    d = best[1]; k_track, c_track, r_track = fit(swa_cmd[:len(tg)-d], swa_can[d:])

    out = ex / "can_decoded.parquet"
    merged = pd.concat([vdc2.assign(src="VDC2"), ccvs.assign(src="CCVS"), ebc2.assign(src="EBC2")], ignore_index=True).sort_values("t")
    merged.to_parquet(out, index=False)

    md = ["# CAN J1939 표준 PGN 디코딩 검증", "",
          "| 신호 | 기울기 k (기준→CAN) | 절편 | 상관 | 잔차 RMSE |", "|---|---:|---:|---:|---:|", *rows, "",
          f"- 조향 명령 → CAN 실측 조향각: 최적 지연 {d*0.05:.2f} s, 추종 이득 {k_track:.3f} (절편 {c_track:+.2f} deg, 상관 {r_track:.4f})",
          "- 기울기 ≈ 1이면 J1939 표준 스케일이 맞음. 조향 추종 이득이 1보다 작으면 kinematics_fit의 '응답 이득 0.55' 중 액추에이터 추종 손실 몫이 분리됨",
          f"- 출력: `{out.as_posix()}` (VDC2 {len(vdc2):,}, CCVS {len(ccvs):,}, EBC2 {len(ebc2):,} 행)"]
    args.out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
