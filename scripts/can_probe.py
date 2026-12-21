"""DBC 없는 CAN 로그에서 조향각·속도·yaw rate 신호를 역추적.

1) 29-bit 확장 ID → J1939 PGN 해석, 표준 PGN(EEC1, CCVS, VDC2, EBC2 ...) 후보 표기
2) 무차별 탐색: ID별 8/16비트 필드(오프셋·엔디안·부호) 후보를 20 Hz로 재샘플해
   기준 신호(SWA_cmd 조향 명령, IMU yaw rate, RTK 속도)와의 상관을 계산 → 상위 후보 보고
출력: reports/can_probe.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KNOWN_PGN = {
    61444: "EEC1 (엔진 회전수 B3-4, 1/8 rpm)",
    61443: "EEC2 (가속페달 B1 0.4%)",
    65265: "CCVS (차량 속도 B1-2, 1/256 km/h; 브레이크/크루즈 스위치)",
    61449: "VDC2 (조향휠 각도 B0-1 1/1024 rad −31.374; yaw rate B3-4 1/8192 rad/s −3.92; 횡가속 B5-6)",
    65215: "EBC2 (전/후축 휠 속도)",
    61441: "EBC1 (브레이크 페달, ASR/ABS)",
    65248: "VD (주행거리)",
    65217: "VDHR (고해상도 주행거리)",
    61445: "ETC2 (기어)",
    65254: "TD (시각/일자)",
    65262: "ET1 (엔진 냉각수 온도)",
    65271: "VEP1 (배터리 전압)",
    65276: "DD (연료 잔량)",
}


def pgn_of(can_id: int) -> tuple[int, int, int]:
    pf = (can_id >> 16) & 0xFF
    ps = (can_id >> 8) & 0xFF
    sa = can_id & 0xFF
    pgn = (pf << 8) | (ps if pf >= 240 else 0)
    return pgn, pf, sa


def candidates(data: np.ndarray):
    """data: (N, 8) uint8 → {name: float array}"""
    out = {}
    for b in range(8):
        out[f"u8@{b}"] = data[:, b].astype(float)
    for b in range(7):
        le = data[:, b].astype(np.uint16) | (data[:, b + 1].astype(np.uint16) << 8)
        be = (data[:, b].astype(np.uint16) << 8) | data[:, b + 1].astype(np.uint16)
        out[f"u16le@{b}"] = le.astype(float)
        out[f"s16le@{b}"] = le.astype(np.int16).astype(float)
        out[f"u16be@{b}"] = be.astype(float)
        out[f"s16be@{b}"] = be.astype(np.int16).astype(float)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("extracted", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/can_probe.md"))
    ap.add_argument("--min-frames", type=int, default=8000)
    ap.add_argument("--dt", type=float, default=0.05)
    args = ap.parse_args()
    ex = args.extracted

    can = pd.read_parquet(ex / "can_chassis_rx.parquet", columns=["bag_ns", "id", "dlc", "data"])
    can = can[can["dlc"] == 8]
    t0 = can["bag_ns"].iloc[0]
    can["t"] = (can["bag_ns"].to_numpy(np.int64) - t0) / 1e9
    tx = pd.read_parquet(ex / "acu_new_ioniqw_TX.parquet", columns=["bag_ns", "SWA_cmd", "Ax_cmd"])
    imu = pd.read_parquet(ex / "rt_imu.parquet", columns=["bag_ns", "angular_velocity.z"])
    odom = pd.read_parquet(ex / "rt_odom.parquet", columns=["bag_ns", "twist.twist.linear.x"])
    for df in (tx, imu, odom):
        df["t"] = (df["bag_ns"].to_numpy(np.int64) - t0) / 1e9
    tg = np.arange(5, 800, args.dt)
    refs = {
        "SWA_cmd": np.interp(tg, tx["t"], tx["SWA_cmd"]),
        "yaw_rate(IMU)": np.interp(tg, imu["t"], imu["angular_velocity.z"]),
        "speed(RTK)": np.interp(tg, odom["t"], odom["twist.twist.linear.x"]),
        "Ax_cmd": np.interp(tg, tx["t"], tx["Ax_cmd"]),
    }

    lines = ["# CAN 섀시 버스 역추적 (DBC 없음)", "",
             f"- 프레임 {len(can):,}건, ID {can['id'].nunique()}개, 모두 29-bit 확장 ID → J1939 PGN으로 해석", "",
             "## ID 목록 (J1939 해석)", "", "| CAN ID | hex | PGN | PF | SA | 건수 | Hz | 표준 PGN 추정 |", "|---|---|---:|---:|---:|---:|---:|---|"]
    counts = can["id"].value_counts()
    dur = can["t"].iloc[-1] - can["t"].iloc[0]
    for cid, n in counts.items():
        pgn, pf, sa = pgn_of(int(cid))
        lines.append(f"| {cid} | 0x{int(cid):08X} | {pgn} | {pf} | {sa} | {n:,} | {n/dur:.1f} | {KNOWN_PGN.get(pgn, '')} |")
    lines.append("")

    results = []
    for cid, n in counts.items():
        if n < args.min_frames:
            continue
        sub = can[can["id"] == cid]
        data = np.stack(sub["data"].to_numpy()).astype(np.uint8)
        t = sub["t"].to_numpy()
        for name, arr in candidates(data).items():
            if arr.std() == 0:
                continue
            # 재샘플 (최근값 유지)
            idx = np.searchsorted(t, tg, side="right") - 1
            ok = idx >= 0
            sig = arr[idx[ok]]
            for rname, ref in refs.items():
                r = ref[ok]
                if r.std() == 0:
                    continue
                best, best_lag = 0.0, 0
                for lag in range(0, 11):  # 0~0.5 s: CAN 신호가 명령보다 늦을 수 있음
                    a = sig[lag:]; b = r[: len(r) - lag] if lag else r
                    c = np.corrcoef(a, b)[0, 1]
                    if np.isfinite(c) and abs(c) > abs(best):
                        best, best_lag = c, lag
                results.append((abs(best), best, best_lag * args.dt, int(cid), name, rname, float(arr.std())))
    results.sort(reverse=True)

    lines += ["## 기준 신호별 상위 후보 필드 (|상관| 기준)", ""]
    for rname in refs:
        lines += [f"### vs {rname}", "", "| CAN ID | PGN | 필드 | 상관 | 지연(s) | 필드 std |", "|---|---:|---|---:|---:|---:|"]
        shown = 0
        seen = set()
        for absr, r, lag, cid, name, rn, sd in results:
            if rn != rname or (cid, name.split("@")[1]) in seen:
                continue
            seen.add((cid, name.split("@")[1]))
            lines.append(f"| {cid} (0x{cid:08X}) | {pgn_of(cid)[0]} | {name} | {r:+.3f} | {lag:.2f} | {sd:.1f} |")
            shown += 1
            if shown >= 8:
                break
        lines.append("")

    lines += ["## 해석 메모", "",
              "- |상관| ≥ 0.9인 16비트 필드가 조향·속도의 실측 후보. 표준 PGN(VDC2 61449, CCVS 65265)과 오프셋이 맞으면 스케일을 표준값으로 적용",
              "- 조향 후보가 나오면 kinematics_fit에서 명령 대신 실측 조향각을 입력해 응답 이득 0.55의 원인(추종 손실 vs 슬립)을 분리"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[lines.index("## 기준 신호별 상위 후보 필드 (|상관| 기준)"):]))


if __name__ == "__main__":
    main()
