"""추출된 parquet로 DATA_CARD.md 생성 (집계 수치만, 원본 좌표·영상은 포함하지 않음)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def hz(df: pd.DataFrame) -> float:
    t = df["bag_ns"].to_numpy(dtype=np.int64)
    if len(t) < 2:
        return 0.0
    return float(len(t) / ((t[-1] - t[0]) / 1e9))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("extracted", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/DATA_CARD.md"))
    args = ap.parse_args()
    ex = args.extracted
    summary = json.loads((ex / "_extract_summary.json").read_text(encoding="utf-8"))

    lines = ["# DATA CARD — 세종 테스트베드 자율주행 실증 주행 로그 (재추출본)", ""]
    lines += ["- 원본: ROS1 bag v2.0, 13.3 GB, 3,208,921 메시지, 40 토픽 (원본·영상·포인트클라우드 비공개)",
              "- 수집: 2021-11-24 10:34:43 ~ 10:48:17 (814 s), 세종시 자율주행 테스트베드, 아이오닉 기반 자율주행차 (국책과제 실증)",
              "- 재추출: `scripts/extract_bag.py` (rosbags, bag 내장 msgdef 등록)", ""]

    # 토픽 표
    lines += ["## 토픽별 추출 결과", "", "| 토픽 | 행 수 | 메시지 수 | 평균 Hz | 역직렬화 실패 | 파일 |", "|---|---:|---:|---:|---:|---|"]
    frames: dict[str, pd.DataFrame] = {}
    for topic, s in sorted(summary.items()):
        f = ex / s["file"]
        rate = ""
        if f.exists():
            try:
                df = pd.read_parquet(f, columns=["bag_ns"])
                rate = f"{hz(df):.1f}"
            except Exception:  # noqa: BLE001
                rate = "?"
        lines.append(f"| `{topic}` | {s['rows']:,} | {s['msgs']:,} | {rate} | {s['deser_fail']} | `{s['file']}` |")
    lines.append("")

    # 주행 요약 (odom)
    odom = pd.read_parquet(ex / "rt_odom.parquet")
    x = odom["pose.pose.position.x"].to_numpy(); y = odom["pose.pose.position.y"].to_numpy()
    step = np.hypot(np.diff(x), np.diff(y))
    dist = float(step.sum())
    v = odom["twist.twist.linear.x"].to_numpy()
    t = (odom["bag_ns"].to_numpy(dtype=np.int64) - odom["bag_ns"].iloc[0]) / 1e9
    moving = v > 0.5
    lines += ["## 주행 요약 (RTK 오도메트리 `/rt/odom`, UTM)", "",
              f"- 주행 거리: **{dist/1000:.2f} km** (연속 위치차 합)",
              f"- 속도: 평균 {v.mean():.2f} m/s, 이동 중 평균 {v[moving].mean():.2f} m/s, 최대 {v.max():.2f} m/s ({v.max()*3.6:.1f} km/h)",
              f"- 정차(<0.5 m/s) 비율: {(~moving).mean()*100:.1f}% of {len(v):,} 샘플, 기록 시간 {t[-1]:.1f} s",
              f"- 위치 공분산 중앙값: x {np.median(np.stack(odom['pose.covariance'].to_numpy())[:,0]):.2e}, y {np.median(np.stack(odom['pose.covariance'].to_numpy())[:,7]):.2e}", ""]

    # RTK 품질
    pt = pd.read_parquet(ex / "rt_pos_type.parquet")
    ns = pd.read_parquet(ex / "rt_nav_status.parquet")
    lines += ["## 측위 품질", "", "| pos_type | 비율 |", "|---|---:|"]
    for k, c in pt["data"].value_counts().items():
        lines.append(f"| {k} | {c/len(pt)*100:.2f}% |")
    lines += ["", "| nav_status | 비율 |", "|---|---:|"]
    for k, c in ns["data"].value_counts().items():
        lines.append(f"| {k} | {c/len(ns)*100:.2f}% |")
    lines.append("")

    # 제어 명령
    tx = pd.read_parquet(ex / "acu_new_ioniqw_TX.parquet")
    lines += ["## 제어 명령 (`/acu_new_ioniqw_TX`)", "",
              f"- 조향 명령 SWA_cmd: 범위 [{tx['SWA_cmd'].min():.1f}, {tx['SWA_cmd'].max():.1f}] deg, 표준편차 {tx['SWA_cmd'].std():.2f}",
              f"- 가감속 명령 Ax_cmd: 범위 [{tx['Ax_cmd'].min():.2f}, {tx['Ax_cmd'].max():.2f}] m/s², 표준편차 {tx['Ax_cmd'].std():.3f}",
              f"- MDPS_Enable(조향 자동) 비율 {tx['MDPS_Enable'].mean()*100:.1f}%, ACC_Enable 비율 {tx['ACC_Enable'].mean()*100:.1f}%", ""]

    # 센서
    cam = pd.read_parquet(ex / "front_camera_image_raw_compressed.parquet")
    vel = pd.read_parquet(ex / "velodyne_pointcloud.parquet")
    lines += ["## 센서", "",
              f"- 전방 카메라: {len(cam):,} 프레임, {hz(cam):.1f} Hz, 평균 {cam['nbytes'].mean()/1024:.0f} KB/프레임 ({cam['format'].iloc[0]})",
              f"- Velodyne: {len(vel):,} 프레임, {hz(vel):.1f} Hz, 프레임당 점 수 평균 {vel['n_points'].mean():,.0f} (min {vel['n_points'].min():,}, max {vel['n_points'].max():,}), 필드 {list(vel['fields'].iloc[0])}", ""]

    # V2X
    spat = pd.read_parquet(ex / "cest_v2x_spat_rx.parquet")
    bsm = pd.read_parquet(ex / "cest_v2x_bsm_rx.parquet")
    lines += ["## V2X", "",
              f"- SPaT: {len(spat):,} 건, 교차로 ID {spat['intersectionID'].nunique()}개, 직진 phaseStatus 분포 {spat['straightSignal.phaseStatus'].value_counts().to_dict()}",
              f"- BSM(주변 차량): {len(bsm):,} 건, 차량번호 {bsm['vehicleNumber'].nunique()}대, 속도 범위 [{bsm['speed'].min():.1f}, {bsm['speed'].max():.1f}]",
              "- PIM(경로 전달): 814 건, 문자열 필드 비UTF-8 바이트로 역직렬화 실패 → raw 보존, S5에서 디코딩", ""]

    lines += ["## 한계", "", "- 단일 주행 814 s → 모델 일반화 주장 불가, 파이프라인·방법론 검증용",
              "- 카메라·LiDAR·좌표 원본은 비공개. 본 카드의 수치는 집계값만 포함"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
