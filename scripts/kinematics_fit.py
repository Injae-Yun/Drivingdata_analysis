"""S2. 실주행 로그로 Kinematic Bicycle Model 파라미터 동정 및 예측 오차 평가.

모델 (Automobile_2d `vehicle.py::kinematic_bicycle_step`와 동일 구조):
    yaw_rate = v / L * tan(delta),  delta = (SWA - swa_offset) / steer_ratio
    x' = v cos(theta), y' = v sin(theta)

입력 (data/extracted):
  - rt_odom.parquet            : RTK 위치(UTM)·속도·자세 (200 Hz)
  - rt_imu.parquet             : 자이로 z (측정 yaw rate)
  - acu_new_ioniqw_TX.parquet  : SWA_cmd (조향휠 각도 명령, deg). 보고값 SWA_Report는 로그 전체가 0이라 사용 불가
    → 측정 조향각 대신 명령을 쓰므로 동정된 지연에는 액추에이터 응답 지연이 포함됨
  - host_vehicle_filter_msg    : 차량 필터 v_x, yaw_rate (비교용)

출력 (reports/):
  - kinematics_fit.md   : 파라미터 표, 잔차 통계, 윈도우 예측 오차(ADE/FDE)
  - kinematics_fit.png  : yaw rate 측정 vs 모델, 예측 오차 분포 (절대 좌표 없음)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def quat_to_yaw(x, y, z, w):
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def resample(df: pd.DataFrame, t_grid: np.ndarray, cols: list[str], tcol="t") -> dict[str, np.ndarray]:
    out = {}
    t = df[tcol].to_numpy()
    for c in cols:
        out[c] = np.interp(t_grid, t, df[c].to_numpy(dtype=float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("extracted", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--dt", type=float, default=0.05, help="재샘플 주기(s), Automobile_2d Δt와 동일")
    ap.add_argument("--window", type=float, default=5.0, help="개루프 예측 윈도우(s)")
    ap.add_argument("--vmin", type=float, default=1.0, help="동정에 쓰는 최소 속도(m/s)")
    ap.add_argument("--wheelbase", type=float, default=2.7, help="축거 고정값(m). 0이면 함께 추정(식별성 약함)")
    ap.add_argument("--steer", choices=["cmd", "can"], default="cmd", help="조향 입력: cmd=SWA_cmd 명령, can=VDC2 실측 조향휠각(can_decoded.parquet)")
    ap.add_argument("--tag", default="", help="출력 파일 접미사")
    args = ap.parse_args()
    ex = args.extracted
    args.out.mkdir(parents=True, exist_ok=True)

    odom = pd.read_parquet(ex / "rt_odom.parquet")
    imu = pd.read_parquet(ex / "rt_imu.parquet")
    acu = pd.read_parquet(ex / "acu_new_ioniqw_TX.parquet")
    rep = pd.read_parquet(ex / "acu_new_ioniqw.parquet")
    steer_col = "SWA_cmd"
    if rep["SWA_Report"].std() > 0:
        acu, steer_col = rep, "SWA_Report"
    if args.steer == "can":
        cd = pd.read_parquet(ex / "can_decoded.parquet")
        can0 = int(pd.read_parquet(ex / "can_chassis_rx.parquet", columns=["bag_ns"])["bag_ns"].iloc[0])
        acu = cd[cd["src"] == "VDC2"][["t", "swa_deg"]].rename(columns={"swa_deg": "SWA_can"}).copy()
        acu["bag_ns"] = (acu["t"].to_numpy() * 1e9).astype(np.int64) + can0  # can_decode의 t는 CAN 첫 프레임 기준
        steer_col = "SWA_can"
    hvf = pd.read_parquet(ex / "host_vehicle_filter_msg.parquet")
    mpc = pd.read_parquet(ex / "mpc_manager_result.parquet")

    t0 = odom["bag_ns"].iloc[0]
    for df in (odom, imu, acu, hvf, mpc):
        df["t"] = (df["bag_ns"].to_numpy(dtype=np.int64) - t0) / 1e9
    odom, imu, acu, hvf, mpc = (df.sort_values("t") for df in (odom, imu, acu, hvf, mpc))
    mpc["fsa0"] = np.stack(mpc["u_sequence_FSA"].to_numpy())[:, 0]

    odom["yaw"] = quat_to_yaw(odom["pose.pose.orientation.x"], odom["pose.pose.orientation.y"],
                              odom["pose.pose.orientation.z"], odom["pose.pose.orientation.w"])
    # 공통 시간 격자
    t_end = min(odom["t"].iloc[-1], imu["t"].iloc[-1], acu["t"].iloc[-1])
    tg = np.arange(0, t_end, args.dt)
    o = resample(odom, tg, ["pose.pose.position.x", "pose.pose.position.y", "twist.twist.linear.x"])
    yaw_u = np.unwrap(odom["yaw"].to_numpy())
    yaw = np.interp(tg, odom["t"].to_numpy(), yaw_u)
    gz = resample(imu, tg, ["angular_velocity.z"])["angular_velocity.z"]
    swa = resample(acu, tg, [steer_col])[steer_col]
    v = o["twist.twist.linear.x"]
    x, y = o["pose.pose.position.x"], o["pose.pose.position.y"]
    yaw_rate_odom = np.gradient(yaw, args.dt)

    # 1) yaw-rate 모델 동정: gz ≈ v/L * tan((swa - off)/ratio)  (부호 포함), 지연 d(샘플) 격자 탐색
    mask = v > args.vmin

    Lfix = args.wheelbase if args.wheelbase > 0 else None

    def model(p, swa_s):
        if Lfix:
            ratio, off = p; L = Lfix
        else:
            L, ratio, off = p
        return v / L * np.tan(np.deg2rad((swa_s - off) / ratio))

    def fit(swa_s, m, sign=1.0):
        if Lfix:
            r = least_squares(lambda p: (model(p, swa_s) - gz)[m], x0=[sign * 15.0, 0.0],
                              bounds=([5.0, -30.0], [60.0, 30.0]) if sign > 0 else ([-60.0, -30.0], [-5.0, 30.0]))
            return (Lfix, r.x[0], r.x[1]), r
        r = least_squares(lambda p: (model(p, swa_s) - gz)[m], x0=[4.0, sign * 18.0, 0.0],
                          bounds=([1.5, 5.0, -30.0], [7.0, 60.0, 30.0]) if sign > 0 else ([1.5, -60.0, -30.0], [7.0, -5.0, 30.0]))
        return tuple(r.x), r

    best = None
    for d in range(0, 21):  # 0~1.0 s 지연
        swa_s = np.roll(swa, d)
        m = mask.copy(); m[:d] = False
        (L_, ratio_, off_), res = fit(swa_s, m)
        rmse = float(np.sqrt(np.mean(res.fun ** 2)))
        if best is None or rmse < best["rmse"]:
            best = {"L": L_, "ratio": ratio_, "off": off_, "delay_s": d * args.dt, "rmse": rmse, "d": d}
    # 부호가 반대일 가능성(ratio 음수) 확인
    swa_s = np.roll(swa, best["d"]); m = mask.copy(); m[:best["d"]] = False
    (Ln, rn, on), res_neg = fit(swa_s, m, sign=-1.0)
    rmse_neg = float(np.sqrt(np.mean(res_neg.fun ** 2)))
    if rmse_neg < best["rmse"]:
        best.update({"L": Ln, "ratio": rn, "off": on, "rmse": rmse_neg})
    L, ratio, off, d = best["L"], best["ratio"], best["off"], best["d"]
    swa_s = np.roll(swa, d)
    gz_hat = model([ratio, off] if Lfix else [L, ratio, off], swa_s)
    r = (gz_hat - gz)[m]
    yaw_stats = {"rmse": float(np.sqrt(np.mean(r ** 2))), "mae": float(np.mean(np.abs(r))),
                 "r2": float(1 - np.sum(r ** 2) / np.sum((gz[m] - gz[m].mean()) ** 2)),
                 "gz_std": float(gz[m].std()), "n": int(m.sum())}
    # L과 ratio는 v/L·tan(δ)에서 곱으로 묶여 식별이 약함 → 유효 조향 이득 L·ratio도 보고
    # 2) 개루프 윈도우 예측: 측정 v·swa로 적분, 시작 상태는 RTK
    W = int(args.window / args.dt)
    ade, fde, head_err = [], [], []
    starts = range(0, len(tg) - W, W // 2)
    for s in starts:
        if not mask[s:s + W].all():
            continue
        th = yaw[s]; px, py = x[s], y[s]
        errs = []
        for k in range(s, s + W):
            delta = np.deg2rad((swa_s[k] - off) / ratio)
            th = th + v[k] / L * np.tan(delta) * args.dt
            px = px + v[k] * np.cos(th) * args.dt
            py = py + v[k] * np.sin(th) * args.dt
            errs.append(np.hypot(px - x[k + 1], py - y[k + 1]))
        ade.append(np.mean(errs)); fde.append(errs[-1]); head_err.append(abs(wrap(th - yaw[s + W])))
    ade, fde, head_err = map(np.array, (ade, fde, head_err))

    # 비교: 차량 자체 필터 yaw_rate vs IMU
    h = resample(hvf, tg, ["yaw_rate", "v_x"])
    # MPC 전륜 조향각 명령(rad) 대비 조향휠 명령(deg)의 비 = 차량 측 소프트웨어가 쓰는 조향비
    fsa = resample(mpc, tg, ["fsa0"])["fsa0"]
    mm = m & (np.abs(fsa) > 0.005)
    ratio_mpc = float(np.sum(swa[mm] * np.rad2deg(fsa[mm])) / np.sum(np.rad2deg(fsa[mm]) ** 2))
    gain_track = float(ratio_mpc / abs(ratio))  # 명령 기준 유효 조향비 대비 → 실제 yaw 응답이 기하 모델의 몇 %인지
    rh = (h["yaw_rate"] - gz)[m]
    hvf_rmse = float(np.sqrt(np.mean(rh ** 2)))
    # 비교: 등속 직진(조향 무시) 베이스라인
    fde_cv = []
    for s in starts:
        if not mask[s:s + W].all():
            continue
        th = yaw[s]; px = x[s] + np.cumsum(v[s:s + W] * np.cos(th)) * args.dt; py = y[s] + np.cumsum(v[s:s + W] * np.sin(th)) * args.dt
        fde_cv.append(np.hypot(px[-1] - x[s + W], py[-1] - y[s + W]))
    fde_cv = np.array(fde_cv)

    md = [
        "# S2. Kinematic Bicycle Model 동정 결과 (세종 실증 주행 로그 814 s)", "",
        f"- 재샘플 Δt {args.dt} s, 동정 구간 v > {args.vmin} m/s: {yaw_stats['n']:,} 샘플 ({yaw_stats['n']*args.dt:.0f} s)",
        f"- 모델: yaw_rate = v/L · tan((SWA − off)/ratio), SWA = `{steer_col}` (deg), 지연 d 격자 탐색(0~1 s)",
        ("- 조향 보고값 `SWA_Report`는 로그 전체가 0 → 조향 **명령** `SWA_cmd`를 입력으로 사용. 따라서 동정된 지연 = 명령→차체 yaw 응답(액추에이터 포함)" if steer_col == "SWA_cmd" else "- 조향 입력 = CAN J1939 VDC2(PGN 61449) 실측 조향휠각 (표준 스케일 1/1024 rad; `can_decode.py` 검증: 명령 대비 이득 1.000·지연 0.10 s). 따라서 동정된 지연 = 조향각→차체 yaw 응답"), "",
        "## 동정 파라미터", "", "| 파라미터 | 값 | 비고 |", "|---|---:|---|",
        f"| 축거 L | {L:.3f} m | {f'고정값 {Lfix} m' if Lfix else '동시 추정(식별성 약함)'} — 자차는 BSM 제원상 길이 7.71 m·정원 23명 소형버스(아이오닉 아님) |",
        f"| 유효 조향비 ratio (명령→yaw) | {ratio:.2f} | 조향휠 명령 각 / 유효 전륜각. 부호 = 좌회전 양수 규약 |",
        f"| 조향비 (차량 SW, SWA_cmd/MPC 전륜각) | {ratio_mpc:.2f} | MPC가 가정한 기하 조향비 |",
        f"| yaw 응답 이득 | {gain_track:.2f} | (차량 SW 조향비 / 유효 조향비): 1보다 작으면 명령 대비 실제 yaw 응답이 작음 → 조향 추종 손실·타이어 슬립·언더스티어 가능. 실제 조향각은 CAN 디코딩(DBC) 필요 |",
        f"| SWA 오프셋 | {off:.2f} deg | 센서 영점 |",
        f"| 유효 조향 이득 L·ratio | {L*ratio:.2f} m | 식별 가능한 결합 파라미터 |",
        f"| 조향→yaw 지연 | {best['delay_s']:.2f} s | 격자 탐색 최적 |", "",
        "## yaw rate 적합 (IMU 자이로 z 기준)", "", "| 지표 | 모델 | 차량 자체 필터(host_vehicle_filter) |", "|---|---:|---:|",
        f"| RMSE (rad/s) | {yaw_stats['rmse']:.4f} | {hvf_rmse:.4f} |",
        f"| MAE (rad/s) | {yaw_stats['mae']:.4f} | — |",
        f"| R² | {yaw_stats['r2']:.3f} | — |",
        f"| 측정 yaw rate 표준편차 | {yaw_stats['gz_std']:.4f} | — |", "",
        f"## 개루프 {args.window:.0f} s 윈도우 예측 오차 (측정 v·SWA로 적분, 시작 상태 RTK) — n={len(ade)}", "",
        "| 지표 | Bicycle Model | 등속 직진 베이스라인 |", "|---|---:|---:|",
        f"| ADE 평균 (m) | {ade.mean():.2f} | — |",
        f"| FDE 평균 / 중앙값 (m) | {fde.mean():.2f} / {np.median(fde):.2f} | {fde_cv.mean():.2f} / {np.median(fde_cv):.2f} |",
        f"| FDE 90분위 (m) | {np.percentile(fde,90):.2f} | {np.percentile(fde_cv,90):.2f} |",
        f"| 종단 heading 오차 평균 (deg) | {np.rad2deg(head_err.mean()):.2f} | — |", "",
        "## 해석", "",
        "- 축거와 조향비는 곱으로만 식별되므로 개별 값보다 L·ratio와 지연이 의미 있는 결과다.",
        "- Automobile_2d의 1차 적분 bicycle model이 실차 궤적을 어느 정도 재현하는지(FDE)와, 조향 지연을 모델에 넣어야 하는지를 보여준다.",
        "- 단일 주행 로그이므로 일반화 주장은 하지 않는다.",
    ]
    (args.out / f"kinematics_fit{args.tag}.md").write_text("\n".join(md), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    seg = slice(int(100 / args.dt), int(160 / args.dt))
    ax[0].plot(tg[seg], gz[seg], label="IMU gyro z", lw=1); ax[0].plot(tg[seg], gz_hat[seg], label="bicycle model", lw=1, alpha=0.8)
    ax[0].set_title("yaw rate (60 s segment)"); ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("rad/s"); ax[0].legend()
    ax[1].scatter(gz[m], gz_hat[m], s=2, alpha=0.3); lim = [gz[m].min(), gz[m].max()]; ax[1].plot(lim, lim, "k--", lw=1)
    ax[1].set_title(f"model vs measured (R²={yaw_stats['r2']:.3f})"); ax[1].set_xlabel("measured"); ax[1].set_ylabel("model")
    ax[2].hist(fde, bins=30, alpha=0.7, label="bicycle"); ax[2].hist(fde_cv, bins=30, alpha=0.5, label="const-velocity straight")
    ax[2].set_title(f"{args.window:.0f}s open-loop FDE (m)"); ax[2].legend()
    fig.tight_layout(); fig.savefig(args.out / f"kinematics_fit{args.tag}.png", dpi=130)
    print("\n".join(md))


if __name__ == "__main__":
    main()
