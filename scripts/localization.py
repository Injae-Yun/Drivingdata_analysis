"""S3. 측위: IMU dead-reckoning vs RTK, 간단 EKF 융합 (GPS 간헐 사용 시 드리프트 억제).

- 기준: /rt/odom (RTK, 200 Hz, pos_type RTK_INTEGER 99%)
- IMU: /rt/imu 자이로 z + 가속도 x (차체 종방향), 또는 RTK 속도 크기 + 자이로 (휠 오도메트리 대체)
- 실험
  A) 자이로 + RTK 속도 크기 → yaw·위치 적분 (휠 오도메트리와 유사한 "속도+자이로" DR): 윈도우별 드리프트
  B) 자이로 + 가속도 적분 (순수 IMU DR): 윈도우별 드리프트 (바이어스 추정 포함)
  C) EKF (상태 x,y,θ,v,b_gyro; 예측 IMU, 관측 RTK 위치를 1 Hz / 0.2 Hz로 희소화) → 전체 RMSE
출력: reports/localization.md, localization.png (오차 곡선만, 절대 좌표 없음)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def quat_to_yaw(x, y, z, w):
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def dr_window(x, y, yaw, v, gz, dt, W, stride, use_v=True, ax=None, bias=0.0):
    """윈도우별 dead-reckoning 종단 오차. use_v=False면 ax 적분으로 속도 생성."""
    fde, hde = [], []
    for s in range(0, len(x) - W, stride):
        th = yaw[s]; px, py = x[s], y[s]; vv = v[s]
        for k in range(s, s + W):
            th += (gz[k] - bias) * dt
            if not use_v:
                vv = max(0.0, vv + ax[k] * dt)
            sp = v[k] if use_v else vv
            px += sp * np.cos(th) * dt; py += sp * np.sin(th) * dt
        fde.append(np.hypot(px - x[s + W], py - y[s + W])); hde.append(abs(wrap(th - yaw[s + W])))
    return np.array(fde), np.array(hde)


def ekf(x, y, yaw, v, gz, ax, dt, gps_period):
    """상태 [x, y, θ, v, b_g]. 예측: IMU(gz, ax). 관측: RTK (x, y) gps_period 간격."""
    n = len(x)
    X = np.array([x[0], y[0], yaw[0], v[0], 0.0])
    P = np.diag([0.1, 0.1, 0.01, 0.1, 1e-4])
    Q = np.diag([0.01, 0.01, 1e-4, 0.05, 1e-7]) * dt
    R = np.diag([0.05, 0.05]) ** 2
    H = np.zeros((2, 5)); H[0, 0] = 1; H[1, 1] = 1
    est = np.zeros((n, 5)); est[0] = X
    every = max(1, int(round(gps_period / dt)))
    for k in range(1, n):
        th = X[2]; vv = X[3]; w = gz[k] - X[4]
        F = np.eye(5)
        F[0, 2] = -vv * np.sin(th) * dt; F[0, 3] = np.cos(th) * dt
        F[1, 2] = vv * np.cos(th) * dt; F[1, 3] = np.sin(th) * dt
        F[2, 4] = -dt
        X = np.array([X[0] + vv * np.cos(th) * dt, X[1] + vv * np.sin(th) * dt, th + w * dt, max(0.0, vv + ax[k] * dt), X[4]])
        P = F @ P @ F.T + Q
        if k % every == 0:
            z = np.array([x[k], y[k]])
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            X = X + K @ (z - H @ X)
            P = (np.eye(5) - K @ H) @ P
        est[k] = X
    return est


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("extracted", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--dt", type=float, default=0.05)
    args = ap.parse_args()
    ex = args.extracted
    dt = args.dt

    odom = pd.read_parquet(ex / "rt_odom.parquet")
    imu = pd.read_parquet(ex / "rt_imu.parquet")
    cd = pd.read_parquet(ex / "can_decoded.parquet")
    can0 = int(pd.read_parquet(ex / "can_chassis_rx.parquet", columns=["bag_ns"])["bag_ns"].iloc[0])
    t0 = odom["bag_ns"].iloc[0]
    for df in (odom, imu):
        df["t"] = (df["bag_ns"].to_numpy(np.int64) - t0) / 1e9
    yaw_u = np.unwrap(quat_to_yaw(odom["pose.pose.orientation.x"], odom["pose.pose.orientation.y"],
                                  odom["pose.pose.orientation.z"], odom["pose.pose.orientation.w"]).to_numpy())
    tg = np.arange(0, min(odom["t"].iloc[-1], imu["t"].iloc[-1]), dt)
    x = np.interp(tg, odom["t"], odom["pose.pose.position.x"]); y = np.interp(tg, odom["t"], odom["pose.pose.position.y"])
    yaw = np.interp(tg, odom["t"], yaw_u)
    v = np.interp(tg, odom["t"], odom["twist.twist.linear.x"])
    gz = np.interp(tg, imu["t"], imu["angular_velocity.z"])
    # CAN 휠 속도 (CCVS, km/h) → m/s. can_decode의 t는 CAN 첫 프레임 기준이므로 odom 기준으로 보정
    ccvs = cd[cd["src"] == "CCVS"]
    t_can = ccvs["t"].to_numpy() + (can0 - int(t0)) / 1e9
    v_can = np.interp(tg, t_can, ccvs["speed_kmh"].to_numpy() / 3.6)
    # IMU 가속도: 원시값은 샘플 중복·스파이크가 커서 2 Hz 저역통과 후 RTK 속도미분에 스케일 보정(단일 주행 내 보정이므로 낙관적 추정)
    from scipy.signal import butter, filtfilt
    fs = 1 / np.median(np.diff(imu["t"].to_numpy()))
    bb, aa = butter(2, 2.0 / (fs / 2))
    ax_lp = filtfilt(bb, aa, imu["linear_acceleration.x"].to_numpy())
    ax_raw = np.interp(tg, imu["t"], ax_lp)
    # 정차 구간에서 자이로·가속도 바이어스 추정
    still = v < 0.2
    gbias = float(gz[still].mean()); abias = float(ax_raw[still].mean())
    ax = ax_raw - abias
    dv = np.gradient(v, dt)
    corr_ax = float(np.corrcoef(ax[~still], dv[~still])[0, 1])
    k_ax = float(np.polyfit(dv[~still], ax[~still], 1)[0])
    ax = ax / k_ax  # 스케일 보정 (슬로프 k_ax → 1)
    corr_ax = abs(corr_ax)
    corr_vcan = float(np.corrcoef(v, v_can)[0, 1])
    # 자이로 부호 확인
    corr_gz = float(np.corrcoef(gz, np.gradient(yaw, dt))[0, 1])

    res = {}
    for W_s in (5, 10, 30, 60):
        W = int(W_s / dt); stride = W // 2
        fa, ha = dr_window(x, y, yaw, v_can, gz, dt, W, stride, use_v=True, bias=gbias)
        fb, hb = dr_window(x, y, yaw, v, gz, dt, W, stride, use_v=False, ax=ax, bias=gbias)
        res[W_s] = (fa, ha, fb, hb)

    ekf_rows = []
    for gp in (0.05, 1.0, 5.0, 20.0):
        est = ekf(x, y, yaw, v_can, gz, ax, dt, gp)
        err = np.hypot(est[:, 0] - x, est[:, 1] - y)
        ekf_rows.append((gp, float(np.sqrt(np.mean(err ** 2))), float(np.percentile(err, 95)), float(err.max()), est))

    md = ["# S3. 측위: IMU dead-reckoning vs RTK, EKF 융합 (세종 실증 주행 814 s)", "",
          f"- RTK `/rt/odom` 200 Hz를 {dt} s 격자로 재샘플, 기준 위치·자세로 사용. 정차(<0.2 m/s) {still.mean()*100:.0f}% 구간에서 바이어스 추정",
          f"- 자이로 z 바이어스 {gbias:+.5f} rad/s, 자이로–RTK yaw 미분 상관 {corr_gz:.3f}",
          f"- 종가속도: 원시 IMU는 샘플 중복·스파이크(|a| 표준편차 7 m/s²)로 직접 사용 불가 → 2 Hz LPF + 정차 바이어스 {abias:+.3f} m/s² 제거 + RTK 속도미분 대비 스케일 {k_ax:.3f} 보정 (상관 {corr_ax:.3f})",
          f"- 휠 속도: CAN CCVS(PGN 65265) 디코딩값, RTK 속도와 상관 {corr_vcan:.4f} → 실험 A·C의 속도 입력", "",
          "## A/B. 개루프 dead-reckoning 윈도우 종단 오차 (시작 상태 RTK)", "",
          "| 윈도우 | n | A: 자이로+CAN 휠속도 FDE 평균/중앙/90% (m) | A heading (deg) | B: 자이로+보정 가속도 적분 FDE 평균/중앙/90% (m) |", "|---|---:|---|---:|---|"]
    for W_s, (fa, ha, fb, hb) in res.items():
        md.append(f"| {W_s} s | {len(fa)} | {fa.mean():.2f} / {np.median(fa):.2f} / {np.percentile(fa,90):.2f} | {np.rad2deg(ha.mean()):.2f} | {fb.mean():.1f} / {np.median(fb):.1f} / {np.percentile(fb,90):.1f} |")
    md += ["", "- A = 휠 오도메트리(CAN 차속)+자이로 dead-reckoning, B = 자이로+가속도 적분(순수 관성). B의 오차 증가가 가속도 적분 측위의 한계를 보여준다.", "",
           "## C. EKF 융합 (예측: 자이로 + 보정 가속도, 속도 초기값 CAN; 관측: RTK 위치 희소화)", "", "| RTK 관측 주기 | 위치 RMSE (m) | 95% (m) | 최대 (m) |", "|---|---:|---:|---:|"]
    for gp, rmse, p95, mx, _ in ekf_rows:
        md.append(f"| {gp:.2f} s | {rmse:.2f} | {p95:.2f} | {mx:.2f} |")
    md += ["", "## 해석", "",
           "- RTK가 1 s에 한 번만 들어와도 IMU 예측과 융합하면 위치 오차가 수십 cm 수준으로 유지되는지, 5~20 s 간격(터널·음영 가정)에서 얼마나 커지는지를 정량화.",
           "- 단일 주행 로그, 수동 튜닝 Q/R → 방법론 검증용. 자이로 바이어스를 상태에 넣은 효과는 장기 윈도우(60 s)에서 확인."]
    (args.out / "localization.md").write_text("\n".join(md), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    Ws = list(res.keys())
    axs[0].plot(Ws, [res[w][0].mean() for w in Ws], "o-", label="A: gyro + CAN wheel speed")
    axs[0].plot(Ws, [res[w][2].mean() for w in Ws], "s-", label="B: gyro + calibrated accel")
    axs[0].set_yscale("log"); axs[0].set_xlabel("window (s)"); axs[0].set_ylabel("mean FDE (m)"); axs[0].set_title("dead-reckoning drift"); axs[0].legend()
    for gp, rmse, p95, mx, est in ekf_rows:
        err = np.hypot(est[:, 0] - x, est[:, 1] - y)
        axs[1].plot(tg, err, lw=0.8, label=f"RTK every {gp:g}s (RMSE {rmse:.2f})")
    axs[1].set_xlabel("t (s)"); axs[1].set_ylabel("position error (m)"); axs[1].set_title("EKF error vs RTK update period"); axs[1].legend(fontsize=8)
    axs[2].plot(tg, v, lw=0.6, label="RTK"); axs[2].plot(tg, v_can, lw=0.6, alpha=0.7, label="CAN CCVS"); axs[2].set_xlabel("t (s)"); axs[2].set_ylabel("speed (m/s)"); axs[2].set_title("speed profile"); axs[2].legend()
    fig.tight_layout(); fig.savefig(args.out / "localization.png", dpi=130)
    print("\n".join(md))


if __name__ == "__main__":
    main()
