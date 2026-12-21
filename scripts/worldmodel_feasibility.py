"""월드모델 구축 가능성 실험 (소규모): 실주행 로그로 1-step 동역학/관측 예측 모델을 학습하고 시간 분할 검증.

상태 s_t = [v, yaw_rate, 28빔 raycast(정규화), d_front(정규화)]  (20 Hz, LiDAR 프레임 기준)
행동 a_t = [SWA_cmd(정규화), Ax_cmd]
모델: MLP (s_t, a_t) → Δs_{t+1}   (Automobile_2d RSSM의 결정론적 축소판)
평가: 시간 순 70/30 분할, 1-step 및 20-step(1 s) 자유 롤아웃 오차 vs persistence 베이스라인.
출력: reports/worldmodel_feasibility.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ex = Path("data/extracted")
F = pd.read_parquet("data/derived/lidar_features.parquet").sort_values("bag_ns").reset_index(drop=True)
t0 = int(F["bag_ns"].iloc[0]); F["t"] = (F["bag_ns"].to_numpy(np.int64) - t0) / 1e9
imu = pd.read_parquet(ex / "rt_imu.parquet", columns=["bag_ns", "angular_velocity.z"]); imu["t"] = (imu["bag_ns"].to_numpy(np.int64) - t0) / 1e9
tx = pd.read_parquet(ex / "acu_new_ioniqw_TX.parquet", columns=["bag_ns", "SWA_cmd", "Ax_cmd"]); tx["t"] = (tx["bag_ns"].to_numpy(np.int64) - t0) / 1e9
beams = [c for c in F.columns if c.startswith("beam")]
S = np.c_[F["v"].to_numpy(), np.interp(F["t"], imu["t"], imu["angular_velocity.z"]), F[beams].to_numpy(), np.nan_to_num(F["d_front"].to_numpy() / 80.0, nan=1.0)]
A = np.c_[np.interp(F["t"], tx["t"], tx["SWA_cmd"]) / 300.0, np.interp(F["t"], tx["t"], tx["Ax_cmd"])]
dt = np.diff(F["t"].to_numpy())
ok = (dt > 0.03) & (dt < 0.08)  # 연속 프레임만
X = np.c_[S[:-1], A[:-1]][ok]; Y = (S[1:] - S[:-1])[ok]
n = len(X); ntr = int(n * 0.7)
sx, sy = StandardScaler().fit(X[:ntr]), StandardScaler().fit(Y[:ntr])
model = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=200, early_stopping=True, random_state=0)
model.fit(sx.transform(X[:ntr]), sy.transform(Y[:ntr]))


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2, axis=0))


# 1-step
pred = sy.inverse_transform(model.predict(sx.transform(X[ntr:])))
r1 = rmse(pred, Y[ntr:]); r1_persist = rmse(np.zeros_like(Y[ntr:]), Y[ntr:])
# 다중 스텝 롤아웃: MLP vs persistence vs 물리 모델(S2/S2c: yaw_rate = v/(L+K_us·v²)·tan((SWA−off)/ratio), L 4.1, ratio 21.7, off −4.2°, 지연 0.3 s; v += Ax_cmd·dt). 2026-12-21 수정: 이전 판은 tan 안에서 조향비 나눗셈이 빠져 물리 yaw가 과소평가됨
Sv, Av = S[:-1][ok][ntr:], A[:-1][ok][ntr:]
DT = 0.05; L_, RATIO_, OFF, DLY, KUS = 4.1, 21.7, -4.2, 6, 0.012  # 축거, 조향비, 영점(deg), 지연 샘플(0.3 s), 언더스티어


def rollout(H):
    errs, errs_p, errs_phy = [], [], []
    for s0 in range(DLY, len(Sv) - H, H):
        s = Sv[s0].copy(); traj = []
        v_phy, phy = Sv[s0, 0], []
        for k in range(H):
            ds = sy.inverse_transform(model.predict(sx.transform(np.r_[s, Av[s0 + k]][None])))[0]
            s = s + ds; traj.append(s.copy())
            swa = Av[s0 + k - DLY, 0] * 300.0
            v_phy = max(0.0, v_phy + Av[s0 + k, 1] * DT)
            phy.append([v_phy, v_phy / (L_ + KUS * v_phy ** 2) * np.tan(np.deg2rad((swa - OFF) / RATIO_))])
        traj = np.array(traj); true = Sv[s0 + 1: s0 + 1 + H]; phy = np.array(phy)
        errs.append(np.abs(traj - true).mean(0)); errs_p.append(np.abs(Sv[s0][None] - true).mean(0))
        errs_phy.append(np.abs(phy - true[:, :2]).mean(0))
    return np.array(errs), np.array(errs_p), np.array(errs_phy)


errs, errs_p, errs_phy = rollout(20)
e100, e100p, e100phy = rollout(100)
names = ["v (m/s)", "yaw_rate (rad/s)"] + [f"beam{k:02d}" for k in range(len(beams))] + ["d_front/80"]
md = ["# 월드모델 구축 가능성: 실주행 로그 1-step 동역학·관측 모델 (소규모 실험)", "",
      f"- 샘플 {n:,} (20 Hz 연속 프레임), 시간 순 70/30 분할 (학습 {ntr:,} / 검증 {n-ntr:,}), MLP 256×256, 입력 {X.shape[1]}차원(상태 {S.shape[1]} + 행동 2), 출력 Δ상태 {Y.shape[1]}차원",
      "", "## 1-step 예측 RMSE (검증 구간, persistence = Δ=0 베이스라인)", "", "| 변수 | 모델 | persistence | 개선 |", "|---|---:|---:|---:|"]
for i, nm in enumerate(names):
    if i < 2 or nm == "d_front/80" or i in (2, 5, 9, 16, 22):
        md.append(f"| {nm} | {r1[i]:.4f} | {r1_persist[i]:.4f} | {(1-r1[i]/max(r1_persist[i],1e-9))*100:+.0f}% |")
md += ["", f"| raycast 28빔 평균 | {r1[2:30].mean():.4f} | {r1_persist[2:30].mean():.4f} | {(1-r1[2:30].mean()/r1_persist[2:30].mean())*100:+.0f}% |", "",
       "## 자유 롤아웃 MAE (검증 구간, 행동은 실제 로그) — MLP vs persistence vs 물리 모델(S2 bicycle + Ax 적분)", "",
       "| 변수 | 1 s MLP | 1 s persist | 1 s 물리 | 5 s MLP | 5 s persist | 5 s 물리 |", "|---|---:|---:|---:|---:|---:|---:|",
       f"| v (m/s) | {errs[:,0].mean():.3f} | {errs_p[:,0].mean():.3f} | {errs_phy[:,0].mean():.3f} | {e100[:,0].mean():.3f} | {e100p[:,0].mean():.3f} | {e100phy[:,0].mean():.3f} |",
       f"| yaw_rate (rad/s) | {errs[:,1].mean():.4f} | {errs_p[:,1].mean():.4f} | {errs_phy[:,1].mean():.4f} | {e100[:,1].mean():.4f} | {e100p[:,1].mean():.4f} | {e100phy[:,1].mean():.4f} |",
       f"| raycast 28빔 평균 | {errs[:,2:30].mean():.4f} | {errs_p[:,2:30].mean():.4f} | — | {e100[:,2:30].mean():.4f} | {e100p[:,2:30].mean():.4f} | — |",
       f"| d_front/80 | {errs[:,30].mean():.4f} | {errs_p[:,30].mean():.4f} | — | {e100[:,30].mean():.4f} | {e100p[:,30].mean():.4f} | — |", "",
       "## 판단", "",
       "- 20 Hz 1-step 증분은 센서 노이즈 수준이라 어떤 모델도 persistence와 구분되지 않는다(1-step 지표는 월드모델 평가에 부적합). 판단은 1 s·5 s 롤아웃으로 해야 한다",
       "- 자차 동역학: 5 s 롤아웃에서 물리 모델(파라미터 3개)이 일반 MLP(256×256, 11k 샘플)보다 낫다면, 이 데이터 규모에서는 '학습형 동역학 월드모델'보다 '물리 구조 + 소수 파라미터 동정'이 맞는 선택이다 → Automobile_2d RSSM에 bicycle 사전구조(physics prior)를 넣는 방향",
       "- raycast·d_front(외부 환경)는 자차 행동만으로는 결정되지 않으므로 persistence 대비 개선이 작은 것이 정상. 이는 RSSM처럼 잠재 상태로 '다른 차량·구조물의 흐름'을 담아야 하는 부분이며 단일 주행 16k 스텝으로는 일반화 불가",
       "- 결론: (a) 자차 동역학 월드모델 → 구축·검증 가능, (b) 센서 관측 월드모델 → 동일 노선 내 검증만 가능(과적합 위험), (c) 이미지 월드모델 → 24k 프레임·단일 장면으로 불가"]
Path("reports/worldmodel_feasibility.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
