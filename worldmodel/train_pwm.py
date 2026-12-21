"""Physics-informed world model (PWM) on the real drive log — 20-step rollout training, 1 s / 5 s evaluation.

실행: .venv\\Scripts\\python.exe worldmodel\\train_pwm.py --epochs 30
출력: worldmodel/results.md, worldmodel/pwm.pt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DT = 0.05
# S2/S2c 동정값 (명령 기준 지연 0.3 s = 6 샘플)
L, RATIO, OFF, K_US, DELAY = 4.1, 21.7, -4.2, 0.012, 6
NB = 28


def load():
    ex = Path("data/extracted")
    F = pd.read_parquet("data/derived/lidar_features.parquet").sort_values("bag_ns").reset_index(drop=True)
    t0 = int(F["bag_ns"].iloc[0]); F["t"] = (F["bag_ns"].to_numpy(np.int64) - t0) / 1e9
    imu = pd.read_parquet(ex / "rt_imu.parquet", columns=["bag_ns", "angular_velocity.z"]); imu["t"] = (imu["bag_ns"].to_numpy(np.int64) - t0) / 1e9
    tx = pd.read_parquet(ex / "acu_new_ioniqw_TX.parquet", columns=["bag_ns", "SWA_cmd", "Ax_cmd"]); tx["t"] = (tx["bag_ns"].to_numpy(np.int64) - t0) / 1e9
    beams = [f"beam{k:02d}" for k in range(NB)]
    S = np.c_[F["v"].to_numpy(), np.interp(F["t"], imu["t"], imu["angular_velocity.z"]), F[beams].to_numpy(), np.nan_to_num(F["d_front"].to_numpy() / 80.0, nan=1.0)].astype(np.float32)
    A = np.c_[np.interp(F["t"], tx["t"], tx["SWA_cmd"]) / 300.0, np.interp(F["t"], tx["t"], tx["Ax_cmd"])].astype(np.float32)
    # 연속 구간(프레임 간격 정상)만 세그먼트로
    dt = np.diff(F["t"].to_numpy()); brk = np.where((dt < 0.03) | (dt > 0.08))[0]
    return S, A, brk


def physics_step(v, yaw, swa_delayed_norm, ax):
    """v, yaw: (B,), swa_delayed_norm: (B,) [-1,1]*300 deg, ax: (B,)"""
    v2 = torch.clamp(v + ax * DT, min=0.0)
    delta = torch.deg2rad((swa_delayed_norm * 300.0 - OFF) / RATIO)
    leff = L + K_US * v * v
    yaw2 = v / leff * torch.tan(delta)
    return v2, yaw2


class PWM(nn.Module):
    def __init__(self, hid=128, physics=True):
        super().__init__()
        self.physics = physics
        self.gru = nn.GRUCell(NB + 1 + 2 + 2, hid)
        self.dec_env = nn.Sequential(nn.Linear(hid, 128), nn.ReLU(), nn.Linear(128, NB + 1))
        self.res_ego = nn.Sequential(nn.Linear(hid + 4, 64), nn.ReLU(), nn.Linear(64, 2))
        self.hid = hid

    def rollout(self, s0, A_seq, swa_hist, H):
        """s0: (B, 31), A_seq: (B, H, 2), swa_hist: (B, DELAY) 과거 조향 명령(정규화). 반환 (B, H, 31)"""
        B = s0.shape[0]
        h = torch.zeros(B, self.hid, device=s0.device)
        v, yaw, env = s0[:, 0], s0[:, 1], s0[:, 2:]
        hist = list(swa_hist.unbind(1))
        out = []
        for k in range(H):
            a = A_seq[:, k]
            x = torch.cat([env, v[:, None], yaw[:, None], a], 1)
            h = self.gru(x, h)
            env = env + 0.1 * self.dec_env(h)  # 잔차형 환경 갱신
            env = torch.clamp(env, 0.0, 1.0)
            hist.append(a[:, 0]); swa_d = hist[-DELAY - 1]
            if self.physics:
                v_p, yaw_p = physics_step(v, yaw, swa_d, a[:, 1])
                r = self.res_ego(torch.cat([h, v[:, None], yaw[:, None], a], 1))
                v, yaw = v_p + 0.05 * r[:, 0], yaw_p + 0.01 * r[:, 1]
            else:
                r = self.res_ego(torch.cat([h, v[:, None], yaw[:, None], a], 1))
                v, yaw = v + 0.05 * r[:, 0], yaw + 0.01 * r[:, 1]
            out.append(torch.cat([v[:, None], yaw[:, None], env], 1))
        return torch.stack(out, 1)


def make_windows(S, A, brk, H, start, end, stride):
    idx = []
    bad = set(brk.tolist())
    for s0 in range(max(start, DELAY), end - H - 1, stride):
        if any((s0 - DELAY + j) in bad for j in range(H + DELAY + 1)):
            continue
        idx.append(s0)
    idx = np.array(idx)
    X0 = torch.tensor(S[idx]); Aseq = torch.tensor(np.stack([A[i: i + H] for i in idx])); Y = torch.tensor(np.stack([S[i + 1: i + 1 + H] for i in idx]))
    hist = torch.tensor(np.stack([A[i - DELAY: i, 0] for i in idx]))
    return X0, Aseq, hist, Y


def evaluate(model, S, A, brk, ntr, H):
    X0, Aseq, hist, Y = make_windows(S, A, brk, H, ntr, len(S), H)
    with torch.no_grad():
        P = model.rollout(X0, Aseq, hist, H)
    mae = (P - Y).abs().mean((0, 1)).numpy()
    pers = (X0[:, None, :] - Y).abs().mean((0, 1)).numpy()
    # 물리-only (환경 persistence)
    v, yaw = X0[:, 0].clone(), X0[:, 1].clone(); hl = list(hist.unbind(1)); phy = []
    for k in range(H):
        hl.append(Aseq[:, k, 0]); v, yaw = physics_step(v, yaw, hl[-DELAY - 1], Aseq[:, k, 1]); phy.append(torch.stack([v, yaw], 1))
    phy = torch.stack(phy, 1); mae_phy = (phy - Y[:, :, :2]).abs().mean((0, 1)).numpy()
    return mae, pers, mae_phy, len(X0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--H", type=int, default=20); ap.add_argument("--no-physics", action="store_true"); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(0)
    S, A, brk = load(); n = len(S); ntr = int(n * 0.7)
    X0, Aseq, hist, Y = make_windows(S, A, brk, args.H, 0, ntr, 2)
    model = PWM(physics=not args.no_physics); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    w = torch.ones(S.shape[1]); w[0] = 5.0; w[1] = 50.0; w[-1] = 3.0  # 단위 차이 보정
    t0 = time.time(); bs = 256
    for ep in range(args.epochs):
        perm = torch.randperm(len(X0)); tot = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i: i + bs]
            P = model.rollout(X0[b], Aseq[b], hist[b], args.H)
            loss = (((P - Y[b]) ** 2) * w).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item() * len(b)
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"ep {ep} loss {tot/len(X0):.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save(model.state_dict(), f"worldmodel/pwm{args.tag}.pt")
    rows = []
    for H in (20, 100):
        mae, pers, phy, nw = evaluate(model, S, A, brk, ntr, H)
        rows.append((H, nw, mae, pers, phy))
    md = [f"# PWM 결과 (physics={'off' if args.no_physics else 'on'}, H_train={args.H}, epochs={args.epochs})", "",
          f"- 학습 창 {len(X0):,}, 검증 창 1 s {rows[0][1]:,} / 5 s {rows[1][1]:,} (시간 순 70/30)", "",
          "| 변수 | 1 s PWM | 1 s persist | 1 s 물리 | 5 s PWM | 5 s persist | 5 s 물리 |", "|---|---:|---:|---:|---:|---:|---:|"]
    (H1, _, m1, p1, f1), (H5, _, m5, p5, f5) = rows
    md.append(f"| v (m/s) | {m1[0]:.3f} | {p1[0]:.3f} | {f1[0]:.3f} | {m5[0]:.3f} | {p5[0]:.3f} | {f5[0]:.3f} |")
    md.append(f"| yaw_rate (rad/s) | {m1[1]:.4f} | {p1[1]:.4f} | {f1[1]:.4f} | {m5[1]:.4f} | {p5[1]:.4f} | {f5[1]:.4f} |")
    md.append(f"| raycast 28빔 평균 | {m1[2:30].mean():.4f} | {p1[2:30].mean():.4f} | — | {m5[2:30].mean():.4f} | {p5[2:30].mean():.4f} | — |")
    md.append(f"| d_front/80 | {m1[30]:.4f} | {p1[30]:.4f} | — | {m5[30]:.4f} | {p5[30]:.4f} | — |")
    md += ["", "참고(feasibility, 순수 MLP 1-step 체인): 5 s v 0.672 / yaw 0.0231 / raycast 0.4932 / d_front 0.8131"]
    Path(f"worldmodel/results{args.tag}.md").write_text("\n".join(md), encoding="utf-8"); print("\n".join(md))


if __name__ == "__main__":
    main()
