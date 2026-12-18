"""MSEPolicy·FlowMatchingPolicy를 1차원 두 봉우리 데이터(같은 관측에서 행동 −1 또는 +1 반반)로 학습해 비교한다.

    bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/toy_bimodal.py
"""
import time

import numpy as np
import torch

from hw1_imitation.model import FlowMatchingPolicy, MSEPolicy

torch.manual_seed(0)
B, steps = 256, 3000
state = torch.zeros(B, 1)  # 관측은 늘 같다


def batch():
    sign = torch.randint(0, 2, (B, 1, 1)).float() * 2 - 1  # −1 또는 +1
    return state, sign  # 청크 길이 1, 행동 1차원


for name, cls in [("MSE", MSEPolicy), ("Flow", FlowMatchingPolicy)]:
    m = cls(state_dim=1, action_dim=1, chunk_size=1, hidden_dims=(64, 64))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    t0 = time.perf_counter()
    for _ in range(steps):
        loss = m.compute_loss(*batch())
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        out = m.sample_actions(torch.zeros(2000, 1), num_steps=10).flatten()
    h = torch.histc(out, bins=8, min=-1.6, max=1.6).int().tolist()
    print(f"{name:4s}: 학습 {time.perf_counter() - t0:.1f}s, 마지막 손실 {loss.item():.3f} | 출력 평균 {out.mean():+.3f}, "
          f"|출력|>0.5 비율 {(out.abs() > 0.5).float().mean():.2f}")
    print("      히스토그램 [-1.6 … +1.6] 8칸:", h)

# ---- flow 모델 추가 점검 (위 반복의 마지막 m이 flow다) ----
with torch.no_grad():
    print("\nFlow, Euler 스텝 수 n만 바꾸기 (출발 잡음 고정):")
    for n in (1, 2, 3, 5, 10, 20):
        torch.manual_seed(123)
        out = m.sample_actions(torch.zeros(2000, 1), num_steps=n).flatten()
        print(f"  n={n:2d}: 평균 {out.mean():+.3f}, 표준편차 {out.std():.3f}, |출력|>0.5 비율 {(out.abs() > 0.5).float().mean():.2f}")
    ls = torch.tensor([m.compute_loss(*batch()).item() for _ in range(400)])
    print(f"Flow 고정 모델 손실, 새 배치 400개: 평균 {ls.mean():.3f}, 표준편차 {ls.std():.3f}")

# 이론상 바닥: (A_τ, τ)가 주어지면 v = (A − A_τ)/(1−τ), E[A | A_τ, τ] = tanh(τ·A_τ/(1−τ)²)
rng = np.random.default_rng(0)
N = 4_000_000
tau, A, A0 = rng.random(N), rng.choice([-1.0, 1.0], N), rng.standard_normal(N)
At = tau * A + (1 - tau) * A0
x = np.abs(tau * At / (1 - tau) ** 2)
var_v = 4 * np.exp(-2 * x) / (1 + np.exp(-2 * x)) ** 2 / (1 - tau) ** 2  # sech² / (1−τ)²
print(f"Flow 이론상 손실 바닥 E[Var(v | A_τ, τ)] ≈ {var_v.mean():.3f} (몬테카를로 {N:,}개)")
