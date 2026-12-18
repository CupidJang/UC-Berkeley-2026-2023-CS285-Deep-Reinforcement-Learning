"""§1 Analysis의 부등식을 작은 이산 MDP에서 숫자로 확인한다.

    .venv/bin/python homework/hw1_2023_imitation_learning_bc_dagger/scripts/analysis_bound_check.py
"""
import numpy as np


def check_random(trials: int = 2000, S: int = 6, nA: int = 3, T: int = 8, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        P = rng.dirichlet(np.ones(S) * 0.3, size=(S, nA))   # P[s, a] = 다음 상태 분포
        mu = rng.dirichlet(np.ones(S))                      # 시작 분포
        pistar = rng.integers(nA, size=S)                   # 결정적 전문가
        pith = rng.dirichlet(np.ones(nA) * 0.5, size=S)     # 학습 정책 π_θ(a|s)
        r = rng.uniform(-1, 1, size=S)                      # |r| ≤ R_max = 1
        m = 1 - pith[np.arange(S), pistar]
        P_star = P[np.arange(S), pistar]                    # 전문가의 전이 행렬
        P_th = np.einsum("sa,sab->sb", pith, P)             # 학습 정책의 전이 행렬
        p_star, p_th, A = mu.copy(), mu.copy(), mu.copy()
        eps, tvs, J_star, J_th = [], [], 0.0, 0.0
        for t in range(1, T + 1):
            eps.append(p_star @ m)
            q = 1 - A.sum()
            assert np.all(A <= p_star + 1e-12) and np.all(A <= p_th + 1e-12)   # 공유 덩어리
            assert q <= sum(eps[:-1]) + 1e-12                                 # q_t ≤ Σ_{k<t} ε_k
            tvs.append(np.abs(p_th - p_star).sum())
            assert tvs[-1] <= 2 * q + 1e-12                                   # Σ|차이| ≤ 2 q_t
            J_star, J_th = J_star + p_star @ r, J_th + p_th @ r
            p_star, p_th, A = p_star @ P_star, p_th @ P_th, (A * (1 - m)) @ P_star
        e = np.mean(eps)
        assert max(tvs) <= 2 * T * e + 1e-12                                  # 1번: ≤ 2Tε
        assert abs(J_star - J_th) <= 2 * T * T * e + 1e-12                    # 2(b): ≤ 2T²ε R_max
    print(f"무작위 MDP {trials}개: 1번·2(b) 부등식과 중간 단계 모두 성립")


def tight_example(T: int = 50, eps: float = 0.01, R: float = 1.0) -> None:
    """2(b) 상한의 차수가 줄지 않는 예. 상태 G_1→…→G_T(보상 +R)와 흡수 상태 X(보상 −R).
    학습 정책은 G_1에서만 확률 Tε로 틀려 X로 빠지고, 나머지에서는 안 틀린다 → ε_1 = Tε, 시간 평균 = ε."""
    assert T * eps <= 1
    J_star = T * R
    J_th = R + (T - 1) * ((1 - T * eps) * R + T * eps * (-R))
    gap, bound = J_star - J_th, 2 * T * T * eps * R
    print(f"꽉 찬 예 (T={T}, ε={eps}): J(π*) − J(πθ) = {gap:.3f}, 상한 2T²εR = {bound:.3f}, 비 = {gap / bound:.3f} = (T−1)/T")


if __name__ == "__main__":
    check_random()
    tight_example()
