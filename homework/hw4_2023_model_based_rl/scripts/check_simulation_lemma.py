"""Analysis 2.1 수치 확인: 무작위 표 형식 MDP와 세기 모델에서 두 simulation lemma가 등식으로 성립하는지 본다.

실행: .venv/bin/python homework/hw4_2023_model_based_rl/scripts/check_simulation_lemma.py
"""
import numpy as np


def policy_matrix(pi: np.ndarray) -> np.ndarray:
    """π(a|s) 표 (|S|, |A|) → Π (|S|, |S||A|). 행 s는 자기 상태의 |A|칸에만 π(·|s)가 있다."""
    num_states, num_actions = pi.shape
    Pi = np.zeros((num_states, num_states * num_actions))
    for s in range(num_states):
        Pi[s, s * num_actions:(s + 1) * num_actions] = pi[s]
    return Pi


def check(num_states: int, num_actions: int, gamma: float, n_samples: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(num_states), size=num_states * num_actions)  # 참 동역학 (|S||A|, |S|)
    # 세기 모델: (s, a)마다 N번 샘플해 count / N [HW4-2023 p.2]
    P_hat = np.array([np.bincount(rng.choice(num_states, n_samples, p=row), minlength=num_states) / n_samples
                      for row in P])
    r = rng.uniform(0.0, 1.0, num_states * num_actions)  # 보상 ∈ [0, 1]
    Pi = policy_matrix(rng.dirichlet(np.ones(num_actions), size=num_states))
    eye = np.eye(num_states * num_actions)

    Q = np.linalg.solve(eye - gamma * P @ Pi, r)          # 참 MDP:  Q^π = (I − γP^π)^-1 r
    Q_hat = np.linalg.solve(eye - gamma * P_hat @ Pi, r)  # 모델 MDP: Q̂^π = (I − γP̂^π)^-1 r
    V, V_hat = Pi @ Q, Pi @ Q_hat

    lecture = gamma * np.linalg.solve(eye - gamma * P_hat @ Pi, (P - P_hat) @ V)
    alternative = gamma * np.linalg.solve(eye - gamma * P @ Pi, (P - P_hat) @ V_hat)
    flipped = gamma * np.linalg.solve(eye - gamma * P @ Pi, (P_hat - P) @ V_hat)
    diff = Q - Q_hat
    return {
        "max|Q - Q_hat|": np.abs(diff).max(),
        "lecture lemma error": np.abs(diff - lecture).max(),
        "alternative lemma error": np.abs(diff - alternative).max(),
        "sign-flipped error": np.abs(diff - flipped).max(),
    }


if __name__ == "__main__":
    for S, A, gamma, N, seed in [(4, 3, 0.9, 5, 1), (10, 4, 0.99, 20, 2), (3, 2, 0.5, 2, 3)]:
        out = check(S, A, gamma, N, seed)
        print(f"|S|={S} |A|={A} γ={gamma} N={N}: " + ", ".join(f"{k} {v:.2e}" for k, v in out.items()))
