"""HW5(2023) §1 Analysis 문항 1·2 검산."""
from collections.abc import Callable

import numpy as np


def bonus_kl(pi: np.ndarray, pi_beta: np.ndarray) -> np.ndarray:
    """문항 1: b(s,a) = log π_β(a|s) − log π(a|s)."""
    return np.log(pi_beta) - np.log(pi)


def bonus_f(pi: np.ndarray, pi_beta: np.ndarray,
            f: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """문항 2: b(s,a) = −(π_β/π)·f(π/π_β)."""
    return -(pi_beta / pi) * f(pi / pi_beta)


def f_xlogx(x):
    return x * np.log(x)


def f_tvd(x):
    return 0.5 * np.abs(x - 1)


def kl_direct(pi, pi_beta):
    return np.sum(pi * np.log(pi / pi_beta))


def tvd_direct(pi, pi_beta):
    return 0.5 * np.sum(np.abs(pi - pi_beta))


if __name__ == "__main__":
    PI = np.array([0.5, 0.5])
    PI_beta = np.array([0.9, 0.1])

    b1 = bonus_kl(PI, PI_beta)
    b2_kl = bonus_f(PI, PI_beta, f_xlogx)
    b2_tvd = bonus_f(PI, PI_beta, f_tvd)
    b_wrong = -f_tvd(PI / PI_beta)  # 흔한 틀린 답: importance weight를 뺌

    checks = [
        ("문항 1 (KL)", b1, -kl_direct(PI, PI_beta)),
        ("문항 2 (f = x log x)", b2_kl, -kl_direct(PI, PI_beta)),
        ("문항 2 (f = TVD)", b2_tvd, -tvd_direct(PI, PI_beta)),
        ("틀린 예 (TVD, 가중치 없음)", b_wrong, -tvd_direct(PI, PI_beta)),
    ]
    for name, b, target in checks:
        got = np.sum(PI * b)
        mark = "OK" if np.isclose(got, target) else "다름"
        print(f"{name:28s} b = {np.round(b, 4)}  E_pi[b] = {got:.4f}  −D = {target:.4f}  {mark}")

    print("문항 2(f = x log x)의 b가 문항 1의 b와 행동별로 같다:", np.allclose(b2_kl, b1))
    print("π = π_β이면 b = 0 (KL, TVD):",
          np.allclose(bonus_kl(PI_beta, PI_beta), 0),
          np.allclose(bonus_f(PI_beta, PI_beta, f_tvd), 0))

    print("\nπ_β = (1 − e, e)일 때 행동 a₂의 보너스")
    for e in [1e-1, 1e-2, 1e-4]:
        pb = np.array([1 - e, e])
        print(f"  e = {e:<6g}  KL {bonus_kl(PI, pb)[1]:7.2f}   TVD {bonus_f(PI, pb, f_tvd)[1]:7.2f}")
