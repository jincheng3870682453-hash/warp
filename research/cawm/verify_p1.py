"""
verify_p1.py — 纯 numpy 数值验证 CAWM 理论第一步（P1）。
不需要 GPU / PyTorch。

验证内容：
1. 无协方差约束的线性 JEPA：E 会坍塌到 0，loss 趋近 0。
2. 加 E Σx E^T = I 后：rank(E)=d；闭式损失与公式 (★) 一致；d=n 时所有正交白化 W 损失相同。
3. 约束优化（Stiefel 流形上的投影梯度 + QR 回缩）保持满秩且降低损失。
"""
import numpy as np

rng = np.random.default_rng(20261215)


def rand_spd(n, scale=1.0):
    M = rng.normal(size=(n, n))
    return (M @ M.T / n + 0.1 * np.eye(n)) * scale


def sqrtm_spd(S):
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(w)) @ V.T


def invsqrtm_spd(S):
    w, V = np.linalg.eigh(S)
    return (V / np.sqrt(w)) @ V.T


def direct_loss(E, P, Q, Sx, Sa, Se, A, B):
    """E[|| P E x + Q a - E(Ax + Ba + eps) ||^2] (x, a 独立、零均值)。"""
    D1 = P @ E - E @ A
    D2 = Q - E @ B
    return np.trace(D1 @ Sx @ D1.T) + np.trace(D2 @ Sa @ D2.T) + np.trace(E @ Se @ E.T)


def closed_form_constrained(E, Sx, Se, A):
    """固定满足 E Sx E^T = I 的 E 时，P*=E A Sx E^T, Q*=E B 下的最小损失。"""
    P = E @ A @ Sx @ E.T
    D = P @ E - E @ A
    return np.trace(D @ Sx @ D.T) + np.trace(E @ Se @ E.T)


def formula_star(W, St, At):
    """(★): tr(W St W^T) + || W At (I - W^T W) ||_F^2"""
    M = W @ At @ (np.eye(At.shape[0]) - W.T @ W)
    return np.trace(W @ St @ W.T) + np.sum(M * M)


def grad_star(W, St, At):
    """(★) 对 W 的欧氏梯度。"""
    n = At.shape[0]
    C = W @ At @ W.T
    return (2 * W @ St + 2 * W @ At @ At.T
            - 2 * (C @ W @ At.T + C.T @ W @ At))


def riemannian_grad(G, W):
    S = (W @ G.T + G @ W.T) / 2.0
    return G - S @ W


def retract(W):
    Q, _ = np.linalg.qr(W.T)
    return Q.T


def main():
    n, m, d = 4, 2, 3
    Sx = rand_spd(n, 2.0)
    Sa = rand_spd(m, 1.0)
    Se = rand_spd(n, 0.05)
    A = 0.6 * rng.normal(size=(n, n))
    B = rng.normal(size=(n, m))

    Sx_half = sqrtm_spd(Sx)
    Sx_ih = invsqrtm_spd(Sx)
    At = Sx_ih @ A @ Sx_half
    St = Sx_ih @ Se @ Sx_ih

    # ---------- 1. unconstrained collapse ----------
    E = rng.normal(size=(d, n)) * 0.3
    P = rng.normal(size=(d, d)) * 0.3
    Q = rng.normal(size=(d, m)) * 0.3
    lr = 0.06
    for step in range(30000):
        D1 = P @ E - E @ A
        D2 = Q - E @ B
        # gradients of direct_loss w.r.t. E, P, Q
        gP = 2 * D1 @ Sx @ E.T
        gQ = 2 * D2 @ Sa
        # dL1/dE = 2 P^T D1 Sx - 2 D1 Sx A^T ; dL2/dE = -2 D2 Sa B^T ; dL3/dE = 2 E Se
        gE = (2 * P.T @ D1 @ Sx - 2 * D1 @ Sx @ A.T
              - 2 * D2 @ Sa @ B.T + 2 * E @ Se)

        # Verify gradient numerically once
        if step == 0:
            eps = 1e-6
            for name, G in [("E", gE), ("P", gP), ("Q", gQ)]:
                idx = tuple(0 for _ in G.shape)
                if name == "E":
                    Ep = E.copy(); Ep[idx] += eps
                    num = (direct_loss(Ep, P, Q, Sx, Sa, Se, A, B) - direct_loss(E, P, Q, Sx, Sa, Se, A, B)) / eps
                elif name == "P":
                    Pp = P.copy(); Pp[idx] += eps
                    num = (direct_loss(E, Pp, Q, Sx, Sa, Se, A, B) - direct_loss(E, P, Q, Sx, Sa, Se, A, B)) / eps
                else:
                    Qp = Q.copy(); Qp[idx] += eps
                    num = (direct_loss(E, P, Qp, Sx, Sa, Se, A, B) - direct_loss(E, P, Q, Sx, Sa, Se, A, B)) / eps
                ana = G[idx]
                print(f"gradcheck {name}[0]: analytic={ana:.6e} numeric={num:.6e} diff={abs(ana-num):.2e}")
        E -= lr * gE
        P -= lr * gP
        Q -= lr * gQ
    L_un = direct_loss(E, P, Q, Sx, Sa, Se, A, B)
    print(f"[1] unconstrained after 30000 steps: loss={L_un:.3e}, ||E||_F={np.linalg.norm(E):.3e}, ||Q||={np.linalg.norm(Q):.3e}")
    print("    (loss -> 0 and ||E|| -> 0 indicates collapse)")

    # ---------- 2. formula check + d=n invariance ----------
    max_diff = 0.0
    for _ in range(20):
        W = retract(rng.normal(size=(d, n)))
        E = W @ Sx_ih
        assert np.allclose(E @ Sx @ E.T, np.eye(d), atol=1e-9)
        lhs = closed_form_constrained(E, Sx, Se, A)
        rhs = formula_star(W, St, At)
        max_diff = max(max_diff, abs(lhs - rhs))
    print(f"[2] closed-form loss vs formula (★): max |diff| = {max_diff:.3e}")

    for dd in [n]:
        vals = []
        for _ in range(20):
            W = retract(rng.normal(size=(dd, n)))
            E = W @ Sx_ih
            vals.append(closed_form_constrained(E, Sx, Se, A))
        print(f"[3] d=n={dd}: 20 random whitened encoders loss mean={np.mean(vals):.9f} std={np.std(vals):.3e} (expect 0 std, = tr(St)={np.trace(St):.9f})")

    # ---------- 3. constrained optimization keeps rank and reduces loss ----------
    W = retract(rng.normal(size=(d, n)))
    W0 = W.copy()
    L0 = formula_star(W, St, At)
    eta = 0.02
    for step in range(8000):
        G = grad_star(W, St, At)
        Gr = riemannian_grad(G, W)
        W = retract(W - eta * Gr)
    L1 = formula_star(W, St, At)
    E = W @ Sx_ih
    print(f"[4] constrained opt d={d}: loss {L0:.6f} -> {L1:.6f}; singular values of W = {np.linalg.svd(W, compute_uv=False)}")
    print(f"    rank(E)={np.linalg.matrix_rank(E)} (d={d}), ||E Sx E^T - I||_max={np.max(np.abs(E @ Sx @ E.T - np.eye(d))):.2e}")

    # multi-start compare to random feasible average
    losses = []
    for _ in range(30):
        W = retract(rng.normal(size=(d, n)))
        for step in range(3000):
            W = retract(W - 0.02 * riemannian_grad(grad_star(W, St, At), W))
        losses.append(formula_star(W, St, At))
    print(f"    multi-start(30) best={min(losses):.6f}, median={np.median(losses):.6f}, worst={max(losses):.6f}")


if __name__ == "__main__":
    main()
