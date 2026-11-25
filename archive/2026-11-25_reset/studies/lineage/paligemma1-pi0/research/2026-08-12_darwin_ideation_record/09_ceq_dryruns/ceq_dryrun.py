"""Core-exact quantization (CEQ) — weight-free dry-run suite.

Eight pure-logic tests on random tensors (float64, seeded, no model, no GPU).
Proves the LOGIC of the scheme; says nothing about real-model value (that is
W1-N4's runtime job). Fail-loud: any assert failure is a defect, full stop.
"""
import numpy as np

rng = np.random.default_rng(0)
REPORT = []


def rep(name, ok, detail):
    REPORT.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    assert ok, name


def quantize(x, bits):
    """Crude symmetric per-tensor round-to-nearest. Deliberately brutal."""
    s = np.max(np.abs(x)) / (2 ** (bits - 1) - 1)
    return np.round(x / s) * s


def orthonormal(n, k, r=rng):
    q, _ = np.linalg.qr(r.standard_normal((n, k)))
    return q


# ---------------------------------------------------------------- T1: routing exactness
def t1():
    n, m, k = 64, 48, 8
    W = rng.standard_normal((m, n))
    U = orthonormal(n, k)
    P = U @ U.T
    A = W @ U
    Wb_amb = W @ (np.eye(n) - P)          # ambient-coordinates bulk (m x n)
    Qb_amb = quantize(Wb_amb, 3)

    C = rng.standard_normal((k, 16))
    X = U @ C                              # pure core content
    y_routed = A @ (U.T @ X) + Qb_amb @ (X - U @ (U.T @ X))
    exact_err = np.max(np.abs(y_routed - W @ X))

    W_naive = A @ U.T + Qb_amb             # naive reconstruction
    leak = np.max(np.abs(W_naive @ U - W @ U))
    rep("T1 routing exactness", exact_err < 1e-10 and leak > 1e-3,
        f"routed err {exact_err:.2e} (exact); naive-reconstruction core leak {leak:.2e} (real)")


# ---------------------------------------------------------------- toy net for T2/T4
def gelu(y):
    return 0.5 * y * (1.0 + np.tanh(0.7978845608028654 * (y + 0.044715 * y ** 3)))


def rmsnorm(x, eps=1e-6):
    return x / np.sqrt(np.mean(x ** 2, axis=0, keepdims=True) + eps)


def toynet(x, layers, Wo, go):
    for (Wr, Ww, g) in layers:
        h = g[:, None] * rmsnorm(x)
        x = x + Ww @ gelu(Wr @ h)
    return Wo @ (go[:, None] * rmsnorm(x))


def toynet_folded(x, layers_f, Wo_f):
    """gamma folded into readers; norm is pure normalization."""
    for (Wr_f, Ww) in layers_f:
        x = x + Ww @ gelu(Wr_f @ rmsnorm(x))
    return Wo_f @ rmsnorm(x)


def make_toy(n=32, hid=48, L=2, r=rng):
    layers = [(r.standard_normal((hid, n)) / np.sqrt(n),
               r.standard_normal((n, hid)) / np.sqrt(hid),
               1.0 + 0.1 * r.standard_normal(n)) for _ in range(L)]
    Wo = r.standard_normal((10, n)) / np.sqrt(n)
    go = 1.0 + 0.1 * r.standard_normal(n)
    return layers, Wo, go


# ---------------------------------------------------------------- T2: rebase preservation
def t2():
    n = 32
    layers, Wo, go = make_toy(n=n)
    X = rng.standard_normal((n, 8))

    ref = toynet(X, layers, Wo, go)

    layers_f = [(Wr * g[None, :], Ww) for (Wr, Ww, g) in layers]
    Wo_f = Wo * go[None, :]
    fold_err = np.max(np.abs(toynet_folded(X, layers_f, Wo_f) - ref))

    R = orthonormal(n, n)                  # full random orthogonal
    layers_r = [(Wr_f @ R.T, R @ Ww) for (Wr_f, Ww) in layers_f]
    rot_err = np.max(np.abs(toynet_folded(R @ X, layers_r, Wo_f @ R.T) - ref))
    rep("T2 gamma-fold + rotation preserve function", fold_err < 1e-10 and rot_err < 1e-9,
        f"fold err {fold_err:.2e}; rotated err {rot_err:.2e}")


# ---------------------------------------------------------------- T3: layout == routing
def t3():
    n, m, k = 64, 48, 8
    W = rng.standard_normal((m, n))
    U = orthonormal(n, k)
    B = np.hstack([U, orthonormal_complement(U)])
    A = W @ U
    Qb = quantize(W @ B[:, k:], 3)         # bulk stored in complement coordinates

    X = rng.standard_normal((n, 16))
    y_routed = A @ (U.T @ X) + Qb @ (B[:, k:].T @ X)
    W_mix = np.hstack([A, Qb])             # rotated block layout
    y_block = W_mix @ (B.T @ X)
    diff = np.max(np.abs(y_routed - y_block))
    core_err = np.max(np.abs(W_mix @ (B.T @ (U @ rng.standard_normal((k, 5)))) -
                             W @ U @ np.zeros((k, 5)))) if False else 0.0
    # core exactness for the block form:
    Ck = rng.standard_normal((k, 5))
    block_core_err = np.max(np.abs(W_mix @ (B.T @ (U @ Ck)) - W @ (U @ Ck)))
    rep("T3 block layout == projector routing", diff < 1e-12 and block_core_err < 1e-10,
        f"routed-vs-block diff {diff:.2e}; block core err {block_core_err:.2e}")


def orthonormal_complement(U):
    n, k = U.shape
    q, _ = np.linalg.qr(np.hstack([U, rng.standard_normal((n, n - k))]))
    return q[:, k:]


# ---------------------------------------------------------------- T4: writers trap (two-part, honest)
def t4():
    n, k = 32, 4                            # core = first k coords (rotated frame)
    layers, Wo, go = make_toy(n=n)
    layers_f = [(Wr * g[None, :], Ww) for (Wr, Ww, g) in layers]
    X = rng.standard_normal((n, 32))

    def run(quant_readers, protect_writer_rows):
        lf = []
        for (Wr_f, Ww) in layers_f:
            Wr_q = Wr_f.copy()
            if quant_readers:
                Wr_q[:, k:] = quantize(Wr_f[:, k:], 4)  # reader bulk columns INT4
            Ww_q = Ww.copy()
            if protect_writer_rows:
                Ww_q[k:, :] = quantize(Ww[k:, :], 4)    # bulk rows only
            else:
                Ww_q = quantize(Ww, 4)                  # rows 0..k quantized too
            lf.append((Wr_q, Ww_q))
        x = X
        for (Wr_f, Ww) in lf:
            x = x + Ww @ gelu(Wr_f @ rmsnorm(x))
        return x[:k, :]                                 # the stream's core lane

    x = X
    for (Wr_f, Ww) in layers_f:
        x = x + Ww @ gelu(Wr_f @ rmsnorm(x))
    core_clean = x[:k, :]

    # T4a — SINGLE layer, clean input: the true guarantee. Protected writer rows
    # -> core lane exact after one layer; unprotected -> first-order injection.
    (Wr1, Ww1) = layers_f[0]
    x1_clean = X + Ww1 @ gelu(Wr1 @ rmsnorm(X))
    Ww1_prot = Ww1.copy(); Ww1_prot[k:, :] = quantize(Ww1[k:, :], 4)
    x1_prot = X + Ww1_prot @ gelu(Wr1 @ rmsnorm(X))
    x1_unprot = X + quantize(Ww1, 4) @ gelu(Wr1 @ rmsnorm(X))
    a_prot = np.linalg.norm(x1_prot[:k] - x1_clean[:k])
    a_unprot = np.linalg.norm(x1_unprot[:k] - x1_clean[:k])
    # T4b — MULTI-layer, realistic: end-to-end lane purity is IMPOSSIBLE under
    # partial quantization (bulk corruption re-enters the lane one layer later
    # through exact readers reading corrupted bulk content). Protection still
    # helps by a measured factor; the per-layer guarantee is what CEQ sells.
    b_unprot = np.linalg.norm(run(True, False) - core_clean)
    b_prot = np.linalg.norm(run(True, True) - core_clean)
    rep("T4 writer-rows: per-layer exact, end-to-end first-order",
        a_prot < 1e-12 and a_unprot > 1e-3 and b_unprot / b_prot > 1.2,
        f"single layer: protected {a_prot:.1e} (EXACT) vs unprotected {a_unprot:.2e}; "
        f"two layers realistic: {b_unprot:.2e} vs {b_prot:.2e} ({b_unprot/b_prot:.2f}x — bulk error "
        f"re-enters the lane via propagation; only the per-layer guarantee is exact)")


# ---------------------------------------------------------------- T5: union construction
def t5():
    n, L = 64, 3
    shared = orthonormal(n, 6)
    privs = [orthonormal_complement(shared)[:, i * 2:(i + 1) * 2] for i in range(L)]
    Us = [np.linalg.qr(np.hstack([shared, p]))[0][:, :8] for p in privs]

    concat = np.hstack(Us)
    u, s, _ = np.linalg.svd(concat, full_matrices=False)
    rank = int(np.sum(s > 1e-10))
    Uu = u[:, :rank]
    worst = max(np.max(np.abs(Ul - Uu @ (Uu.T @ Ul))) for Ul in Us)

    disjoint = [orthonormal(n, 8, np.random.default_rng(100 + i)) for i in range(L)]
    s2 = np.linalg.svd(np.hstack(disjoint), compute_uv=False)
    rank2 = int(np.sum(s2 > 1e-10))
    rep("T5 union covers all layers", rank == 12 and worst < 1e-10 and rank2 == 24,
        f"overlapping: union rank {rank} (=6+3x2), residual {worst:.1e}; disjoint: rank {rank2} (=3x8)")


# ---------------------------------------------------------------- T6: vault reuse + leak law
def t6():
    n, m, k = 64, 48, 8
    W = rng.standard_normal((m, n))
    U = orthonormal(n, k)
    A = W @ U                                       # the vault
    G = rng.standard_normal((m, n))
    dW0 = G @ (np.eye(n) - U @ U.T)                 # perfect-avoidance fine-tune
    exact = np.linalg.norm(A - (W + dW0) @ U)

    errs, leaks = [], []
    for eps in [1e-4, 1e-3, 1e-2, 1e-1]:
        dW = dW0 + eps * np.outer(rng.standard_normal(m), U[:, 0])
        errs.append(np.linalg.norm(A - (W + dW) @ U))
        leaks.append(np.linalg.norm(dW @ U))
    prop = np.max(np.abs(np.array(errs) / np.array(leaks) - 1.0))
    rep("T6 vault reuse exact + linear leak law", exact < 1e-12 and prop < 1e-9,
        f"zero-leak vault err {exact:.1e}; error/leak ratio deviates from 1 by {prop:.1e} across 4 decades")


# ---------------------------------------------------------------- T7: routed bulk never sees spiky content
def t7():
    n, m, k, N = 64, 48, 8, 2000
    W = rng.standard_normal((m, n))
    U = orthonormal(n, k)
    Up = orthonormal_complement(U)
    X = U @ (10.0 * rng.standard_normal((k, N))) + Up @ rng.standard_normal((n - k, N))

    A = W @ U
    err_routed = np.linalg.norm((quantize(W @ Up, 3) - W @ Up) @ (Up.T @ X)) / np.sqrt(N)
    Wb_amb = W @ (np.eye(n) - U @ U.T)
    err_amb = np.linalg.norm(A @ (U.T @ X) + quantize(Wb_amb, 3) @ X -
                             (A @ (U.T @ X) + Wb_amb @ X)) / np.sqrt(N)
    ratio = err_amb / err_routed
    rep("T7 routed bulk blind to spiky core content", ratio > 3.0,
        f"per-sample bulk error: ambient {err_amb:.3f} vs routed {err_routed:.3f} ({ratio:.1f}x — "
        f"ambient quant noise picks up the 10x core activations; routed cannot)")


# ---------------------------------------------------------------- T8: Adam is gauge-dependent, SGD is not
def t8():
    D = np.diag([100.0, 1.0])
    th = np.pi / 4
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Dr = R @ D @ R.T
    w0 = np.array([1.0, 1.0])

    def sgd(Dm, w, lr=0.005, T=50):
        for _ in range(T):
            w = w - lr * Dm @ w
        return w

    def adam(Dm, w, lr=0.05, T=50, b1=0.9, b2=0.999, eps=1e-8):
        mv = np.zeros_like(w); vv = np.zeros_like(w)
        for t in range(1, T + 1):
            g = Dm @ w
            mv = b1 * mv + (1 - b1) * g
            vv = b2 * vv + (1 - b2) * g * g
            w = w - lr * (mv / (1 - b1 ** t)) / (np.sqrt(vv / (1 - b2 ** t)) + eps)
        return w

    sgd_dev = np.max(np.abs(R.T @ sgd(Dr, R @ w0) - sgd(D, w0)))
    adam_dev = np.max(np.abs(R.T @ adam(Dr, R @ w0) - adam(D, w0)))
    rep("T8 Adam gauge-dependent, SGD gauge-free", sgd_dev < 1e-9 and adam_dev > 1e-2,
        f"SGD rotated-basis deviation {sgd_dev:.1e} (none); Adam deviation {adam_dev:.3f} (real)")


if __name__ == "__main__":
    for t in [t1, t2, t3, t4, t5, t6, t7, t8]:
        t()
    print(f"\n{sum(ok for _, ok, _ in REPORT)}/8 PASS")
