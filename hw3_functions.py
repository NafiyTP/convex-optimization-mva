import numpy as np


def objective(Q, p, v):
    return v @ Q @ v + p @ v


def centering_step(Q, p, A, b, t, v0, eps):
    # Newton method on phi(v) = t*(v'Qv + p'v) - sum(log(b - Av))
    alpha, beta = 0.25, 0.5  # backtracking parameters
    max_iter = 100

    def phi(v):
        s = b - A @ v
        if np.any(s <= 0):
            return np.inf
        return t * objective(Q, p, v) - np.sum(np.log(s))

    v = v0.copy()
    v_seq = [v.copy()]
    for _ in range(max_iter):
        d = 1.0 / (b - A @ v)
        grad = t * (2 * Q @ v + p) + A.T @ d
        hess = 2 * t * Q + A.T @ (d[:, None] ** 2 * A)
        dv = -np.linalg.solve(hess, grad)

        # newton decrement
        lambda2 = -grad @ dv
        if lambda2 / 2 <= eps:
            break

        # backtracking line search (phi = inf outside the domain)
        step = 1.0
        phi_v = phi(v)
        while phi(v + step * dv) > phi_v + alpha * step * grad @ dv:
            step *= beta
            if step < 1e-12:  # no more progress possible (numerical precision)
                return v_seq

        v = v + step * dv
        v_seq.append(v.copy())

    return v_seq


def barr_method(Q, p, A, b, v0, eps, t0=1.0, mu=15):
    m = A.shape[0]
    t = t0
    v = v0.copy()
    v_seq = [v.copy()]
    newton_iters = [0]  # number of newton steps done at each outer iteration

    while True:
        centering = centering_step(Q, p, A, b, t, v, eps)
        v = centering[-1]
        v_seq.append(v.copy())
        newton_iters.append(len(centering) - 1)
        # m/t is the duality gap after centering
        if m / t < eps:
            break
        t = mu * t

    return v_seq, newton_iters


def lasso_to_qp(X, y, lam):
    # dual of lasso: min (1/2)v'v + y'v  s.t.  ||X'v||_inf <= lam
    n, d = X.shape
    Q = 0.5 * np.eye(n)
    p = y
    A = np.vstack([X.T, -X.T])
    b = lam * np.ones(2 * d)
    return Q, p, A, b


def recover_w(A, b, v, t):
    # w comes from the dual variables of the QP: alpha_i = 1/(t(b_i - a_i'v))
    d = A.shape[0] // 2
    alpha = 1.0 / (t * (b - A @ v))
    return alpha[d:] - alpha[:d]
