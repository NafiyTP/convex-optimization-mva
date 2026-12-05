import numpy as np
import matplotlib.pyplot as plt
from hw3_functions import barr_method, lasso_to_qp, recover_w, objective

np.random.seed(0)

# random data, n << d, with a sparse true w
n, d = 50, 200
lam = 10
X = np.random.randn(n, d)
w_true = np.zeros(d)
w_true[:10] = np.random.randn(10) * 5
y = X @ w_true + np.random.randn(n)

Q, p, A, b = lasso_to_qp(X, y, lam)
m = A.shape[0]
v0 = np.zeros(n)  # strictly feasible since b = lam > 0
eps = 1e-6
t0 = 1.0

mus = [2, 15, 50, 100, 200, 500]
results = {}
for mu in mus:
    v_seq, newton_iters = barr_method(Q, p, A, b, v0, eps, t0=t0, mu=mu)
    t_final = t0 * mu ** (len(v_seq) - 2)
    w = recover_w(A, b, v_seq[-1], t_final)
    results[mu] = (v_seq, newton_iters, w)
    print(f"mu = {mu:4d}: outer iterations = {len(v_seq) - 1}, "
          f"newton iterations = {sum(newton_iters)}")

# best value found is used as f*
f_star = min(objective(Q, p, res[0][-1]) for res in results.values())

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for mu in mus:
    v_seq, newton_iters, w = results[mu]
    cum_iters = np.cumsum(newton_iters)
    gaps = [objective(Q, p, v) - f_star for v in v_seq]
    # precision criterion m/t for each outer iteration (no value for v0)
    crit = [m / (t0 * mu ** k) for k in range(len(v_seq) - 1)]
    ax[0].step(cum_iters, np.maximum(gaps, 1e-16), where="post", label=f"mu={mu}")
    ax[1].step(cum_iters[1:], crit, where="post", label=f"mu={mu}")

ax[0].set_yscale("log")
ax[0].set_xlabel("Newton iterations")
ax[0].set_ylabel("f(v_t) - f*")
ax[0].set_title("Gap f(v_t) - f*")
ax[0].legend()
ax[1].set_yscale("log")
ax[1].axhline(eps, color="k", linestyle="--", label="eps")
ax[1].set_xlabel("Newton iterations")
ax[1].set_ylabel("m / t")
ax[1].set_title("Precision criterion (duality gap m/t)")
ax[1].legend()
plt.tight_layout()
plt.savefig("gap_and_criterion.png", dpi=150)

# impact of mu on w
w_ref = results[mus[-1]][2]
print("\nImpact on w:")
for mu in mus:
    w = results[mu][2]
    primal = 0.5 * np.sum((X @ w - y) ** 2) + lam * np.sum(np.abs(w))
    dual = -objective(Q, p, results[mu][0][-1])
    print(f"mu = {mu:4d}: nonzeros = {np.sum(np.abs(w) > 1e-4):3d}, "
          f"||w - w_ref|| = {np.linalg.norm(w - w_ref):.2e}, "
          f"primal - dual = {primal - dual:.2e}")

plt.figure(figsize=(8, 4))
for mu in [2, 50, 500]:
    plt.plot(results[mu][2], "o", markersize=4, label=f"mu={mu}", alpha=0.6)
plt.plot(w_true, "kx", label="w_true")
plt.xlabel("index")
plt.ylabel("w_i")
plt.title("Recovered w for different mu")
plt.legend()
plt.tight_layout()
plt.savefig("w_values.png", dpi=150)
plt.show()
