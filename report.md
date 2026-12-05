# Convex Optimization – Homework 3 (LASSO)

**Code:** <https://github.com/NafiyTP/convex-optimization-mva>

Files in the repository:

- `hw3_functions.py`: `centering_step`, `barr_method`, plus small helpers (`lasso_to_qp`, `recover_w`)
- `main.py`: runs all the experiments and saves the plots `gap_and_criterion.png` and `w_values.png`

## 1. Dual problem of LASSO

We start from

$$\min_w \ \tfrac12\|Xw-y\|_2^2 + \lambda\|w\|_1 .$$

There are no constraints, so the dual would be trivial. To get a useful dual we add a new variable $z = Xw - y$:

$$\min_{w,z} \ \tfrac12\|z\|_2^2 + \lambda\|w\|_1 \quad \text{s.t.} \quad z = Xw - y .$$

**Lagrangian** (with multiplier $\nu \in \mathbb{R}^n$):

$$L(w,z,\nu) = \tfrac12\|z\|_2^2 + \lambda\|w\|_1 + \nu^T(Xw - y - z).$$

**Dual function** $g(\nu) = \inf_{w,z} L$. The minimization in $z$ and the one in $w$ can be done separately:

- In $z$: $\tfrac12\|z\|^2 - \nu^T z$ is a convex quadratic. The gradient is zero at $z = \nu$, which gives the value $-\tfrac12\|\nu\|_2^2$.
- In $w$: $\lambda\|w\|_1 + (X^T\nu)^T w$. Coordinate by coordinate this is $\lambda|w_i| + (X^T\nu)_i w_i$. If $|(X^T\nu)_i| \le \lambda$ the minimum is $0$ (at $w_i = 0$). Otherwise we can push $w_i$ to $\pm\infty$ and the value goes to $-\infty$. So the infimum is $0$ if $\|X^T\nu\|_\infty \le \lambda$, and $-\infty$ otherwise. (This is the conjugate of the $\ell_1$ norm, which is the indicator of the $\ell_\infty$ ball.)

Putting both together:

$$g(\nu) = \begin{cases} -\tfrac12\|\nu\|_2^2 - y^T\nu & \text{if } \|X^T\nu\|_\infty \le \lambda \\ -\infty & \text{otherwise.}\end{cases}$$

**Dual problem**: maximize $g(\nu)$. Writing it as a minimization and turning $\|X^T\nu\|_\infty \le \lambda$ into $2d$ linear inequalities $X^T\nu \le \lambda \mathbf 1$ and $-X^T\nu \le \lambda \mathbf 1$ gives

$$\min_{v\in\mathbb R^n} \ \tfrac12 v^Tv + y^Tv \quad \text{s.t.} \quad \begin{pmatrix} X^T \\ -X^T\end{pmatrix} v \preceq \lambda \mathbf 1_{2d}.$$

So this is the (QP) form with

$$Q = \tfrac12 I_n \succeq 0,\qquad p = y,\qquad A = \begin{pmatrix} X^T \\ -X^T\end{pmatrix} \in \mathbb R^{2d\times n},\qquad b = \lambda\mathbf 1_{2d}.$$

Strong duality holds (Slater: $v = 0$ is strictly feasible because $\lambda > 0$). So $f^*_{QP} = -p^*_{LASSO}$.

**Getting $w$ back.** The dual of this QP is LASSO again, and its Lagrange multipliers $\alpha \in \mathbb R^{2d}_+$ (one for each row of $A$) give $w$. The stationarity condition of the QP Lagrangian $v^TQv + p^Tv + \alpha^T(Av-b)$ is

$$v + y + X(\alpha_{1:d} - \alpha_{d+1:2d}) = 0,$$

and at the optimum we also have $v = z = Xw - y$. So $w = \alpha_{d+1:2d} - \alpha_{1:d}$. In the barrier method the multipliers are available for free on the central path: $\alpha_i = \dfrac{1}{t\,(b_i - a_i^Tv)}$ (see the lectures). This is what `recover_w` computes.

## 2. Barrier method

**Centering step.** For a fixed $t$ we minimize

$$\phi_t(v) = t\,(v^TQv + p^Tv) - \sum_{i=1}^{m}\log(b_i - a_i^Tv), \qquad m = 2d,$$

with Newton's method. With $s = b - Av$ and $d_i = 1/s_i$:

- gradient: $\nabla\phi_t(v) = t(2Qv + p) + A^T d$
- Hessian: $\nabla^2\phi_t(v) = 2tQ + A^T \operatorname{diag}(d^2) A$

Newton step: $\Delta v = -\nabla^2\phi_t^{-1}\nabla\phi_t$. We stop when half of the squared Newton decrement, $\lambda^2/2 = -\nabla\phi_t^T\Delta v/2$, is below $\epsilon$.

Backtracking line search with $\alpha = 0.25$ and $\beta = 0.5$ (typical values from the course). $\phi_t$ is set to $+\infty$ outside the domain ($s \le 0$), so the line search first shrinks the step until the point is strictly feasible and then until the Armijo condition holds. This way all iterates stay strictly feasible. I also stop if the step goes below $10^{-12}$. When $t$ is very large ($\approx 10^{8}$ and more), the values of $\phi_t$ are huge, and rounding errors can stop the Armijo test from ever passing.

**Barrier method.** Start from a strictly feasible $v_0$ (here $v_0 = 0$) and $t = t_0 = 1$, then repeat:

1. centering step from the current $v$, which gives $v^*(t)$
2. stop if $m/t < \epsilon$
3. $t \leftarrow \mu t$

We stop on $m/t$ because the duality gap of the point $v^*(t)$ on the central path is exactly $m/t$. So $f(v^*(t)) - f^* \le m/t$, and $m/t < \epsilon$ guarantees $\epsilon$-precision.

`barr_method` returns the sequence of outer iterates $v^*(t)$ and the number of Newton steps used for each one (needed for the plots).

## 3. Experiments

Setup: $n = 50$, $d = 200$ ($n \ll d$). $X$ has i.i.d. $\mathcal N(0,1)$ entries. $w_{true}$ has 10 nonzero entries and $y = Xw_{true} + \text{noise}$. We use $\lambda = 10$, $\epsilon = 10^{-6}$, $t_0 = 1$, $v_0 = 0$, and $f^*$ is the best value found over all runs.

I also checked the result against `sklearn.linear_model.Lasso` (with `alpha = lam/n`, because sklearn scales the loss by $1/n$). We get the same $f^* \approx -355.383$ and the same $w$ (difference $\sim 10^{-3}$ or smaller).

![Gap $f(v_t)-f^*$ and precision criterion $m/t$ for different $\mu$](gap_and_criterion.png)

| $\mu$ | outer iterations | total Newton iterations |
|---|---|---|
| 2 | 30 | 93 |
| 15 | 9 | 58 |
| 50 | 7 | 63 |
| 100 | 6 | 62 |
| 200 | 5 | 67 |
| 500 | 5 | 76 |

**Comments on the plots.**

- The curves look like staircases. Each step is one centering step (several Newton iterations), and after each one the gap drops by about a factor $\mu$. This matches the theory, since the gap after centering is about $m/t$ and $t$ is multiplied by $\mu$ each time.
- The precision criterion $m/t$ is always above the real gap $f(v_t) - f^*$ (left plot), as expected because $m/t$ is an upper bound.
- **Small $\mu$ ($\mu = 2$)**: each centering is very cheap (2–4 Newton steps) because $v^*(t)$ and $v^*(\mu t)$ are close. But we need many outer iterations ($\log(m/(t_0\epsilon))/\log\mu \approx 29$), so the total is the largest (93).
- **Large $\mu$ ($\mu = 200$, 500)**: very few outer iterations. But each centering starts far from the new central point, so it needs many Newton steps (up to 25 for one centering). The total grows again.
- **Middle values ($\mu \approx$ 15–100)**: the total number of Newton iterations is the lowest (around 60) and quite flat in this range. This is the classical result from Boyd & Vandenberghe: the method is not very sensitive to $\mu$ as long as it is not too small.

**Impact on w.**

![Recovered $w$ for different $\mu$](w_values.png)

All values of $\mu$ give the same $w$ (up to $\sim 10^{-2}$ in norm, which comes from the $\epsilon$ precision and from recovering $w$ through the multipliers). The number of nonzero entries ($|w_i| > 10^{-4}$) is the same (31) for all $\mu$, and primal objective − dual objective is small in every case. This makes sense: $\mu$ only changes *how* we follow the central path, not the problem we solve. Since every run stops at precision $\epsilon$, the solution is the same. The plot also shows that $w$ is sparse and that the large coefficients of $w_{true}$ (first 10 entries) are found, a bit shrunk toward 0 by the $\ell_1$ penalty, as expected for LASSO.

**Choice of $\mu$.** $\mu$ does not change the result, only the cost. A good choice is a medium value, around **$\mu \approx$ 15–100** (for example $\mu = 50$). It needs few outer iterations, each centering step stays cheap, and the total number of Newton iterations is close to the minimum. Values that are too small ($\mu = 2$) waste outer iterations. Very large values ($\mu \geq$ 200) make each centering harder and also cause more numerical problems, because $t$ jumps to very large values.
