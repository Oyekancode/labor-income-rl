"""
Life-cycle consumption-investment with unspanned labor income:
dynamic-programming reference solutions, heuristic rules, and tabular Q-learning.

Model (discrete time, step dt, stages n = 0..N-1, N = T/dt):
  cash on hand       X_n = W_n + Y_n dt
  consumption        C_n dt = kappa_n X_n,           kappa_n in (0,1)
  savings            A_n = (1 - kappa_n) X_n >= 0     (no borrowing)
  stock share        theta_n in [0, theta_max]         (no shorting, no leverage)
  wealth             W_{n+1} = A_n (Rf + theta_n (R_{n+1} - Rf))
  income             Y_{n+1} = Y_n G_{n+1}
  log R ~ N((mu - s^2/2) dt, s^2 dt), log G ~ N((mu_y - s_y^2/2) dt, s_y^2 dt), corr = rho
  objective          E[ sum_n beta^n U(C_n) dt + beta^N eps^gamma U(W_N) ],  U = CRRA(gamma)
Homogeneity: V_n(W, Y) = Y^(1-gamma) v_n(z), z = W / Y.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
@dataclass
class Params:
    r: float = 0.02          # risk-free rate (cont. comp.)
    mu: float = 0.06         # expected stock return (cont. comp., E[R] = e^{mu dt})
    sigma: float = 0.18      # stock volatility
    gamma: float = 3.0       # relative risk aversion
    delta: float = 0.02      # utility discount rate
    mu_y: float = 0.01       # expected income growth
    sigma_y: float = 0.10    # income volatility (permanent shocks)
    rho: float = 0.0         # corr(stock, income) shocks
    T: float = 40.0          # working horizon (years)
    dt: float = 1.0          # decision interval
    T_ret: float = 20.0      # retirement horizon used for the terminal (annuity) value
    eps0: float = 0.0        # bequest weight at the end of retirement
    theta_max: float = 1.0   # upper bound on the stock share
    eps: float = field(default=None)  # terminal weight; default = Merton annuity factor

    def __post_init__(self):
        if self.eps is None:
            self.eps = merton_f(self, 0.0, self.T_ret, self.eps0)

    @property
    def N(self):
        return int(round(self.T / self.dt))

    @property
    def beta(self):
        return np.exp(-self.delta * self.dt)

    @property
    def Rf(self):
        return np.exp(self.r * self.dt)

    @property
    def theta_M(self):
        return (self.mu - self.r) / (self.gamma * self.sigma ** 2)


def merton_nu(p: Params) -> float:
    g = p.gamma
    return (p.delta - (1 - g) * ((p.mu - p.r) ** 2 / (2 * g * p.sigma ** 2) + p.r)) / g


def merton_f(p: Params, t, horizon, eps):
    """Continuous-time Merton annuity factor f(t) solving f' = nu f - 1, f(horizon) = eps."""
    nu = merton_nu(p)
    tau = horizon - np.asarray(t, dtype=float)
    if abs(nu) < 1e-12:
        return tau + eps
    return (1.0 + (nu * eps - 1.0) * np.exp(-nu * tau)) / nu


def human_capital_factor(p: Params, t):
    """h(t) = H_t / Y_t = int_t^T exp(-(r - mu_y)(s - t)) ds (expected income discounted at r)."""
    k = p.r - p.mu_y
    tau = p.T - np.asarray(t, dtype=float)
    if abs(k) < 1e-12:
        return tau
    return (1.0 - np.exp(-k * tau)) / k


# ----------------------------------------------------------------------------
# Utility helpers
# ----------------------------------------------------------------------------
def u(c, g):
    c = np.asarray(c, dtype=float)
    with np.errstate(divide="ignore"):
        if abs(g - 1.0) < 1e-12:
            return np.log(c)
        return np.where(c > 0, np.maximum(c, 1e-300) ** (1 - g) / (1 - g), -np.inf)


def to_ce(v, g):
    """Certainty-equivalent transform, near-linear in z for CRRA value functions."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((1 - g) * v) ** (1.0 / (1 - g))


def from_ce(ce, g):
    ce = np.maximum(ce, 1e-300)
    return ce ** (1 - g) / (1 - g)


class CEInterp:
    """Interpolate a CRRA-type value function on a grid through its CE transform,
    linear extrapolation above the grid."""

    def __init__(self, grid, v, g):
        self.x = grid
        self.g = g
        self.ce = to_ce(v, g)
        # value functions are non-decreasing in wealth: never extrapolate with a negative slope
        self.slope = max((self.ce[-1] - self.ce[-2]) / (grid[-1] - grid[-2]), 0.0)

    def __call__(self, z):
        z = np.asarray(z)
        ce = np.interp(z, self.x, self.ce)
        hi = z > self.x[-1]
        if np.any(hi):
            ce = np.where(hi, self.ce[-1] + self.slope * (z - self.x[-1]), ce)
        return from_ce(ce, self.g)


def quadrature(p: Params, n_nodes: int = 9):
    """2-D Gauss-Hermite nodes for (log R, log G) with correlation rho."""
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / w.sum()
    xi, zeta = np.meshgrid(x, x, indexing="ij")
    W = np.outer(w, w).ravel()
    xi, zeta = xi.ravel(), zeta.ravel()
    eta = p.rho * xi + np.sqrt(max(1 - p.rho ** 2, 0.0)) * zeta
    sdt = np.sqrt(p.dt)
    R = np.exp((p.mu - 0.5 * p.sigma ** 2) * p.dt + p.sigma * sdt * xi)
    G = np.exp((p.mu_y - 0.5 * p.sigma_y ** 2) * p.dt + p.sigma_y * sdt * eta)
    return R, G, W


def sample_shocks(p: Params, size, rng):
    xi = rng.standard_normal(size)
    zeta = rng.standard_normal(size)
    eta = p.rho * xi + np.sqrt(max(1 - p.rho ** 2, 0.0)) * zeta
    sdt = np.sqrt(p.dt)
    R = np.exp((p.mu - 0.5 * p.sigma ** 2) * p.dt + p.sigma * sdt * xi)
    G = np.exp((p.mu_y - 0.5 * p.sigma_y ** 2) * p.dt + p.sigma_y * sdt * eta)
    return R, G


# ----------------------------------------------------------------------------
# Grids
# ----------------------------------------------------------------------------
def z_grid(zmax=100.0, n=301, power=2.0):
    s = np.linspace(0.0, 1.0, n)
    return zmax * s ** power


# ----------------------------------------------------------------------------
# Dynamic programming reference
# ----------------------------------------------------------------------------
@dataclass
class DPSolution:
    p: Params
    zg: np.ndarray
    v: np.ndarray        # (N+1, Nz)
    kappa: np.ndarray    # (N, Nz)
    theta: np.ndarray    # (N, Nz)

    def value_fn(self, n):
        if n == self.p.N:
            return lambda z: self.p.eps ** self.p.gamma * u(z, self.p.gamma)
        return CEInterp(self.zg, self.v[n], self.p.gamma)

    def policy(self, n, z):
        z = np.asarray(z)
        k = np.interp(z, self.zg, self.kappa[n])
        th = np.interp(z, self.zg, self.theta[n])
        return k, th


def next_value(p: Params, sol_v, zg, n1):
    if n1 == p.N:
        return lambda z: p.eps ** p.gamma * u(z, p.gamma)
    return CEInterp(zg, sol_v[n1], p.gamma)


def solve_dp(p: Params, zg=None, n_a=801, n_theta=101, n_nodes=9, verbose=False):
    g = p.gamma
    if zg is None:
        zg = z_grid()
    ag = z_grid(zmax=zg[-1], n=n_a)
    thg = np.linspace(0.0, p.theta_max, n_theta)
    R, G, Wq = quadrature(p, n_nodes)
    Rp = p.Rf + thg[:, None] * (R[None, :] - p.Rf)          # (Nth, Q)
    Gw = Wq * G ** (1 - g)                                   # (Q,)
    N = p.N
    v = np.empty((N + 1, zg.size))
    v[N] = p.eps ** g * u(zg, g)
    kap = np.empty((N, zg.size))
    th = np.empty((N, zg.size))
    x = zg + p.dt
    for n in range(N - 1, -1, -1):
        Vn1 = next_value(p, v, zg, n + 1)
        # portfolio step on the savings grid
        zp = ag[:, None, None] * Rp[None, :, :] / G[None, None, :]
        vals = Vn1(zp)
        with np.errstate(invalid="ignore"):
            Ew = np.einsum("atq,q->at", vals, Gw)
        Ew = np.where(np.isnan(Ew), -np.inf, Ew)
        it = np.argmax(Ew, axis=1)
        w_a = Ew[np.arange(ag.size), it]
        th_a = thg[it]
        # consumption step: choose savings a in [0, x)
        valid = np.isfinite(w_a)
        wI = CEInterp(ag[valid], w_a[valid], g)
        a_lo = ag[valid][0]
        J = u((x[:, None] - ag[None, :]) / p.dt, g) * p.dt + p.beta * np.where(valid, w_a, -np.inf)[None, :]
        J = np.where(ag[None, :] < x[:, None], J, -np.inf)
        j = np.argmax(J, axis=1)
        # local refinement on a fine sub-grid between neighbours
        lo = ag[np.maximum(j - 1, 0)]
        hi = np.minimum(ag[np.minimum(j + 1, ag.size - 1)], x * (1 - 1e-9))
        lo = np.maximum(lo, a_lo)
        fine = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 41)[None, :]
        Jf = u((x[:, None] - fine) / p.dt, g) * p.dt + p.beta * wI(fine)
        jf = np.argmax(Jf, axis=1)
        a_star = fine[np.arange(zg.size), jf]
        v[n] = Jf[np.arange(zg.size), jf]
        kap[n] = 1.0 - a_star / x
        th[n] = np.interp(a_star, ag, th_a)
        if verbose and n % 10 == 0:
            print(f"  stage {n}: v(0)={v[n][0]:.4f}")
    return DPSolution(p, zg, v, kap, th)


def evaluate_policy(p: Params, policy, zg=None, n_nodes=9):
    """Exact (grid + quadrature) evaluation of a Markov policy (n, z) -> (kappa, theta).
    Returns v^pi on the grid, shape (N+1, Nz)."""
    g = p.gamma
    if zg is None:
        zg = z_grid()
    R, G, Wq = quadrature(p, n_nodes)
    Gw = Wq * G ** (1 - g)
    N = p.N
    v = np.empty((N + 1, zg.size))
    v[N] = p.eps ** g * u(zg, g)
    x = zg + p.dt
    for n in range(N - 1, -1, -1):
        Vn1 = next_value(p, v, zg, n + 1)
        k, th = policy(n, zg)
        k = np.clip(k, 1e-9, 1 - 1e-9)
        a = (1 - k) * x
        zp = a[:, None] * (p.Rf + th[:, None] * (R[None, :] - p.Rf)) / G[None, :]
        with np.errstate(invalid="ignore"):
            cont = (Vn1(zp) * Gw[None, :]).sum(axis=1)
        v[n] = u(k * x / p.dt, g) * p.dt + p.beta * cont
    return v


def ce_loss(v_pol, v_opt, g):
    """Welfare loss as the fraction of consumption (in every state and date) the agent
    would give up to move from the optimal policy to the evaluated one."""
    return 1.0 - (v_pol / v_opt) ** (1.0 / (1 - g))


# ----------------------------------------------------------------------------
# Heuristic rules
# ----------------------------------------------------------------------------
def hc_rule(p: Params):
    """Human-capital (complete-market, no-constraint) closed-form rule, projected on the
    constraints: consume (W+H)/f(t), hold theta_M (W+H) in stocks."""
    def pol(n, z):
        t = n * p.dt
        h = human_capital_factor(p, t)
        f = merton_f(p, t, p.T, p.eps)
        z = np.asarray(z, dtype=float)
        x = z + p.dt
        tw = z + h
        c = tw / f
        k = np.clip(c * p.dt / x, 1e-6, 0.999)
        a = (1 - k) * x
        th = np.clip(p.theta_M * tw / np.maximum(a, 1e-12), 0.0, p.theta_max)
        return k, th
    return pol


def fixed_theta_rule(p: Params, base_sol: DPSolution, theta_const):
    """DP-optimal consumption combined with a constant stock share."""
    def pol(n, z):
        k, _ = base_sol.policy(n, z)
        return k, np.full_like(np.asarray(z, dtype=float), theta_const)
    return pol


# ----------------------------------------------------------------------------
# Monte Carlo simulation of a policy (unnormalised)
# ----------------------------------------------------------------------------
def simulate(p: Params, policy, n_paths=50_000, z0=0.0, seed=0):
    rng = np.random.default_rng(seed)
    g = p.gamma
    N = p.N
    z = np.full(n_paths, z0, dtype=float)
    logY = np.zeros(n_paths)
    total = np.zeros(n_paths)
    rec = {k: np.empty((N, n_paths)) for k in ("z", "theta", "c_over_y", "kappa")}
    for n in range(N):
        k, th = policy(n, z)
        k = np.clip(k, 1e-9, 1 - 1e-9)
        x = z + p.dt
        c = k * x / p.dt
        rec["z"][n] = z
        rec["theta"][n] = th
        rec["c_over_y"][n] = c
        rec["kappa"][n] = k
        total += p.beta ** n * np.exp((1 - g) * logY) * u(c, g) * p.dt
        R, G = sample_shocks(p, n_paths, rng)
        z = (1 - k) * x * (p.Rf + th * (R - p.Rf)) / G
        logY += np.log(G)
    total += p.beta ** N * np.exp((1 - g) * logY) * p.eps ** g * u(z, g)
    return total, rec, z


# ----------------------------------------------------------------------------
# Tabular Q-learning on the normalised state (n, z-bin)
# ----------------------------------------------------------------------------
Z_EDGES = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17,
                    20, 24, 28, 33, 40, 50, 65, 85, 110], dtype=float)
KAPPA_GRID = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15,
                       0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.97])
THETA_GRID = np.linspace(0.0, 1.0, 11)


class QAgent:
    def __init__(self, p: Params, z_edges=Z_EDGES, kappa_grid=KAPPA_GRID, theta_grid=THETA_GRID,
                 omega=0.7, seed=0):
        self.p = p
        self.ze = z_edges
        self.nb = z_edges.size - 1
        self.kg, self.tg = np.meshgrid(kappa_grid, theta_grid, indexing="ij")
        self.kg, self.tg = self.kg.ravel(), self.tg.ravel()
        self.nA = self.kg.size
        self.Q = np.zeros((p.N, self.nb, self.nA))
        self.cnt = np.zeros((p.N, self.nb, self.nA))
        self.omega = omega
        self.rng = np.random.default_rng(seed)
        self.samples = 0

    def bin_of(self, z):
        return np.clip(np.searchsorted(self.ze, z, side="right") - 1, 0, self.nb - 1)

    def refresh_vmax(self):
        m = np.where(self.cnt > 0, self.Q, -np.inf).max(axis=2)
        self.vmax = np.where(np.isfinite(m), m, np.nan)

    def greedy_values(self, n1, b1):
        """max_a Q[n1, b1, a] over visited actions (table refreshed once per batch); nan if none."""
        return self.vmax[n1, b1]

    def _targets(self, n, z, a_idx):
        p = self.p
        g = p.gamma
        k = self.kg[a_idx]
        th = self.tg[a_idx]
        x = z + p.dt
        rew = u(k * x / p.dt, g) * p.dt
        R, G = sample_shocks(p, z.size, self.rng)
        z1 = (1 - k) * x * (p.Rf + th * (R - p.Rf)) / G
        disc = p.beta * G ** (1 - g)
        tgt = np.empty(z.size)
        last = n == p.N - 1
        tgt[last] = rew[last] + disc[last] * p.eps ** g * u(z1[last], g)
        nl = ~last
        if np.any(nl):
            b1 = self.bin_of(z1[nl])
            tgt[nl] = rew[nl] + disc[nl] * self.greedy_values(n[nl] + 1, b1)
        return tgt, z1

    def _apply(self, n, b, a_idx, tgt):
        ok = np.isfinite(tgt)
        n, b, a_idx, tgt = n[ok], b[ok], a_idx[ok], tgt[ok]
        flat = np.ravel_multi_index((n, b, a_idx), self.Q.shape)
        size = self.Q.size
        m = np.bincount(flat, minlength=size)
        s = np.bincount(flat, weights=tgt, minlength=size)
        idx = np.nonzero(m)[0]
        Qf = self.Q.reshape(-1)
        Cf = self.cnt.reshape(-1)
        mi = m[idx]
        mean_t = s[idx] / mi
        c0 = Cf[idx]
        lam = 1.0 / (c0 + 0.5 * mi + 1.0) ** self.omega
        lam_eff = np.where(c0 == 0, 1.0, 1.0 - (1.0 - lam) ** mi)
        Qf[idx] = Qf[idx] + lam_eff * (mean_t - Qf[idx])
        Cf[idx] = c0 + mi
        self.samples += tgt.size

    def step_generative(self, batch=65536, stage=None):
        """Q-learning with exploring starts: states and actions drawn uniformly
        (stage=None: stages uniform as well; else all samples at the given stage)."""
        p = self.p
        n = self.rng.integers(0, p.N, batch) if stage is None else np.full(batch, stage)
        b = self.rng.integers(0, self.nb, batch)
        lo, hi = self.ze[b], self.ze[b + 1]
        z = lo + (hi - lo) * self.rng.random(batch)
        a_idx = self.rng.integers(0, self.nA, batch)
        self.refresh_vmax()
        tgt, _ = self._targets(n, z, a_idx)
        self._apply(n, b, a_idx, tgt)

    def train_backward(self, samples_per_stage, batch=65536):
        """Backward sweep over stages with sample-mean (1/k) step sizes."""
        omega_saved = self.omega
        self.omega = 1.0
        for n in range(self.p.N - 1, -1, -1):
            k = 0
            while k < samples_per_stage:
                self.step_generative(batch=batch, stage=n)
                k += batch
        self.omega = omega_saved

    def episode_batch(self, n_eps=8192, eps_greedy=0.1, z0=0.0):
        """Episodic epsilon-greedy Q-learning along simulated life cycles from z0."""
        p = self.p
        z = np.full(n_eps, z0)
        self.refresh_vmax()
        for t in range(p.N):
            n = np.full(n_eps, t)
            b = self.bin_of(z)
            q = np.where(self.cnt[t, b] > 0, self.Q[t, b], np.inf)  # optimism for unvisited
            greedy = q.argmax(axis=1)
            explore = self.rng.random(n_eps) < eps_greedy
            a_idx = np.where(explore, self.rng.integers(0, self.nA, n_eps), greedy)
            tgt, z1 = self._targets(n, z, a_idx)
            self._apply(n, b, a_idx, tgt)
            z = z1

    def policy(self):
        best = np.where(self.cnt > 0, self.Q, -np.inf).argmax(axis=2)  # (N, nb)
        kap = self.kg[best]
        th = self.tg[best]

        def pol(n, z):
            b = self.bin_of(np.asarray(z))
            return kap[n, b], th[n, b]
        return pol


# ----------------------------------------------------------------------------
# Case A: Merton without income (wealth-normalised), discrete DP and Q-learning
# ----------------------------------------------------------------------------
def merton_discrete_dp(p: Params, eps, n_nodes=21):
    """Discrete-time Merton problem without income (wealth-normalised); exact up to quadrature."""
    from scipy.optimize import minimize_scalar
    g = p.gamma
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / w.sum()
    R = np.exp((p.mu - 0.5 * p.sigma ** 2) * p.dt + p.sigma * np.sqrt(p.dt) * x)
    ER = lambda th: float(((p.Rf + th * (R - p.Rf)) ** (1 - g) * w).sum())
    sign = 1.0 if g > 1 else -1.0
    th_star = minimize_scalar(lambda th: sign * ER(th), bounds=(0.0, 3.0), method="bounded",
                              options=dict(xatol=1e-10)).x
    ERs = ER(th_star)
    m = eps ** g / (1 - g)
    kap = np.empty(p.N)
    for n in range(p.N - 1, -1, -1):
        J = lambda k: -(float(u(k / p.dt, g)) * p.dt + p.beta * (1 - k) ** (1 - g) * ERs * m)
        r_ = minimize_scalar(J, bounds=(1e-10, 1 - 1e-10), method="bounded", options=dict(xatol=1e-12))
        kap[n], m = r_.x, -r_.fun
    return th_star, kap


def merton_policy_value(p: Params, eps, theta, kappa, n_nodes=21):
    """Value (per unit W^(1-gamma)) at n=0 of a stage-dependent policy in the no-income model."""
    g = p.gamma
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / w.sum()
    R = np.exp((p.mu - 0.5 * p.sigma ** 2) * p.dt + p.sigma * np.sqrt(p.dt) * x)
    m = eps ** g / (1 - g)
    for n in range(p.N - 1, -1, -1):
        ER = float(((p.Rf + theta[n] * (R - p.Rf)) ** (1 - g) * w).sum())
        m = float(u(kappa[n] / p.dt, g)) * p.dt + p.beta * (1 - kappa[n]) ** (1 - g) * ER * m
    return m


def merton_q_learning(p: Params, eps, n_iter=3000, batch=8192, seed=0,
                      kappa_grid=None, theta_grid=None, omega=0.7):
    g = p.gamma
    rng = np.random.default_rng(seed)
    if kappa_grid is None:
        kappa_grid = np.concatenate([np.linspace(0.01, 0.2, 39), [0.25, 0.33, 0.5, 0.75, 0.9, 0.99]])
    if theta_grid is None:
        theta_grid = np.linspace(0, 1.2, 25)
    K, TH = np.meshgrid(kappa_grid, theta_grid, indexing="ij")
    K, TH = K.ravel(), TH.ravel()
    nA = K.size
    Q = np.zeros((p.N, nA))
    C = np.zeros((p.N, nA))
    for _ in range(n_iter):
        n = rng.integers(0, p.N, batch)
        a = rng.integers(0, nA, batch)
        R, _ = sample_shocks(p, batch, rng)
        M = (1 - K[a]) * (p.Rf + TH[a] * (R - p.Rf))
        rew = u(K[a] / p.dt, g) * p.dt
        qmax = np.where(C > 0, Q, -np.inf).max(axis=1)
        nxt = np.where(n == p.N - 1, eps ** g / (1 - g), qmax[np.minimum(n + 1, p.N - 1)])
        tgt = rew + p.beta * M ** (1 - g) * nxt
        ok = np.isfinite(tgt)
        flat = n[ok] * nA + a[ok]
        m = np.bincount(flat, minlength=Q.size)
        s = np.bincount(flat, weights=tgt[ok], minlength=Q.size)
        idx = np.nonzero(m)[0]
        Qf, Cf = Q.reshape(-1), C.reshape(-1)
        lam = 1.0 / (Cf[idx] + 0.5 * m[idx] + 1.0) ** omega
        le = np.where(Cf[idx] == 0, 1.0, 1 - (1 - lam) ** m[idx])
        Qf[idx] += le * (s[idx] / m[idx] - Qf[idx])
        Cf[idx] += m[idx]
    best = np.where(C > 0, Q, -np.inf).argmax(axis=1)
    return TH[best], K[best]


# ----------------------------------------------------------------------------
# Post-decision-state Q-learning (PDS-Q) with piecewise-linear interpolation
# ----------------------------------------------------------------------------
class PDSAgent:
    """Learns the post-decision Q-function
        Q_n(a, theta) = E[ beta G^(1-gamma) v_{n+1}( a (Rf + theta (R - Rf)) / G ) ]
    from sampled (R, G) only. The consumption decision is taken exactly against the
    current estimate, because the one-period reward u(.) is known to the agent.
    Post-decision states are sampled on nodes a_j (a tabular estimate per node); between
    nodes the estimate is linearly interpolated when it is used; theta lives on a grid."""

    def __init__(self, p: Params, n_nodes=41, a_max=110.0, a_min=0.02, theta_grid=None,
                 omega=0.7, seed=0, n_x=301, n_cand=801):
        self.p = p
        s = np.linspace(0, 1, n_nodes)
        self.aj = a_min + (a_max - a_min) * s ** 2
        self.a_min, self.a_max = a_min, a_max
        self.tg = np.linspace(0, 1, 21) if theta_grid is None else theta_grid
        self.W = np.zeros((p.N, n_nodes, self.tg.size))
        self.C = np.zeros_like(self.W)
        self.omega = omega
        self.rng = np.random.default_rng(seed)
        self.samples = 0
        self.xg = z_grid(zmax=a_max + 10, n=n_x) + p.dt
        self.cand = a_min + (a_max - a_min) * np.linspace(0, 1, n_cand) ** 2
        self.V = np.zeros((p.N, n_x))   # V[m] on xg (cash-on-hand), m = 1..N-1 used

    def _interp_w(self, a, w):
        """Interpolate post-decision values through the CE transform."""
        g = self.p.gamma
        return from_ce(np.interp(a, self.aj, to_ce(w, g)), g)

    def refresh_V(self, stages=None):
        g, dt = self.p.gamma, self.p.dt
        wm = np.where(self.C > 0, self.W, -np.inf).max(axis=2)          # (N, nodes)
        for m in (range(1, self.p.N) if stages is None else stages):
            if not np.all(np.isfinite(wm[m])):
                self.V[m] = np.nan
                continue
            wc = self._interp_w(self.cand, wm[m])
            J = u((self.xg[:, None] - self.cand[None, :]) / dt, g) * dt + wc[None, :]
            J = np.where(self.cand[None, :] < self.xg[:, None], J, -np.inf)
            self.V[m] = J.max(axis=1)

    def _cont(self, n1, x1):
        """v_{n1}(z1) with x1 = z1 + dt, from the tabulated V (CE interpolation)."""
        out = np.empty(x1.size)
        for m in np.unique(n1):
            sel = n1 == m
            if not np.all(np.isfinite(self.V[m])):
                out[sel] = np.nan
                continue
            out[sel] = CEInterp(self.xg, self.V[m], self.p.gamma)(x1[sel])
        return out

    def step(self, batch=16384, stage=None):
        """One batch of updates. stage=None: stages drawn uniformly (asynchronous);
        otherwise all samples at that stage (used by the backward sweep)."""
        p = self.p
        g = p.gamma
        if stage is None:
            self.refresh_V()
            n = self.rng.integers(0, p.N, batch)
        else:
            n = np.full(batch, stage)
        jn = self.rng.integers(0, self.aj.size, batch)   # post-decision states sampled on the nodes
        a = self.aj[jn]
        ti = self.rng.integers(0, self.tg.size, batch)
        R, G = sample_shocks(p, batch, self.rng)
        z1 = a * (p.Rf + self.tg[ti] * (R - p.Rf)) / G
        disc = p.beta * G ** (1 - g)
        tgt = np.empty(batch)
        last = n == p.N - 1
        tgt[last] = disc[last] * p.eps ** g * u(z1[last], g)
        nl = ~last
        tgt[nl] = disc[nl] * self._cont(n[nl] + 1, z1[nl] + p.dt)
        ok = np.isfinite(tgt)
        n, a, ti, tgt = n[ok], a[ok], ti[ok], tgt[ok]
        jn = jn[ok]
        Wf, Cf = self.W.reshape(-1), self.C.reshape(-1)
        flat = np.ravel_multi_index((n, jn, ti), self.W.shape)
        size = self.W.size
        m = np.bincount(flat, minlength=size)
        st = np.bincount(flat, weights=tgt, minlength=size)
        idx = np.nonzero(m)[0]
        c0 = Cf[idx]
        mean_t = st[idx] / m[idx]
        lam = 1.0 / (c0 + 0.5 * m[idx] + 1.0) ** self.omega
        lam_eff = np.where(c0 == 0, 1.0, 1.0 - (1.0 - lam) ** m[idx])
        Wf[idx] = Wf[idx] + lam_eff * (mean_t - Wf[idx])
        Cf[idx] = c0 + m[idx]
        self.samples += tgt.size

    def policy(self):
        g, dt = self.p.gamma, self.p.dt
        W = np.where(self.C > 0, self.W, -np.inf)
        wm = W.max(axis=2)

        def pol(n, z):
            z = np.atleast_1d(np.asarray(z, dtype=float))
            x = z + dt
            wc = self._interp_w(self.cand, wm[n])
            J = u((x[:, None] - self.cand[None, :]) / dt, g) * dt + wc[None, :]
            J = np.where(self.cand[None, :] < x[:, None], J, -np.inf)
            a = self.cand[J.argmax(axis=1)]
            j = np.clip(np.searchsorted(self.aj, a, side="right") - 1, 0, self.aj.size - 2)
            w1 = ((a - self.aj[j]) / (self.aj[j + 1] - self.aj[j]))[:, None]
            q = (1 - w1) * W[n, j] + w1 * W[n, j + 1]
            th = self.tg[q.argmax(axis=1)]
            return 1 - a / x, th
        return pol

    def train_backward(self, samples_per_stage, batch=16384, callback=None):
        """Backward sweep: learn stage N-1 first, then N-2, ... Targets at stage n use the
        (already learned, now frozen) stage n+1, so each node estimate is a plain sample mean."""
        omega_saved = self.omega
        self.omega = 1.0
        for n in range(self.p.N - 1, -1, -1):
            if n + 1 < self.p.N:
                self.refresh_V(stages=[n + 1])
            k = 0
            while k < samples_per_stage:
                self.step(batch=batch, stage=n)
                k += batch
            if callback is not None:
                callback(n)
        self.omega = omega_saved
