"""Run all experiments; results go to ../results/*.json.  Usage: python run_experiments.py e1 e2 ..."""
import json, sys, time, warnings
import numpy as np
from lcrl import *

warnings.filterwarnings("ignore")
OUT = "../results/"
import os; os.makedirs(OUT, exist_ok=True)


def dump(name, obj):
    with open(OUT + name + ".json", "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: np.asarray(x).tolist())


def loss_at(v, sol, z0=0.0):
    return float(ce_loss(np.interp(z0, sol.zg, v[0]), np.interp(z0, sol.zg, sol.v[0]), sol.p.gamma))


# ---------------------------------------------------------------- E1: Merton sanity check
def e1():
    res = {}
    base = Params()
    for dt in [1.0, 0.25, 1 / 12]:
        p = Params(T=20.0, dt=dt, eps=1e-6)
        th, kap = merton_discrete_dp(p, p.eps)
        f0 = float(merton_f(p, 0.0, p.T, p.eps))
        res[f"dt={dt:.4f}"] = dict(theta_dp=th, kappa0_over_dt=kap[0] / dt, cont_rate0=1 / f0)
    p = Params(T=20.0, dt=1.0, eps=1e-6)
    th_dp, kap_dp = merton_discrete_dp(p, p.eps)
    t = np.arange(p.N) * p.dt
    qs = []
    for seed in range(3):
        th_q, k_q = merton_q_learning(p, p.eps, n_iter=3000, batch=8192, seed=seed)
        m_q = merton_policy_value(p, p.eps, th_q, k_q)
        m_opt = merton_policy_value(p, p.eps, np.full(p.N, th_dp), kap_dp)
        m_thM = merton_policy_value(p, p.eps, np.full(p.N, th_dp), k_q)   # Q consumption, exact theta
        qs.append(dict(theta=th_q, kappa=k_q, loss=float(ce_loss(m_q, m_opt, p.gamma)),
                       loss_consumption_only=float(ce_loss(m_thM, m_opt, p.gamma))))
    res["path"] = dict(t=t, theta_M=p.theta_M, theta_dp=th_dp, kappa_dp=kap_dp,
                       cont_rate_dt=p.dt / merton_f(p, t, p.T, p.eps), q=qs)
    dump("e1_merton", res)
    print("E1 done", {k: v for k, v in res.items() if k != "path"})


# ---------------------------------------------------------------- E2: DP validation
def e2():
    res = {}
    p = Params()
    rows = []
    for nz, nq in [(151, 7), (301, 9), (601, 9), (301, 13)]:
        t0 = time.time()
        sol = solve_dp(p, zg=z_grid(n=nz), n_nodes=nq)
        rows.append(dict(nz=nz, nq=nq, v0=float(sol.v[0][0]), v5=float(np.interp(5, sol.zg, sol.v[0])),
                         theta00=float(sol.theta[0][0]), kappa00=float(sol.kappa[0][0]), sec=time.time() - t0))
    res["grid"] = rows
    sol = solve_dp(p)
    ve = evaluate_policy(p, sol.policy)
    tot, _, _ = simulate(p, sol.policy, n_paths=400_000, seed=1)
    res["mc"] = dict(v_dp=float(sol.v[0][0]), v_eval=float(ve[0][0]), mc_mean=float(tot.mean()),
                     mc_se=float(tot.std() / np.sqrt(tot.size)))
    # near-deterministic income: compare with the human-capital closed form where constraints slack
    pd = Params(sigma_y=1e-3)
    sd = solve_dp(pd)
    hc = hc_rule(pd)
    zz = np.linspace(0.0, 100.0, 201)
    comp = {}
    for n in [0, 20, 35]:
        k_dp, th_dp = sd.policy(n, zz)
        k_hc, th_hc = hc(n, zz)
        # unconstrained HC stock share (before truncation) for reference
        t = n * pd.dt
        h = human_capital_factor(pd, t)
        a_hc = (1 - k_hc) * (zz + pd.dt)
        th_hc_raw = pd.theta_M * (zz + h) / np.maximum(a_hc, 1e-12)
        comp[n] = dict(z=zz, theta_dp=th_dp, theta_hc=th_hc, theta_hc_raw=th_hc_raw,
                       c_dp=k_dp * (zz + pd.dt) / pd.dt, c_hc=k_hc * (zz + pd.dt) / pd.dt)
    res["hc_limit"] = comp
    dump("e2_validation", res)
    print("E2 done", res["grid"], res["mc"])


# ---------------------------------------------------------------- E3: baseline policies, heuristics
def age_rule(p, base_sol):
    def pol(n, z):
        k, _ = base_sol.policy(n, z)
        age = 25 + n * p.dt
        return k, np.full_like(np.asarray(z, dtype=float), np.clip((100 - age) / 100, 0, 1))
    return pol


def e3():
    p = Params()
    sol = solve_dp(p)
    res = dict(params=p.__dict__, theta_M=p.theta_M, eps=p.eps)
    zz = np.linspace(0, 40, 161)
    res["policy"] = {n: dict(z=zz, kappa=sol.policy(n, zz)[0], theta=sol.policy(n, zz)[1],
                             c=sol.policy(n, zz)[0] * (zz + p.dt) / p.dt) for n in [0, 10, 20, 30, 39]}
    tot, rec, zN = simulate(p, sol.policy, n_paths=100_000, seed=2)
    qs = [10, 25, 50, 75, 90]
    res["profile"] = {k: dict(mean=rec[k].mean(1), pct={q: np.percentile(rec[k], q, axis=1) for q in qs})
                      for k in ("z", "theta", "c_over_y")}
    res["profile"]["zN"] = dict(mean=float(zN.mean()), pct={q: float(np.percentile(zN, q)) for q in qs})
    rules = {"Human-capital rule (projected)": hc_rule(p),
             "DP consumption + constant theta_M": fixed_theta_rule(p, sol, p.theta_M),
             "DP consumption + 100% stocks": fixed_theta_rule(p, sol, 1.0),
             "DP consumption + (100-age)% stocks": age_rule(p, sol)}
    res["heuristics"] = {}
    for name, pol in rules.items():
        v = evaluate_policy(p, pol)
        res["heuristics"][name] = dict(loss_z0=loss_at(v, sol, 0.0), loss_z5=loss_at(v, sol, 5.0))
    dump("e3_baseline", res)
    print("E3 done", res["heuristics"])


# ---------------------------------------------------------------- E4: RL comparison
def e4(which):
    p = Params()
    sol = solve_dp(p)
    out = {}

    def ev(pol):
        v = evaluate_policy(p, pol)
        return loss_at(v, sol, 0.0), loss_at(v, sol, 5.0)

    if which == "floors":
        mid = np.sqrt(np.maximum(Z_EDGES[:-1], 0.05) * Z_EDGES[1:]); mid[0] = 0.1
        def snap(n, z):
            b = np.clip(np.searchsorted(Z_EDGES, z, side="right") - 1, 0, len(Z_EDGES) - 2)
            k, th = sol.policy(n, mid[b])
            k = KAPPA_GRID[np.abs(KAPPA_GRID[None, :] - np.atleast_1d(k)[:, None]).argmin(1)]
            th = THETA_GRID[np.abs(THETA_GRID[None, :] - np.atleast_1d(th)[:, None]).argmin(1)]
            return k, th
        out["tabular_floor"] = ev(snap)
        ag = PDSAgent(p, n_x=151, n_cand=1201)
        R, G, Wq = quadrature(p)
        for n in range(p.N):
            Vn1 = sol.value_fn(n + 1)
            zp = ag.aj[:, None, None] * (p.Rf + ag.tg[None, :, None] * (R - p.Rf)) / G
            ag.W[n] = p.beta * (Vn1(zp) * Wq * G ** (1 - p.gamma)).sum(-1)
        ag.C[:] = 1
        out["pds_floor"] = ev(ag.policy())
    for seed in range(3):
        rows = []
        t0 = time.time()
        if which == "ql_u":
            ag = QAgent(p, seed=seed)
            checkpoints = {int(round(2 ** e)) for e in np.arange(4, 13.6, 0.5)}
            for i in range(1, max(checkpoints) + 1):
                ag.step_generative()
                if i in checkpoints:
                    rows.append((ag.samples, *ev(ag.policy()), time.time() - t0))
        elif which == "ql_e":
            ag = QAgent(p, seed=seed)
            checkpoints = {int(round(2 ** e)) for e in np.arange(0, 10.6, 0.5)}
            for i in range(1, max(checkpoints) + 1):
                ag.episode_batch(n_eps=8192, eps_greedy=0.1)
                if i in checkpoints:
                    rows.append((ag.samples, *ev(ag.policy()), time.time() - t0))
        elif which == "ql_b":
            for k in [2, 4, 8, 16, 32, 64, 128, 256]:
                ag = QAgent(p, seed=seed)
                ag.train_backward(65536 * k)
                rows.append((ag.samples, *ev(ag.policy()), time.time() - t0))
        elif which == "pds_u":
            ag = PDSAgent(p, seed=seed, n_x=151, n_cand=1201)
            checkpoints = {int(round(2 ** e)) for e in np.arange(2, 11.1, 0.5)}
            for i in range(1, max(checkpoints) + 1):
                ag.step(batch=65536)
                if i in checkpoints:
                    rows.append((ag.samples, *ev(ag.policy()), time.time() - t0))
        elif which == "pds_b":
            for k in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
                ag = PDSAgent(p, seed=seed, n_x=151, n_cand=1201)
                ag.train_backward(16384 * k)
                rows.append((ag.samples, *ev(ag.policy()), time.time() - t0))
                if seed == 0 and k == 256:
                    pol = ag.policy()
                    zz = np.linspace(0, 40, 161)
                    out["pds_policy"] = {n: dict(z=zz, kappa=pol(n, zz)[0], theta=pol(n, zz)[1])
                                         for n in [0, 20, 39]}
        else:
            break
        out[f"seed{seed}"] = rows
        print(which, seed, rows[-1], flush=True)
    dump(f"e4_{which}", out)


# ---------------------------------------------------------------- E5: sensitivity
def e5():
    rows = []
    for rho in [0.0, 0.3]:
        for sy in [0.05, 0.10, 0.15, 0.20]:
            p = Params(sigma_y=sy, rho=rho)
            sol = solve_dp(p)
            _, rec, zN = simulate(p, sol.policy, n_paths=50_000, seed=3)
            v_hc = evaluate_policy(p, hc_rule(p))
            ag = PDSAgent(p, seed=0, n_x=151, n_cand=1201)
            ag.train_backward(16384 * 64)
            v_rl = evaluate_policy(p, ag.policy())
            rows.append(dict(rho=rho, sigma_y=sy,
                             theta25=float(rec["theta"][0].mean()), theta45=float(rec["theta"][20].mean()),
                             theta64=float(rec["theta"][39].mean()), zN_median=float(np.median(zN)),
                             loss_hc=loss_at(v_hc, sol), loss_pds=loss_at(v_rl, sol)))
            print(rows[-1], flush=True)
    dump("e5_sensitivity", rows)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a.startswith("e4:"):
            e4(a.split(":")[1])
        else:
            globals()[a]()
