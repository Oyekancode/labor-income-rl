"""Extra checks: welfare decomposition of the human-capital rule; large Monte Carlo check."""
import json, numpy as np, warnings
from lcrl import *
warnings.filterwarnings("ignore")
p = Params(); sol = solve_dp(p)

def hc_portfolio_rule(p, base):
    def pol(n, z):
        k, _ = base.policy(n, z)
        z = np.asarray(z, dtype=float); x = z + p.dt; a = (1 - k) * x
        h = human_capital_factor(p, n * p.dt)
        return k, np.clip(p.theta_M * (z + h) / np.maximum(a, 1e-12), 0, p.theta_max)
    return pol

def hc_consumption_opt_theta(p, base):
    hc = hc_rule(p)
    def pol(n, z):
        k, _ = hc(n, z)
        _, th = base.policy(n, z)   # optimal theta at the same z (approximation: theta* depends on savings)
        return k, th
    return pol

e3 = json.load(open("../results/e3_baseline.json"))
for name, pol in [("DP consumption + HC portfolio", hc_portfolio_rule(p, sol)),
                  ("HC consumption + DP portfolio", hc_consumption_opt_theta(p, sol))]:
    v = evaluate_policy(p, pol)
    l0 = float(ce_loss(v[0][0], sol.v[0][0], p.gamma)); l5 = float(ce_loss(np.interp(5, sol.zg, v[0]), np.interp(5, sol.zg, sol.v[0]), p.gamma))
    print(name, l0, l5)
    if name == "DP consumption + HC portfolio":
        e3["heuristics"][name] = dict(loss_z0=l0, loss_z5=l5)
    else:
        e3["hc_consumption_opt_theta"] = dict(loss_z0=l0, loss_z5=l5)
json.dump(e3, open("../results/e3_baseline.json", "w"), indent=1)

# large Monte Carlo in chunks
tots = []
for s in range(10):
    t, _, _ = simulate(p, sol.policy, n_paths=200_000, seed=100 + s)
    tots.append(t)
t = np.concatenate(tots)
e2 = json.load(open("../results/e2_validation.json"))
e2["mc"].update(mc_mean=float(t.mean()), mc_se=float(t.std() / np.sqrt(t.size)), mc_paths=int(t.size))
json.dump(e2, open("../results/e2_validation.json", "w"), indent=1)
print("MC", t.mean(), t.std() / np.sqrt(t.size), "dp", sol.v[0][0])
