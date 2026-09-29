"""Build figures (../figs) and LaTeX number/table snippets (../results) from results JSON."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "../results/"
F = "../figs/"
import os; os.makedirs(F, exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7"]   # validated categorical order
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "legend.frameon": False, "savefig.bbox": "tight"})


def load(name):
    with open(R + name + ".json") as f:
        return json.load(f)


def sci(x):
    e = int(np.floor(np.log10(x)))
    return f"${x / 10 ** e:.1f}\\times10^{{{e}}}$"


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


nums = {}
e1, e2, e3 = load("e1_merton"), load("e2_validation"), load("e3_baseline")

# ------------------------------------------------------------------ Merton
p1 = e1["path"]
t = np.array(p1["t"])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax[0].axhline(p1["theta_M"], color=C[0], ls="--", lw=1.2, label=r"continuous $\theta_M$")
ax[0].plot(t, np.full_like(t, p1["theta_dp"]), color=C[0], label="discrete DP")
for i, q in enumerate(p1["q"]):
    ax[0].plot(t, q["theta"], "o", ms=3.5, color=C[1], alpha=0.8, label="Q-learning" if i == 0 else None)
ax[0].set_xlabel("time (years)"); ax[0].set_ylabel(r"stock share $\theta$"); ax[0].set_ylim(0, 1.9)
ax[0].legend(loc="upper right", fontsize=7.5, ncol=1)
ax[1].plot(t, p1["kappa_dp"], color=C[0], label="discrete DP")
ax[1].plot(t, np.minimum(p1["cont_rate_dt"], 1.05), color=C[0], ls="--", lw=1.2, label=r"$\Delta t/f(t)$")
for i, q in enumerate(p1["q"]):
    ax[1].plot(t, q["kappa"], "o", ms=3.5, color=C[1], alpha=0.8, label="Q-learning" if i == 0 else None)
ax[1].set_yscale("log"); ax[1].set_xlabel("time (years)"); ax[1].set_ylabel(r"consumed fraction $\kappa$")
ax[1].legend(loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(F + "fig_merton.pdf"); plt.close(fig)

thq = np.concatenate([q["theta"] for q in p1["q"]])
nums["THM"] = f"{p1['theta_M']:.3f}"
nums["MQtheta"] = f"mean {thq.mean():.2f}, range {thq.min():.2f}--{thq.max():.2f}"
lq = np.array([q["loss"] for q in p1["q"]]); lc = np.array([q["loss_consumption_only"] for q in p1["q"]])
nums["MQloss"] = f"{pct(lq.min())}--{pct(lq.max())}"
nums["MQlossC"] = f"{pct(lc.min())}--{pct(lc.max())}"
rows = []
for k, v in e1.items():
    if k == "path":
        continue
    dt = float(k.split("=")[1])
    lab = {1.0: "1", 0.25: "1/4"}.get(round(dt, 4), "1/12")
    rows.append(f"$\\Delta t={lab}$ & {v['theta_dp']:.4f} & {v['kappa0_over_dt']:.4f} \\\\")
tab = ["\\begin{table}[t]\\centering\\small",
       "\\caption{Merton problem without income ($T=20$, $\\varepsilon=10^{-6}$): discrete-time DP against the continuous-time solution. $\\kappa_0/\\Delta t$ is the initial consumption rate.}\\label{tab:merton}",
       "\\begin{tabular}{lcc}\\toprule", " & stock share $\\theta$ & $\\kappa_0/\\Delta t$\\\\\\midrule", *rows,
       f"continuous time (\\cref{{prop:merton}}) & {p1['theta_M']:.4f} & {e1['dt=1.0000']['cont_rate0']:.4f}\\\\",
       "\\bottomrule\\end{tabular}\\end{table}"]
open(R + "tab_merton.tex", "w").write("\n".join(tab))

# ------------------------------------------------------------------ validation
g = e2["grid"]
vals = np.array([r["v0"] for r in g])
nums["GRIDtol"] = f"${np.ptp(vals) / abs(vals.mean()):.1e}$".replace("e-0", "\\times10^{-").replace("$", "$", 1)
tol = np.ptp(vals) / abs(vals.mean())
e = int(np.floor(np.log10(tol))); m = tol / 10 ** e
nums["GRIDtol"] = f"${m:.1f}\\times10^{{{e}}}$"
mc = e2["mc"]
nums["MCse"] = f"{abs(mc['mc_mean'] - mc['v_dp']) / mc['mc_se']:.1f}"
nums["MCpaths"] = f"{mc.get('mc_paths', 400000):,}".replace(",", "{,}")
rows = [f"{r['nz']} & $9\\times9$ & {r['v0']:.4f} & {r['v5']:.4f} & {r['sec']:.0f}\\\\".replace("$9\\times9$", f"${r['nq']}\\times{r['nq']}$") for r in g]
tab = ["\\begin{table}[t]\\centering\\small",
       "\\caption{Convergence of the DP reference (baseline). $v_0(z)$ is the normalized value at age 25; last row: Monte Carlo value of the DP policy.}\\label{tab:grid}",
       "\\begin{tabular}{ccccc}\\toprule", "$z$-grid points & quadrature & $v_0(0)$ & $v_0(5)$ & seconds\\\\\\midrule", *rows,
       f"\\multicolumn{{2}}{{c}}{{policy evaluation (301, $9\\times9$)}} & {mc['v_eval']:.4f} & & \\\\",
       f"\\multicolumn{{2}}{{c}}{{Monte Carlo, {nums['MCpaths']} paths}} & {mc['mc_mean']:.3f} ({mc['mc_se']:.3f}) & & \\\\",
       "\\bottomrule\\end{tabular}\\end{table}"]
open(R + "tab_grid.tex", "w").write("\n".join(tab))

hc = e2["hc_limit"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for i, (n, lab) in enumerate([("0", "25"), ("20", "45"), ("35", "60")]):
    d = hc[n]; z = np.array(d["z"])
    ax[0].plot(z, d["theta_dp"], color=C[i], label=f"DP, age {lab}")
    ax[0].plot(z, np.minimum(d["theta_hc_raw"], 1.6), color=C[i], ls=":", lw=1.2)
    ax[1].plot(z, d["c_dp"], color=C[i], label=f"DP, age {lab}")
    ax[1].plot(z, d["c_hc"], color=C[i], ls="--", lw=1.2)
ax[0].set_ylim(0, 1.6); ax[0].set_xlabel(r"wealth/income $z$"); ax[0].set_ylabel(r"stock share $\theta$")
ax[0].plot([], [], color=INK2, ls=":", label="HC closed form"); ax[0].legend(fontsize=7.5, loc="upper right")
ax[1].set_xlabel(r"wealth/income $z$"); ax[1].set_ylabel(r"consumption/income $c/Y$")
ax[1].plot([], [], color=INK2, ls="--", label="HC closed form (truncated)"); ax[1].legend(fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig(F + "fig_hclimit.pdf"); plt.close(fig)

# ------------------------------------------------------------------ baseline policies & profiles
nums["EPS"] = f"{e3['eps']:.2f}"
pol = e3["policy"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for i, (n, lab) in enumerate([("0", "25"), ("10", "35"), ("20", "45"), ("30", "55"), ("39", "64")]):
    d = pol[n]
    ax[0].plot(d["z"], d["theta"], color=C[i], label=f"age {lab}")
    ax[1].plot(d["z"], d["c"], color=C[i], label=f"age {lab}")
ax[0].axhline(e3["theta_M"], color=INK2, ls="--", lw=1); ax[0].text(38, e3["theta_M"] + 0.03, r"$\theta_M$", ha="right", color=INK2)
ax[0].set_xlabel(r"wealth/income $z$"); ax[0].set_ylabel(r"stock share $\theta^*$"); ax[0].set_ylim(0, 1.08)
ax[0].legend(fontsize=7.5, loc="lower left")
ax[1].set_xlabel(r"wealth/income $z$"); ax[1].set_ylabel(r"consumption/income $c^*/Y$")
fig.tight_layout(); fig.savefig(F + "fig_policy.pdf"); plt.close(fig)

prof = e3["profile"]
ages = 25 + np.arange(len(prof["theta"]["mean"]))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for a, key, lab in zip(ax, ["theta", "z", "c_over_y"], ["equity share", "wealth/income", "consumption/income"]):
    a.fill_between(ages, prof[key]["pct"]["10"], prof[key]["pct"]["90"], color=C[0], alpha=0.18, lw=0)
    a.plot(ages, prof[key]["mean"], color=C[0])
    a.set_xlabel("age"); a.set_title(lab, fontsize=9, color=INK)
ax[0].set_ylim(0, 1.05)
fig.tight_layout(); fig.savefig(F + "fig_profile.pdf"); plt.close(fig)
nums["PROFpaths"] = "100{,}000"
nums["THtwentyfive"] = pct(prof["theta"]["mean"][0], 0)
nums["THsixtyfour"] = pct(prof["theta"]["mean"][-1], 0)
nums["ZNmed"] = f"{prof['zN']['pct']['50']:.1f}"

hs = e3["heuristics"]
names = {"Human-capital rule (projected)": "Human-capital rule, truncated (\\cref{prop:hc})",
         "DP consumption + HC portfolio": "Optimal consumption + human-capital portfolio",
         "DP consumption + constant theta_M": "Optimal consumption + constant $\\theta_M$",
         "DP consumption + (100-age)% stocks": "Optimal consumption + $(100-\\text{age})\\%$ stocks",
         "DP consumption + 100% stocks": "Optimal consumption + 100\\% stocks"}
rows = [f"{names[k]} & {pct(v['loss_z0'], 2)} & {pct(v['loss_z5'], 2)}\\\\" for k, v in hs.items()]
tab = ["\\begin{table}[t]\\centering\\small",
       "\\caption{Consumption-equivalent welfare loss of simple rules relative to the DP policy (baseline).}\\label{tab:heur}",
       "\\begin{tabular}{lcc}\\toprule", "rule & $\\ell(\\cdot;z_0=0)$ & $\\ell(\\cdot;z_0=5)$\\\\\\midrule", *rows,
       "\\bottomrule\\end{tabular}\\end{table}"]
open(R + "tab_heur.tex", "w").write("\n".join(tab))
nums["HCloss"] = pct(hs["Human-capital rule (projected)"]["loss_z0"])
nums["THMloss"] = pct(hs["DP consumption + constant theta_M"]["loss_z0"])
nums["AGEloss"] = pct(hs["DP consumption + (100-age)% stocks"]["loss_z0"])
nums["ONEloss"] = pct(hs["DP consumption + 100% stocks"]["loss_z0"])
if "DP consumption + HC portfolio" in hs:
    nums["HCPloss"] = pct(hs["DP consumption + HC portfolio"]["loss_z0"], 2)

# ------------------------------------------------------------------ learning
floors = load("e4_floors")
nums["TABfloor"] = pct(floors["tabular_floor"][0], 2)
nums["PDSfloor"] = pct(floors["pds_floor"][0], 2)
meth = [("ql_u", "QL-U (tabular, uniform stages)"), ("ql_e", "QL-E (tabular, episodic $\\epsilon$-greedy)"),
        ("ql_b", "QL-B (tabular, backward sweep)"), ("pds_u", "PDS-U (post-decision, uniform stages)"),
        ("pds_b", "PDS-B (post-decision, backward sweep)")]
short = {"ql_u": "QL-U", "ql_e": "QL-E", "ql_b": "QL-B", "pds_u": "PDS-U", "pds_b": "PDS-B"}
fig, ax = plt.subplots(figsize=(6.2, 3.4))
rows = []
for i, (m, lab) in enumerate(meth):
    try:
        d = load("e4_" + m)
    except FileNotFoundError:
        continue
    seeds = [np.array(d[k]) for k in d if k.startswith("seed")]
    L = min(len(s) for s in seeds)
    S = np.array([s[:L] for s in seeds])
    x = S[0, :, 0]; y = S[:, :, 1]
    mk = ["o", "s", "^", "D", "v"][i]
    ls = ["-", "-", "-", "--", "--"][i]
    for s in S:
        ax.plot(s[:, 0], s[:, 1], mk, ms=2.2, color=C[i], alpha=0.3)
    ax.plot(x, y.mean(0), color=C[i], ls=ls, marker=mk, ms=4, label=short[m])
    j = int(np.argmin(y.mean(0)))
    fin = y[:, -1]
    rows.append(f"{lab} & {sci(x[-1])} & {pct(fin.mean(), 2)} $\\pm$ {pct(fin.std(ddof=1), 2)} & {pct(y[:, -1].min(), 2)} & {S[:, -1, 3].mean():.0f}\\\\")
    nums[short[m].replace("-", "") + "best"] = pct(fin.mean(), 1)
    nums[short[m].replace("-", "") + "samples"] = sci(x[-1])
    if m == "pds_b":
        nums["PDSBfactor"] = f"{fin.mean() / floors['pds_floor'][0]:.0f}"
ax.axhline(floors["tabular_floor"][0], color=INK2, ls="--", lw=0.9)
ax.text(1.2e4, floors["tabular_floor"][0] * 1.15, ha="left", s= "DP policy on tabular grid", color=INK2, fontsize=7.5)
ax.axhline(floors["pds_floor"][0], color=INK2, ls=":", lw=0.9)
ax.text(9e8, floors["pds_floor"][0] * 1.12, ha="right", s= "DP policy on post-decision grid", color=INK2, fontsize=7.5)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("simulated transitions")
ax.set_ylabel(r"welfare loss $\ell(\cdot\,;0)$"); ax.legend(fontsize=8, ncol=1, loc="lower left")
fig.tight_layout(); fig.savefig(F + "fig_learning.pdf"); plt.close(fig)
tab = ["\\begin{table}[t]\\centering\\small",
       "\\caption{Learners at their largest sample budget (three seeds). Loss is $\\ell(\\cdot;0)$, mean $\\pm$ s.d.; time is wall-clock seconds per seed on two CPU cores.}\\label{tab:rl}",
       "\\begin{tabular}{lcccc}\\toprule", "method & transitions & loss & best seed & time (s)\\\\\\midrule", *rows,
       f"\\midrule\\multicolumn{{2}}{{l}}{{DP policy projected on tabular grid}} & {pct(floors['tabular_floor'][0], 2)} & & \\\\",
       f"\\multicolumn{{2}}{{l}}{{DP policy projected on post-decision grid}} & {pct(floors['pds_floor'][0], 2)} & & \\\\",
       "\\bottomrule\\end{tabular}\\end{table}"]
open(R + "tab_rl.tex", "w").write("\n".join(tab))

pb = load("e4_pds_b")["pds_policy"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for i, (n, lab) in enumerate([("0", "25"), ("20", "45"), ("39", "64")]):
    d = pb[n]; z = np.array(d["z"]); ref = pol[n] if n in pol else None
    ax[0].plot(z, d["theta"], color=C[i], lw=1.2, drawstyle="steps-mid", label=f"PDS-B, age {lab}")
    ax[1].plot(z, np.array(d["kappa"]) * (z + 1), color=C[i], lw=1.2, label=f"PDS-B, age {lab}")
    if ref is not None:
        ax[0].plot(ref["z"], ref["theta"], color=C[i], ls="--", lw=1.2)
        ax[1].plot(ref["z"], ref["c"], color=C[i], ls="--", lw=1.2)
ax[0].set_xlabel(r"wealth/income $z$"); ax[0].set_ylabel(r"stock share $\theta$"); ax[0].set_ylim(0, 1.08)
ax[1].legend(fontsize=7.5, loc="upper left")
ax[1].plot([], [], color=INK2, ls="--", label="DP reference")
ax[1].legend(fontsize=7.5, loc="upper left")
ax[1].set_xlabel(r"wealth/income $z$"); ax[1].set_ylabel(r"consumption/income $c/Y$")
fig.tight_layout(); fig.savefig(F + "fig_learned.pdf"); plt.close(fig)

# ------------------------------------------------------------------ sensitivity
try:
    sens = load("e5_sensitivity")
    rows = [f"{r['rho']:.1f} & {r['sigma_y']:.2f} & {pct(r['theta25'], 0)} & {pct(r['theta45'], 0)} & {pct(r['theta64'], 0)} & {r['zN_median']:.1f} & {pct(r['loss_hc'], 1)} & {pct(r['loss_pds'], 2)}\\\\"
            for r in sens]
    tab = ["\\begin{table}[t]\\centering\\small",
           "\\caption{Sensitivity to income risk. Mean equity share along simulated optimal paths at ages 25, 45, 64 (at 64 only one year of financial risk remains, so the share equals the one-period Merton share); median wealth/income at retirement; welfare loss ($z_0=0$) of the truncated human-capital rule and of PDS-B ($4.2\\times10^7$ transitions, one seed).}\\label{tab:sens}",
           "\\begin{tabular}{cccccccc}\\toprule",
           "$\\rho$ & $\\sigma_y$ & $\\bar\\theta_{25}$ & $\\bar\\theta_{45}$ & $\\bar\\theta_{64}$ & $z_{65}$ (median) & loss HC rule & loss PDS-B\\\\\\midrule",
           *rows, "\\bottomrule\\end{tabular}\\end{table}"]
    open(R + "tab_sens.tex", "w").write("\n".join(tab))
except FileNotFoundError:
    open(R + "tab_sens.tex", "w").write("")

with open(R + "numbers.tex", "w") as f:
    for k, v in nums.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(nums)
