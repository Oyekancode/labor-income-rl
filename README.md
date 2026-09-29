# Q-Learning for Life-Cycle Consumption and Investment with Unspanned Labor Income

Code, results and LaTeX source for the paper

> Oluwadamilola Adeniyi Oyekan (The University of Texas at Dallas).
> *Q-Learning for Life-Cycle Consumption and Investment with Unspanned Labor Income: A Benchmark Against Dynamic Programming.* Working paper, September 2026.

The paper benchmarks sample-based reinforcement learning against a high-accuracy numerical reference policy for a life-cycle consumption-investment problem. The investor receives labor income that cannot be hedged in the market and faces borrowing and short-sale constraints. CRRA scale invariance reduces the problem to one state variable, the wealth-to-income ratio. That reduction makes it possible to compute the reference policy by dynamic programming (DP) and to score every learned policy by its consumption-equivalent welfare loss.

## Main results (baseline calibration, three seeds)

| Method | Welfare loss vs DP | Simulated transitions |
|---|---|---|
| Tabular Q-learning, ages sampled uniformly (QL-U) | 10.37% ± 0.89% | 7.6 × 10⁸ |
| Tabular Q-learning, episodic ε-greedy (QL-E) | 19.58% ± 0.67% | 4.7 × 10⁸ |
| Tabular Q-learning, backward sweep over ages (QL-B) | 2.24% ± 0.16% | 6.7 × 10⁸ |
| Post-decision Q-learning, ages sampled uniformly (PDS-U) | 5.65% ± 1.31% | 1.3 × 10⁸ |
| Post-decision Q-learning, backward sweep (PDS-B) | 0.78% ± 0.08% | 1.7 × 10⁸ |

The source for these figures is `results/tab_rl.tex`, which is generated from `results/e4_*.json`.

## Repository layout

| Path | Contents |
|---|---|
| `code/lcrl.py` | Model, DP reference solver, policy evaluation, heuristic rules, tabular Q-learning (`QAgent`), post-decision Q-learning (`PDSAgent`), no-income Merton utilities |
| `code/run_experiments.py` | Experiments E1–E5; writes `results/*.json` |
| `code/extra.py` | Welfare decomposition of the human-capital rule; 2,000,000-path Monte Carlo check |
| `code/make_figs.py` | Figures (`figs/*.pdf`) and LaTeX tables and numbers (`results/*.tex`) |
| `paper.tex`, `refs.bib` | Paper source; every number in the text is read from `results/numbers.tex` |
| `paper.pdf` | Compiled paper |
| `results/` | All experiment outputs used in the paper |
| `figs/` | All figures used in the paper |

## Reproducing the paper

Requires Python 3.10+ and a LaTeX installation with `latexmk`.

```bash
pip install -r requirements.txt
./reproduce.sh
```

A full run takes about 1.5 to 2 hours on two CPU cores; tabular Q-learning takes most of it. Random seeds are fixed. You can also run single experiments from `code/`:

```bash
cd code
python run_experiments.py e1          # Merton sanity check (about 10 s)
python run_experiments.py e2 e3       # DP validation, optimal policies and rules of thumb
python run_experiments.py e4:pds_b    # post-decision learner, backward sweep (about 3 min)
python make_figs.py                   # rebuild figures and tables from results/
```

## Minimal example

```python
from lcrl import Params, solve_dp, PDSAgent, evaluate_policy, ce_loss

p = Params()                       # baseline calibration (Table 1 of the paper)
sol = solve_dp(p)                  # DP reference, about 12 s
agent = PDSAgent(p, n_x=151, n_cand=1201, seed=0)
agent.train_backward(16384 * 64)   # 4.2e7 simulated transitions
v = evaluate_policy(p, agent.policy())
print("welfare loss at z0=0:", ce_loss(v[0][0], sol.v[0][0], p.gamma))
```

## Citation

See `CITATION.cff`.

## License

MIT (see `LICENSE`).
