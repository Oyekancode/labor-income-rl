#!/usr/bin/env bash
# Reproduce every number, table and figure in the paper (about 1.5-2 hours on two CPU cores).
set -euo pipefail
cd "$(dirname "$0")/code"
python run_experiments.py e1 e2 e3 e4:floors e4:ql_u e4:ql_e e4:ql_b e4:pds_u e4:pds_b e5
python extra.py
python make_figs.py
cd ..
latexmk -pdf paper.tex
