#!/usr/bin/env bash
# Reproduce every number, table, and figure in the paper from the public data.
# Runtime: about 13 minutes with 24 worker processes, about 35 minutes on an 8-core laptop with
# CARE_WORKERS=8 (Python >= 3.10, no third-party packages).
# H3 uses 1,000 seeds per budget (CARE_N_REP_H3) and 600 for the Proposition 1 sweep (CARE_N_REP_SWEEP).
# Needs data/judge/scores_qwen35_4b.jsonl (shipped with the repo and code zip; regenerate with colab/).
set -euo pipefail
cd "$(dirname "$0")/.."
export CARE_N_REP="${CARE_N_REP:-200}"            # cross-fit sensitivity check
export CARE_N_REP_H3="${CARE_N_REP_H3:-1000}"     # H3 synthetic and real label-budget simulations
export CARE_N_REP_SWEEP="${CARE_N_REP_SWEEP:-600}" # Proposition 1 judge-noise sweep
export CARE_WORKERS="${CARE_WORKERS:-24}"

step() { printf '\n== %s ==\n' "$1"; }

step "download data (58 MB)";            [ -f data/raw/sessions.csv ] || bash scripts/download_data.sh
step "unit tests";                       python3 -m unittest discover -s tests
step "build tables";                     python3 scripts/build_tables.py
step "H1";                               python3 scripts/h1_outcome_vs_vote.py > /dev/null
step "H1 extras (comments, curve)";      python3 scripts/h1_extras.py > /dev/null
step "H2";                               python3 scripts/h2_pabt.py > /dev/null
step "H3 synthetic";                     python3 scripts/h3_synthetic.py
step "H3 real";                          python3 scripts/h3_real.py
step "H3 Proposition 1 check";           python3 scripts/h3_theory_check.py
step "H3 Proposition 1 sweep";           python3 scripts/h3_sweep.py
step "H3 cross-fit lambda";              python3 scripts/h3_crossfit.py
step "judge prompts (for Colab)";        python3 scripts/export_judge_prompts.py --decisive_only --traj_chars 8000 --out prompts_free.jsonl > /dev/null
step "paper assets";                     python3 scripts/make_paper_assets.py
if command -v pdflatex > /dev/null; then
  step "paper PDF"
  (cd paper && pdflatex -interaction=nonstopmode main.tex > /dev/null && bibtex main > /dev/null \
     && pdflatex -interaction=nonstopmode main.tex > /dev/null && pdflatex -interaction=nonstopmode main.tex > /dev/null \
     && pdflatex -interaction=nonstopmode main.tex > /dev/null)
  echo "paper/main.pdf"
fi
