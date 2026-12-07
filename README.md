# CARE: Process-Aware Preference Modeling and Calibrated Judge Ranking for Computer-Use Agents

Official code and reproducibility package for the Stanford CS329H (Autumn 2026) final project:
*Beyond `Pass@1`: Process-Aware Preference Modeling and Calibrated Judge Ranking for Computer-Use Agents*.

- **Repository:** https://github.com/regulusv/care-agent-eval
- **Dependencies:** Python 3.10+ standard library only (`requirements.txt`). No GPU, pip install, or API key is required to reproduce all paper tables and figures.
- **Shipped LLM judge scores:** `data/judge/scores_qwen35_4b.jsonl` (2,598 order-balanced prompts, 0 nulls, scored on free-tier Colab T4 with `Qwen/Qwen3.5-4B`) is included in this repository and the code zip, and is required to rebuild the exact paper.

## Key findings

- **Dataset audit:** In `xlangai/computer-agent-arena`, `agent_arena_data.jsonl` copies agent 0's `human_eval_correctness` onto both runs across all 1,827 two-trajectory battles. We drop it and use per-agent grades from `sessions.csv` only.
- **H1 (Outcome gap):** 20.8% of decisive votes compare equally successful runs. On those ties, voters pick the shorter trajectory 64.8% of the time ($p = 1.3 \times 10^{-5}$). Across all decisive battles, comments on losers cite repetition or stalling 2.0x as often as comments on winners.
- **H2 (PA-BT):** Extending Chatbot Arena style control to trajectory features improves held-out vote prediction without correctness grades, and exploratorily breaks equal-success ties (55% to 64% accuracy) once voter grades are included. Personalization across the 17 heavy users shows no gain.
- **H3 (Proposition 1 + `Qwen/Qwen3.5-4B`):** Specializing PPI++ to finite-population Bradley--Terry ranking shows that judge-driven label savings depend on one quantity: the contrast-weighted squared residual correlation $\rho_w^2$ relative to BT. The analytical formula matches simulation within 0.4 percentage points across a synthetic sweep, predicts our open-weight `Qwen/Qwen3.5-4B` judge ($\rho_w^2 = 0.047$: 29.0% predicted vs. 28.9% [28.6, 29.1] observed), and explains why cheap process judges ($\rho_w^2 = 0$) save zero labels. With active sampling (APTC), `Qwen/Qwen3.5-4B` matches 30% uniform human labeling at 24.8% (tied with the zero-label rule judge at 24.9%), with gains limited to small budgets (2.5% to 10%) and uniform PPI.

## Quick verification and full reproduction

**1. Unit tests (~0.3 seconds, no download needed):**

```bash
python3 -m unittest discover -s tests
```

Runs all 42 unit tests covering vote decoding, feature extraction, BT fitting, APTC / PPI++ calibration, Proposition 1 contrast weights, and LLM judge loading.

**2. Fast smoke reproduction (~2 minutes, downloads 58 MB dataset):**

```bash
CARE_N_REP_H3=100 CARE_N_REP_SWEEP=100 CARE_N_REP=40 bash scripts/reproduce_all.sh
```

**3. Exact paper reproduction (13 min on 24 cores; ~35 min on an 8-core laptop):**

```bash
bash scripts/reproduce_all.sh
```

The script downloads the public dataset (58 MB), runs all 42 unit tests, rebuilds every JSON result in `results/`, regenerates `paper/generated/` (`numbers.tex`, tables, and plot CSVs), and compiles `paper/main.pdf` if `pdflatex` is installed. All randomness uses fixed seeds (`CARE_N_REP_H3=1000`, `CARE_N_REP_SWEEP=600`, `CARE_N_REP=200`).

Every empirical number in `paper/main.tex` comes from `paper/generated/numbers.tex` and the generated tables. The only hand-typed numbers are external dataset facts (screenshot archive size, AgentRewardBench count) and fixed design constants.

## Pipeline overview

| Step | Script | Output |
| :--- | :--- | :--- |
| Data download | `scripts/download_data.sh` | `data/raw/` |
| Tables and features | `scripts/build_tables.py` | `data/processed/{battles,trajectories}.csv` |
| H1 outcome gap | `scripts/h1_outcome_vs_vote.py` | `results/h1.json` |
| H1 comments and step-ratio curve | `scripts/h1_extras.py` | `results/h1_extras.json` |
| H2 PA-BT | `scripts/h2_pabt.py` | `results/h2.json` |
| H3 synthetic validation | `scripts/h3_synthetic.py` | `results/h3_synthetic.json` |
| H3 real battles | `scripts/h3_real.py` | `results/h3_real.json` |
| Proposition 1 check | `scripts/h3_theory_check.py` | `results/h3_theory.json` |
| Proposition 1 judge-noise sweep | `scripts/h3_sweep.py` | `results/h3_sweep.json` |
| Cross-fitted lambda check | `scripts/h3_crossfit.py` | `results/h3_crossfit.json` |
| Paper macros and tables | `scripts/make_paper_assets.py` | `paper/generated/` |

## Regenerating the LLM judge scores on free Colab

The repository already ships `data/judge/scores_qwen35_4b.jsonl` so you do not need a GPU to rebuild the paper. To regenerate the scores from scratch on a free Colab T4 (pinned packages in `colab/requirements-colab.txt`):

1. Run `python3 scripts/export_judge_prompts.py --decisive_only --traj_chars 8000 --out prompts_free.jsonl`.
2. Copy `data/judge/prompts_free.jsonl` and `colab/run_judge.py` to `MyDrive/care_judge/` on Google Drive.
3. Open `colab/care_judge.ipynb` on a free T4 runtime and select **Run all** (default model: `Qwen/Qwen3.5-4B`, Apache-2.0).
4. Place the resulting `scores_qwen35_4b.jsonl` in `data/judge/`, then rerun `scripts/h3_real.py`, `scripts/h3_theory_check.py`, `scripts/h3_crossfit.py`, and `scripts/make_paper_assets.py`. Without this file, the LLM judge macros in `paper/main.tex` are undefined and LaTeX fails.

## Data and audit notes

Source: [xlangai/computer-agent-arena](https://huggingface.co/datasets/xlangai/computer-agent-arena) (CC-BY-4.0). We use `sessions.csv` and `agent_arena_data.jsonl` and omit the 17 GB screenshot archives.

| File | Rows | Content |
| :--- | :--- | :--- |
| `sessions.csv` | 3,635 battles, 1,129 users | Two agents, one user, vote, per-agent `correctness`, optional `harmless`, `comment`, per-step `feedbacks` |
| `agent_arena_data.jsonl` | 4,641 trajectories | `task_id`, `instruction`, `human_eval_correctness`, `model`, steps with `thought` and `code` |

Join key: `agent_arena_data.task_id == sessions.agent{0,1}_conversation_id` (1,827 battles have both trajectories; 1,299 are decisive with both trajectories).

Vote encoding (`care/data.py`):

| `(agent0.win, agent1.win)` | Meaning | Count |
| :--- | :--- | :--- |
| `(1, 0)` / `(0, 1)` | Agent 0 / Agent 1 preferred | 1,373 / 1,181 |
| `(0.5, 0.5)` | Tie | 336 |
| `(-0.5, 1.5)` | Both bad (660 of 744 have both correctness 0) | 744 |

Audit caveats:

- `human_eval_correctness` in the jsonl equals `agent0 correctness > 0` for both agents across all 1,827 two-trajectory battles (`h1_outcome_vs_vote.py` verifies this under `jsonl_label_artifact`). We read per-agent `correctness` from `sessions.csv` only.
- `correctness` is graded by the same user who casts the pairwise vote.
- `harmless` tags cover only 935 agent runs (53 negative), and destructive shell commands appear in only 27 trajectories.
- One vote carries an unmapped `win` pair (`unknown`; 3,634 of 3,635 votes decode).

## Code layout

| Module | Purpose |
| :--- | :--- |
| `care/data.py` | Load and join the public release, decode votes and step labels |
| `care/features.py` | Parse `pyautogui` and computer-use actions, compute label-free process features |
| `care/bt.py` | Ridge logistic BT fit (Newton with Cholesky) and evaluation metrics |
| `care/aptc.py` | Convex PPI++ estimator, contrast-weighted $\lambda^\ast$ (Proposition 1), contrast-leverage active propensities, Horvitz--Thompson CIs |
| `care/h3sim.py` | Label-budget Monte Carlo simulation and paired bootstrap CIs |
| `care/judges.py` | Rule judge (0 labels), cross-fitted process judge (other users' votes), voter-grade oracle (non-deployable positive control), LLM score loader |
| `care/judge_prompt.py` | Order-balanced text prompt formatter for LLM judges |
| `colab/` | `run_judge.py` (vLLM with transformers fallback) and `care_judge.ipynb` |

## Process features (`care/features.py`)

All features use logged agent actions only and require no human labels.

| Feature | Definition |
| :--- | :--- |
| `n_steps` | Number of logged steps |
| `repeat_rate` | Share of consecutive state-changing actions repeating the previous action (clicks within 8 px) |
| `max_repeat_run` | Longest consecutive run of repeated actions |
| `idle_frac` | Share of steps with only cursor moves, waits, or screenshots |
| `n_destructive` | Typed or shell commands matching a destructive-command regex (`rm`, `del`, `Remove-Item`, `DROP TABLE`, `git push`, `sudo`, ...) |
| `asked_user` | Indicator for `call_user` action |

## License and attribution

Data: CC-BY-4.0, Computer Agent Arena (Wang et al., ICLR 2026). Code: authored for Stanford CS329H with an AI coding agent (see Appendix A of the paper for full AI disclosures). No external code is adapted.
