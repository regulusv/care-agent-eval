# CARE: process-aware preference modeling and calibrated judge ranking for computer-use agents

Code for the Stanford CS329H (Autumn 2026) final project *Beyond Pass@1: Process-Aware Preference Modeling and Calibrated Judge Ranking for Computer-Use Agents*.

Repository: https://github.com/regulusv/care-agent-eval

The pipeline uses only the Python standard library (Python 3.10 or later, see `requirements.txt`). It needs no GPU and no API key. The LLM judge scores used in the paper ship with the repository and the code zip as `data/judge/scores_qwen35_4b.jsonl` (free Colab T4 run of `Qwen/Qwen3.5-4B`). This file is required to rebuild the exact paper. To regenerate it, use `colab/` (pinned versions in `colab/requirements-colab.txt`).

## Reproduce everything

```bash
bash scripts/reproduce_all.sh
```

The script downloads the data (58 MB), runs the unit tests, rebuilds every result in `results/`, regenerates `paper/generated/`, and compiles `paper/main.pdf` if `pdflatex` is installed. It took 13 minutes with 24 worker processes (`CARE_WORKERS`) on a 64-core machine; on an 8-core laptop (`CARE_WORKERS=8`) expect about 35 minutes. All randomness uses fixed seeds. H3 uses 1,000 seeds per budget (`CARE_N_REP_H3`), the Proposition 1 sweep 600 (`CARE_N_REP_SWEEP`), and the cross-fit check 200 (`CARE_N_REP`). Set `CARE_N_REP_H3=100 CARE_N_REP_SWEEP=100 CARE_N_REP=40` for a quick run.

| Step | Script | Output |
| :--- | :--- | :--- |
| Data download | `scripts/download_data.sh` | `data/raw/` |
| Tables and features | `scripts/build_tables.py` | `data/processed/{battles,trajectories}.csv` |
| H1 outcome gap | `scripts/h1_outcome_vs_vote.py` | `results/h1.json` |
| H1 comments and step-ratio curve | `scripts/h1_extras.py` | `results/h1_extras.json` |
| H2 PA-BT | `scripts/h2_pabt.py` | `results/h2.json` |
| H3 synthetic check | `scripts/h3_synthetic.py` | `results/h3_synthetic.json` |
| H3 real battles | `scripts/h3_real.py` | `results/h3_real.json` |
| Proposition 1 check | `scripts/h3_theory_check.py` | `results/h3_theory.json` |
| Proposition 1 judge-noise sweep | `scripts/h3_sweep.py` | `results/h3_sweep.json` |
| Cross-fitted lambda | `scripts/h3_crossfit.py` | `results/h3_crossfit.json` |
| Paper numbers | `scripts/make_paper_assets.py` | `paper/generated/` |

Every result in the paper comes from `paper/generated/numbers.tex` and the generated tables. The only numbers typed in `main.tex` are facts about external datasets (screenshot archive size, AgentRewardBench size) and design constants.

## Regenerating the LLM judge scores on free Colab

1. Run `python3 scripts/export_judge_prompts.py --decisive_only --traj_chars 8000 --out prompts_free.jsonl`.
2. Copy `data/judge/prompts_free.jsonl` and `colab/run_judge.py` to `MyDrive/care_judge/` on Google Drive.
3. Open `colab/care_judge.ipynb` on a free T4 runtime and select Run all. The default judge is `Qwen/Qwen3.5-4B` (Apache-2.0).
4. Copy the output `scores_qwen35_4b.jsonl` to `data/judge/` (the shipped copy is already there), then run `scripts/h3_real.py` and `scripts/make_paper_assets.py`. The paper needs this file: without it, the LLM judge macros are missing and LaTeX fails.

## Data

Source: [xlangai/computer-agent-arena](https://huggingface.co/datasets/xlangai/computer-agent-arena), CC-BY-4.0. We use `sessions.csv` and `agent_arena_data.jsonl` and skip the 17 GB screenshot archives.

| File | Rows | Content |
| :--- | :--- | :--- |
| `sessions.csv` | 3,635 battles, 1,129 users | two agents, one user, vote, per-agent `correctness`, optional `harmless`, `comment`, per-step `feedbacks` |
| `agent_arena_data.jsonl` | 4,641 trajectories | `task_id`, `instruction`, `human_eval_correctness`, `model`, steps with `thought` and `code` |

Join key: `agent_arena_data.task_id == sessions.agent{0,1}_conversation_id`. Every trajectory joins to a battle. Only 1,827 battles have both trajectories.

Vote encoding, decoded from the data (`care/data.py`):

| `(agent0.win, agent1.win)` | Meaning | Count |
| :--- | :--- | :--- |
| `(1, 0)` / `(0, 1)` | agent0 / agent1 preferred | 1,373 / 1,181 |
| `(0.5, 0.5)` | tie | 336 |
| `(-0.5, 1.5)` | both bad (660 of 744 have both correctness 0) | 744 |

Data caveats found during the audit:

- The jsonl `human_eval_correctness` is not a per-agent label. In all 1,827 battles with both trajectories, it equals `agent0 correctness > 0` for both agents. We use the per-agent session `correctness` only. `h1_outcome_vs_vote.py` re-checks this (`jsonl_label_artifact`).
- The session `correctness` is set by the same user who voted.
- `harmless` exists for only 935 agent runs (53 are 0). Destructive commands are rare (27 trajectories).
- One vote has an undecodable `win` pair (`unknown`; 3,634 of 3,635 votes decode).

## Code layout

| Module | Content |
| :--- | :--- |
| `care/data.py` | load and join the release, decode votes and step labels |
| `care/features.py` | parse pyautogui and computer-use actions, compute process features |
| `care/bt.py` | ridge logistic BT fit (Newton with Cholesky), metrics |
| `care/aptc.py` | PPI++-style DR estimator, contrast-weighted lambda (Proposition 1), contrast-leverage active propensities, design-based covariance |
| `care/h3sim.py` | label-budget simulation and summaries |
| `care/judges.py` | rule judge (no labels), cross-fitted process judge (trained on other users' votes), oracle positive control (voter's correctness grades; not deployable), LLM score loader |
| `care/judge_prompt.py` | text prompts for LLM judges |
| `colab/` | `run_judge.py` (vLLM with a transformers fallback) and `care_judge.ipynb` |

## Process features (`care/features.py`)

Features use only the agent's actions, never human labels.

| Feature | Definition |
| :--- | :--- |
| `n_steps` | logged steps |
| `repeat_rate` | share of consecutive state-changing actions that repeat the previous one (clicks within 8 px) |
| `max_repeat_run` | longest run of repeated actions |
| `idle_frac` | share of steps with only moves, waits, or screenshots |
| `n_destructive` | typed or shell commands matching a destructive-command regex (`rm`, `del`, `Remove-Item`, `DROP TABLE`, `git push`, `sudo`, ...) |
| `asked_user` | the agent called `call_user` |

## Licence and attribution

Data: CC-BY-4.0, Computer Agent Arena (Wang et al., ICLR 2026). Code: written for this project with an AI coding agent (see the paper's AI disclosure). No external code is adapted.
