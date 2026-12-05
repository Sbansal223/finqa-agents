# FinTeam: A Multi-Agent Financial Analyst (CMPSC 448 Final Project)

Extractor, Quant and Auditor agents collaborate to answer numerical questions over real company earnings reports (FinQA).
Everything runs for free on a local model (Qwen 2.5 7B through Ollama).

**Team:** Somay Bansal (team leader), Alvin, Anurga, AP

## ▶ Run the experiments in the cloud (no install needed)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sbansal223/finqa-agents/blob/main/notebooks/run_experiments_colab.ipynb)

1. Click the button above and sign in with any Google account.
2. **Runtime → Change runtime type → T4 GPU → Save**, then **Runtime → Run all**.
3. Keep the tab open. When it finishes, it downloads `results.zip`; send it to Somay (or commit the `results/` files).

It runs all 8 systems with the same model as the plan (Qwen 2.5 7B through Ollama) on Google's free GPU.
Link: https://colab.research.google.com/github/Sbansal223/finqa-agents/blob/main/notebooks/run_experiments_colab.ipynb

## Teammates: start here

1. Accept the GitHub invite, then clone: `git clone https://github.com/Sbansal223/finqa-agents.git`
2. Install **Ollama** from [ollama.com](https://ollama.com) and open it.
3. Open the `finqa-agents` folder and follow the checklist in
   **[PROJECT_PLAN.md §0](PROJECT_PLAN.md#0-how-to-use-this-document-start-here)**.

The full design, work split, timeline and report outline are in **[PROJECT_PLAN.md](PROJECT_PLAN.md)**.

## How it works

```mermaid
flowchart LR
    Q[Question + earnings report] --> E[Data Extractor<br/>finds numbers + sources]
    E -->|facts JSON| C[Quant<br/>writes Python]
    C -->|code| S[(Python sandbox)]
    S -->|result or error| C
    C -->|facts + code + result| A{Auditor}
    A -->|APPROVE| F[Final answer]
    A -->|REVISE: wrong fact| E
    A -->|REVISE: wrong formula| C
```

A plain-Python orchestrator (`team.py`) passes structured JSON between the agents. The Auditor either
approves or names which agent must redo its work and why, for up to 2 rounds.

## Setup

Needs Python 3.10+ and about 8 GB of free RAM for the local model.

```bash
python3 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env                                   # defaults already use the free local model
pytest -q                                              # all tests should pass
```

Install the local model: install and open **Ollama** from [ollama.com](https://ollama.com), then

```bash
ollama pull qwen2.5:7b                                 # about 4.7 GB
python -c "from finqa_agents.llm import call_llm, Usage; u=Usage(); print(call_llm('Reply in JSON.','What is 2+3? Reply as {\"answer\": number}', u), u)"
```

To use the paid Claude API instead, set `LLM_PROVIDER=anthropic` and add a key in `.env` (see `.env.example`).

## Running the experiments

```bash
python scripts/download_data.py                        # FinQA dev + test into data/ (not committed)

# one system on a few dev questions (quick check)
python scripts/run_eval.py --system team_full --split dev --n 3

# one system on the final 100-question test sample (resumable: rerun the same command if it stops)
caffeinate -i python scripts/run_eval.py --system team_full --split test --n 100 --seed 448 --workers 2

# several systems in a row (no arguments = the 8 required systems)
caffeinate -i bash scripts/run_all.sh single_direct single_cot
```

**No laptop?** [`notebooks/run_experiments_colab.ipynb`](https://colab.research.google.com/github/Sbansal223/finqa-agents/blob/main/notebooks/run_experiments_colab.ipynb) runs all 8 systems with the same model on a free Colab GPU: Runtime → T4 GPU, then Run all; it downloads `results.zip` at the end.

Each run writes `results/<split>_<system>.jsonl` (one prediction per line, with the full agent trace) and
updates `results/summary.csv`. System names are listed in `src/finqa_agents/registry.py`.
`caffeinate -i` keeps a Mac awake during long runs; leave it out on Windows or Linux.

## Analysis

```bash
python scripts/make_fake_results.py                    # fake results, to build the analysis before real runs exist
python scripts/analyze.py --prefix fake                # or --prefix test for the real results
python scripts/error_analysis.py
```

Tables go to `report/tables/` and figures to `report/figures/`. Fig 1 (architecture): `python scripts/make_architecture_figure.py`.

## Demo

**Presenting? Follow [report/demo_script.md](report/demo_script.md):** setup, the click-by-click flow, and what to
do if something goes wrong.

```bash
ollama pull qwen2.5:7b      # once; open the Ollama app before starting the demo
streamlit run app/demo.py   # opens http://localhost:8501
```

The flow: **Home** (what FinTeam does) → **Start analysis** → **Step 1** pick an earnings report and a question →
**Run analysis** → **Step 2** each agent's work, with a plain-English "What this means" line → **Step 3** the
answer against the correct one → **Results** (accuracy of every system).

- With Ollama running and the model downloaded, the agents run **live** (green badge, 30–90 s per question).
- Without the model, the page replays the **recorded run** from `results/test_team_full.jsonl` step by step
  (grey badge). Settings at the bottom of the page turn live mode off.
- To pick good demo questions from the results: `python scripts/pick_demo_examples.py`.

## Results

100 FinQA test questions, Qwen 2.5 7B for every system. Full write-up: [report/FinTeam_Report.pdf](report/FinTeam_Report.pdf).

| System | Accuracy (95% CI) | No answer | Calls / question | Tokens / question | Seconds / question |
|---|---|---|---|---|---|
| `single_direct` | 33% (24–42) | 1 | 1.0 | 1,112 | 3.9 |
| `single_cot` | 46% (36–56) | 20 | 1.0 | 1,247 | 10.8 |
| `single_pot` | 55% (45–64) | 8 | 1.2 | 1,495 | 11.2 |
| `single_sc5` | **62% (53–71)** | 2 | 5.0 | 6,245 | 42.8 |
| `single_selfrefine` | 57% (48–67) | 9 | 2.4 | 3,357 | 16.3 |
| `team_full` | 47% (37–56) | 16 | 4.5 | 4,729 | 37.6 |
| `team_no_extractor` | 59% | 4 | 4.4 | 6,394 | 39.2 |
| `team_no_code` | 56% | 0 | 4.0 | 4,464 | 37.7 |

The Auditor raised the team from 40% to 47% (8 fixed, 1 broken). Most of the team's gap comes from 16 questions
with no answer, 10 of them because the Quant wrote `{'answer': ...}` instead of `answer = ...`.

## Repository layout

```
src/finqa_agents/   llm.py, schemas.py, scoring.py, sandbox.py, registry.py (shared core)
                    data.py, baselines.py (Alvin) · prompts.py, agents/, team.py (Anurga)
scripts/            download_data.py, run_eval.py (Alvin) · make_fake_results.py, run_all.sh,
                    analyze.py, error_analysis.py (AP)
app/demo.py         Streamlit demo (Somay)
results/            <split>_<system>.jsonl and summary.csv (committed)
report/             figures/ and tables/ generated by analyze.py (committed)
tests/              pytest suite
```
