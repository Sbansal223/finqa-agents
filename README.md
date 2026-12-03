# FinTeam: A Multi-Agent Financial Analyst (CMPSC 448 Final Project)

Extractor, Quant and Auditor agents collaborate to answer numerical questions over real earnings reports (FinQA).

**Start here: [PROJECT_PLAN.md](PROJECT_PLAN.md)**. It covers the design, the work split, the timeline and setup.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e . && cp .env.example .env   # add the API key
pytest -q
```
