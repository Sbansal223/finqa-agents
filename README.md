# FinTeam: A Multi-Agent Financial Analyst (CMPSC 448 Final Project)

Extractor, Quant and Auditor agents collaborate to answer numerical questions over real company earnings reports (FinQA).
Everything runs for free on a local model (Qwen 2.5 7B through Ollama).

**Team:** Somay Bansal (team leader), Alvin, Anurga, AP

## Teammates: start here

1. Accept the GitHub invite, then clone: `git clone https://github.com/Sbansal223/finqa-agents.git`
2. Install **Ollama** from [ollama.com](https://ollama.com) and open it.
3. Open the `finqa-agents` folder and follow the setup below.


The full design, work split, timeline and report outline are in **[PROJECT_PLAN.md](PROJECT_PLAN.md)**.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e . && cp .env.example .env
ollama pull qwen2.5:7b
pytest -q
```
