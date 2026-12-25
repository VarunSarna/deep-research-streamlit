# AI Research Workflow Engine

A Streamlit-based AI research workflow that turns a broad topic into a structured research plan, runs web-search-enabled research loops, evaluates whether the collected evidence satisfies the goal, and generates a cited report.

This is a practical reference project for **AI-assisted research automation**, not just a chatbot UI.

It started as the project from the Zero To Mastery course [Build a ChatGPT Deep Research Clone with Streamlit](https://zerotomastery.io/courses/chatgpt-deep-research-clone/) by Diogo Resende. This version adds a cap on research rounds and checks on the model's JSON output.

## Workflow

```text
User Topic
   |
   v
Clarifying Questions
   |
   v
Research Goal + Search Query Plan
   |
   v
Web Search Loop
   |
   v
Completeness Evaluation
   |
   +--> More Queries if Needed
   |
   v
Final Report with Sources
```

## Why this project matters

Modern AI products are moving from one-shot prompts to multi-step workflows:

- ask clarifying questions
- convert vague requests into explicit goals
- generate search plans
- use tools
- evaluate whether evidence is sufficient
- iterate when information is incomplete
- synthesize a final output with references

This repo demonstrates that pattern in a compact application.

## Capabilities

- Topic intake
- Clarifying-question generation
- Goal and search-query planning
- OpenAI Responses API usage
- Web-search tool usage
- Iterative evidence collection
- Completeness evaluation
- Report synthesis with source references
- Streamlit UI with session-state workflow

## Tech stack

- Python
- Streamlit
- OpenAI Responses API
- OpenAI web search tool
- JSON planning and parsing
- Session-state workflow orchestration

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Add your OpenAI key through Streamlit secrets:

```toml
[openai]
api_key = "your_key_here"
```

## Production hardening roadmap

To convert this into a stronger production-grade system:

- add durable workflow state in Postgres
- add background jobs for long-running research
- add retry policies and rate-limit handling
- add source deduplication and credibility scoring
- add retrieval storage for collected evidence
- add report evaluation before final output
- add token/cost tracking
- add export to PDF/DOCX
- add auth and user workspaces
- add tests around JSON parsing and workflow transitions

## Repository status

Public reference implementation for demonstrating workflow thinking around LLM-powered research systems.
