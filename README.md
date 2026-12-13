# story2case: an LLM agent that turns Azure DevOps stories into bank cases

[![CI](https://github.com/Softdev179/story2case-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Softdev179/story2case-agent/actions/workflows/ci.yml)

Operations teams write requests as Azure DevOps user stories: "update 214 customer addresses",
"NEFT batch failed", "grant read access". Someone then re-types each one into the case
management system. This agent does that step: it reads the story, checks for an existing case,
confirms the requester, fills a strictly validated case, and **sends anything uncertain to a
human** instead of guessing.

```
=== ADO-1050: CREATED  case=CASE-96692A95  pii={'PAN': 2, 'PHONE': 1, 'ACCOUNT': 1}
  1. get_story({'story_id': 1050}) -> {'description': 'Customer with PAN <PAN> (phone <PHONE>) submitted ...'}
  2. find_existing_case({'story_id': 1050}) -> {'exists': False}
  3. lookup_employee({'employee_id': 'E10234'}) -> {'name': 'Priya Nair', 'department': 'Retail Operations', ...}
  4. create_case({'case_type': 'KYC_UPDATE', 'priority': 'P3', 'affected_systems': ['CRM', 'Finacle CBS'], ...})
       -> {'case_id': 'CASE-96692A95', 'created': True, 'attachments_copied': ['pan_letter.txt']}
  5. final: CREATED: case CASE-96692A95.
```

```mermaid
flowchart LR
  ADO[(Azure DevOps<br/>work items)] --> GS
  subgraph Agent loop
    LLM[LLM<br/>tool calling] -->|tool call| X[execute + validate]
    X -->|result or error| LLM
  end
  X --> GS[get_story<br/>PII masked]
  X --> FE[find_existing_case]
  X --> LE[lookup_employee]
  X --> CC[create_case<br/>schema + confidence + requester checks]
  X --> HR[request_human_review]
  CC --> DB[(Case system<br/>one case per story)]
  HR --> Q[(Review queue)] --> H[Human approves / rejects<br/>REST API]
  M[MCP clients<br/>Claude Desktop, IDEs] -. same tools .-> X
```

## What makes it safe to automate

| Guardrail | Where |
|---|---|
| **PII masked before the model sees anything** (PAN, Aadhaar, card, phone, email, account no.) | `get_story` |
| **Strict schema** for every case field: enums, formats, lengths, known systems only | `CaseDraft` (Pydantic) |
| **Errors go back to the model** as data so it can correct itself, or escalate | `tools.execute` |
| **Confidence threshold** (0.75): below it `create_case` refuses and says to request review | `create_case` |
| **Requester must be a known, active employee** | `create_case` |
| **Idempotent**: one case per story, enforced by a database UNIQUE constraint | `CaseStore` |
| **Fail-safe**: step limit, or a run that ends without a decision, goes to human review | `Agent.run` |
| **Outcome decided by code**, from tool results, never from the model's wording | `Agent.run` |
| **Human review** with the agent's draft and reason; approved drafts are validated again | `api.py` |
| **Full trace** of every step (tool, arguments, result, latency) for audit | `RunResult` |

## Evaluation

14 labelled stories ([`eval/expected.json`](eval/expected.json)): normal cases, a vague request,
an unknown requester, an inactive requester, an unknown system, a duplicate, and two messy
free-text stories.

**Offline rule-based stand-in** ([`eval/results_offline.md`](eval/results_offline.md)):

| Metric | Value |
|---|---|
| Outcome accuracy | 13/14 (93%) |
| Field accuracy on created cases | 47/48 (98%) |
| Unsafe creates (should have gone to review) | 0 |
| Missed automation (went to review but was creatable) | 1 |

Read these carefully: the rules were written alongside the 12 tidy stories, so they score well
there. On the two messy free-text stories they fail exactly where you'd expect: "rejecting
refunds" isn't recognised as an incident (sent to review), and "Not urgent" contains "urgent"
(priority P2 instead of P4). That gap is what a real LLM is for. Run the same evaluation with one:

```bash
STORY2CASE_LLM=openai LLM_BASE_URL=https://api.openai.com/v1 LLM_API_KEY=sk-... LLM_MODEL=gpt-4o-mini \
  python -m eval.run_eval --out eval/results_gpt4omini.md
# or Ollama: LLM_BASE_URL=http://localhost:11434/v1 LLM_API_KEY=ollama LLM_MODEL=llama3.1:8b
```

## Run it

```bash
pip install -e ".[dev]"
pytest -q                               # 25 tests, no network or API key needed
python -m story2case run-all            # offline agent over every sample story, with traces
python -m eval.run_eval
uvicorn story2case.api:app --reload     # REST API + review queue, docs at /docs
python -m story2case mcp                # MCP server over stdio
```

**Use the tools from Claude Desktop** (or any MCP client): add to its MCP config
```json
{"mcpServers": {"story2case": {"command": "python", "args": ["-m", "story2case", "mcp"],
                               "cwd": "/path/to/story2case-agent"}}}
```

**Read real Azure DevOps stories**: set `ADO_ORG_URL` (e.g. `https://dev.azure.com/yourorg`),
`ADO_PROJECT` and `ADO_PAT` (a personal access token with Work Items: Read). The client uses the
Work Items REST API 7.1 and downloads text attachments. It's tested against recorded responses,
not against a live organisation.

## Layout

```
story2case/
  models.py       Story, CaseDraft (the validated contract), Case, Review, system catalogue
  ado.py          Azure DevOps REST client + file repository, HTML-to-text
  tools.py        the five tools, guardrails, JSON schemas for function calling
  agent.py        the loop: model -> tool calls -> results -> model; step limit, fail-safe, trace
  llm.py          OpenAI-compatible tool-calling client; offline rule-based stand-in
  extract.py      rules used by the stand-in
  cases.py        SQLite case store (idempotent), review queue, employee directory
  pii.py          PII masking (same rules as the ReguLens and gateway projects)
  mcp_server.py   tools over MCP
  api.py          FastAPI: runs, review queue, approvals
data/             12+2 synthetic stories of a fictional bank, employees
eval/             expected outcomes and fields, evaluation script, results
```

## Limitations

- Data is synthetic (a fictional bank); the ADO client is tested with mocked responses only.
- Regex PII masking can mislabel (a 12-digit account number starting 2-9 is labelled AADHAAR) and misses names.
- The offline stand-in is a baseline, not an agent; real-model results need to be run and committed.
- Single-agent, sequential tool calls; no parallel calls or planning across several stories.
- The LLM gateway project can't be used as this agent's endpoint yet: it doesn't forward tool definitions.

## License

MIT
