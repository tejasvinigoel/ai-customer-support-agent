# Beacon Support — AI Customer Support Agent

A compact support agent for a bank: NVIDIA NIM function calling over backend tools, a small RAG knowledge base,
human escalation, JWT auth with role checks, and an audit log of every tool call and conversation outcome.

```
client ──JWT──> FastAPI (app.py, backend/api.py)
                   │
                   ▼
             SupportAgent (backend/agent.py)  ── NVIDIA NIM (function calling, retries, capped loop)
                   │ tool calls
                   ▼
             execute_tool (backend/tools.py)  ◄── security boundary: identity from the JWT, never from the model
               │        │         │
   customer data   knowledge   escalations
   (database.py)  (knowledge.py)  (database.py)  ── tool_calls / conversations / messages audit tables
```

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env
# Set NVIDIA_API_KEY in .env.
.venv/bin/uvicorn app:app --reload      # docs at http://localhost:8000/docs
.venv/bin/python -m pytest -q           # tests, no network or key needed
.venv/bin/python evaluate.py            # retrieval metrics; agent metrics too when NVIDIA is configured
```

Demo users (password `demo-pass`): `CUST-001`, `CUST-002` (customers), `AGENT-001` (human agent).

```bash
TOKEN=$(curl -s localhost:8000/auth/login -H 'content-type: application/json' \
  -d '{"customer_id":"CUST-001","password":"demo-pass"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
curl -s localhost:8000/chat -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"message":"I was charged twice at Acme Electronics"}'
```

Without an NVIDIA key the server still runs; `/chat` hands the conversation to a human (by design).

## NVIDIA NIM
The key is read from `NVIDIA_API_KEY` in `.env` (or the process environment). The default model is
`nvidia/nemotron-3.5-bolt-e4b` (verified with function calling; override with `NVIDIA_MODEL` if needed).
Never commit or share `.env`; revoke any key that may have been exposed in the NVIDIA API catalog.

## Security model
- Login → short-lived JWT (HS256, pinned algorithm, expiry required); failed-login throttling; PBKDF2 password hashes.
- Roles: `customer` can chat and read their own conversations; `agent` can read escalations, metrics and any conversation.
- Tools take the customer from the verified token. Tool argument models reject extra fields, so a model-supplied
  `customer_id` (e.g. from prompt injection) is an error, not an override. Another customer's transaction is
  indistinguishable from a missing one to the model, but the audit log records `forbidden_resource`.
- The assistant is read-only; money-moving actions (blocking a card, disputes) go to a human.

## Reliability
NVIDIA calls retry transient errors (429/5xx/timeouts) with backoff. The tool loop is capped. An LLM outage, an empty
reply, repeated tool failures or hitting the step limit all create an escalation with a hand-off summary
(customer, reason, transcript, tool calls) instead of a guessed answer. Tool crashes are contained and not leaked.

## Observability
JSON logs with request and conversation IDs and PII masking. The `tool_calls`, `conversations` and `escalations`
tables hold the audit trail; `GET /metrics` (agent role) reports outcomes, escalation rate, tool failure rate, p50/p95 latency.

## Evaluation
`data/eval_set.json` holds retrieval queries and agent scenarios. `evaluate.py` prints measured numbers only and
marks the agent section NOT RUN when `NVIDIA_API_KEY` is not configured.

Latest measured results (retrieval, BM25, 14 queries, run offline):
hit@1 0.857, hit@3 0.929, MRR 0.893. Out-of-scope queries correctly returned nothing: 0.5 (2 of 4).
Misses are lexical (e.g. "recognise" vs "recognize"), which is the case for swapping in embeddings.
Latest live agent evaluation (NVIDIA NIM, 14 scenarios): tool selection 1.0, escalation 1.0,
response checks 1.0, LLM failure rate 0.0, tool-call failure rate 0.077, p50/p95 latency 1,122/2,142 ms.
This is a small evaluation set, not a production accuracy guarantee. Tool-call failures include expected
denials for cross-customer access attempts.

## Deploy to Cloud Run (not yet exercised)
```bash
gcloud run deploy beacon-support --source . --region us-central1 \
  --set-env-vars HELIX_ENV=prod,HELIX_DATABASE_URL=<postgres url> \
  --set-secrets NVIDIA_API_KEY=nvidia-api-key:latest,HELIX_JWT_SECRET=helix-jwt-secret:latest
```
Use PostgreSQL (`psycopg`) rather than SQLite on Cloud Run, since the container filesystem is ephemeral. The login throttle is in-memory, so move it to Redis if you run more than one instance.
