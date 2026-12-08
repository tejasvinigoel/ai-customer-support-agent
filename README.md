# Beacon Support — AI Customer Support Agent

A compact support agent for a bank: Gemini function calling over backend tools, a small RAG knowledge base,
human escalation, JWT auth with role checks, and an audit log of every tool call and conversation outcome.

```
client ──JWT──> FastAPI (app.py, backend/api.py)
                   │
                   ▼
             SupportAgent (backend/agent.py)  ── Gemini (function calling, retries, capped loop)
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
# Set HELIX_GEMINI_API_KEY in .env.
.venv/bin/uvicorn app:app --reload      # docs at http://localhost:8000/docs
.venv/bin/python -m pytest -q           # tests, no network or key needed
.venv/bin/python evaluate.py            # retrieval metrics; agent metrics too when Gemini is configured
```

Demo users (password `demo-pass`): `CUST-001`, `CUST-002` (customers), `AGENT-001` (human agent).

```bash
TOKEN=$(curl -s localhost:8000/auth/login -H 'content-type: application/json' \
  -d '{"customer_id":"CUST-001","password":"demo-pass"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
curl -s localhost:8000/chat -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"message":"I was charged twice at Acme Electronics"}'
```

Without a Gemini key the server still runs; `/chat` hands the conversation to a human (by design).

## Gemini key
The key is read from `HELIX_GEMINI_API_KEY` in `.env` (or the process environment). The default model is
`gemini-3.5-flash` (verified with function calling; override with `HELIX_GEMINI_MODEL` if needed).
Never commit or share `.env`; revoke any key that may have been exposed at https://aistudio.google.com/apikey.

## Security model
- Login → short-lived JWT (HS256, pinned algorithm, expiry required); failed-login throttling; PBKDF2 password hashes.
- Roles: `customer` can chat and read their own conversations; `agent` can read escalations, metrics and any conversation.
- Tools take the customer from the verified token. Tool argument models reject extra fields, so a model-supplied
  `customer_id` (e.g. from prompt injection) is an error, not an override. Another customer's transaction is
  indistinguishable from a missing one to the model, but the audit log records `forbidden_resource`.
- The assistant is read-only; money-moving actions (blocking a card, disputes) go to a human.

## Reliability
Gemini calls retry transient errors (429/5xx/timeouts) with backoff. The tool loop is capped. An LLM outage, an empty
reply, repeated tool failures or hitting the step limit all create an escalation with a hand-off summary
(customer, reason, transcript, tool calls) instead of a guessed answer. Tool crashes are contained and not leaked.

## Observability
JSON logs with request and conversation IDs and PII masking. The `tool_calls`, `conversations` and `escalations`
tables hold the audit trail; `GET /metrics` (agent role) reports outcomes, escalation rate, tool failure rate, p50/p95 latency.

## Evaluation
`data/eval_set.json` holds retrieval queries and agent scenarios. `evaluate.py` prints measured numbers only and
marks the agent section NOT RUN when no Gemini credentials are configured.

Latest measured results (retrieval, BM25, 14 queries, run offline):
hit@1 0.857, hit@3 0.929, MRR 0.893. Out-of-scope queries correctly returned nothing: 0.5 (2 of 4).
Misses are lexical (e.g. "recognise" vs "recognize"), which is the case for swapping in embeddings.
**Agent metrics (tool selection, escalation, failure rate, latency): not yet run against Gemini.**

## Deploy to Cloud Run (not yet exercised)
```bash
gcloud run deploy beacon-support --source . --region us-central1 \
  --set-env-vars HELIX_ENV=prod,HELIX_GEMINI_USE_VERTEX=true,HELIX_GCP_PROJECT=<project>,HELIX_DATABASE_URL=<postgres url> \
  --set-secrets HELIX_JWT_SECRET=helix-jwt-secret:latest
```
Use PostgreSQL (`psycopg`) rather than SQLite on Cloud Run, since the container filesystem is ephemeral. The login throttle is in-memory, so move it to Redis if you run more than one instance.
