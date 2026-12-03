# AfyaPlus Agent - Week 2 Capstone

An audit-ready medical insurance verification and clinical routing agent for
AfyaPlus Health, built with LangChain orchestration, LlamaIndex RAG and local
Ollama models.

## Architecture

```
patient message
    |
    v
PII masking (pii_masking.py)        <- phone/email swapped for [PHONE_1] style tokens
    |
    v
LangChain agent (agent.py)          <- system prompt + conversation memory
    |-- search_knowledge tool  (rag.py)      <- LlamaIndex vector index over knowledge/manuals
    |-- calculate_medication_volume (tools.py) <- safe math tool
    |
    v
De-masking (pii_masking.py)         <- real values put back before showing the answer
```

## Components

- `pii_masking.py` - `PIIMasker` class. Masks Kenyan phone numbers
  (+254..., 07..., 01...) and emails with placeholder tokens before any text
  reaches the model, and restores them in the final answer. This keeps raw PII
  out of the model provider, which matters for the Kenya Data Protection Act
  (2019).
- `rag.py` - builds a LlamaIndex `VectorStoreIndex` over the markdown files in
  `knowledge/manuals/`. Text is split on sentence boundaries
  (`SentenceSplitter`, 400 chars, 60 char overlap), embedded with OpenAI
  `text-embedding-3-small`, and stored locally under `knowledge/index/` so the
  index is built once and reused. `search_knowledge` wraps the index as a
  LangChain tool and returns chunks with their source file name so answers can
  be traced back to a guideline.
- `tools.py` - `calculate_medication_volume`, a `@tool` function that computes
  weight-based liquid doses. All inputs are validated and every failure path
  returns an error string instead of crashing the agent loop.
- `agent.py` - wires everything together with `create_agent`. The agent gets a
  system prompt that restricts it to three jobs (insurance answers from the
  knowledge base, clinical routing classification, medication calculations),
  forbids inventing facts or giving medical advice, and an `InMemorySaver`
  checkpointer gives it memory across turns in one session. Set `ENGINE=local`
  in `.env` to run the agent on local Ollama (`mistral`) instead of the cloud
  model.

## Running it

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your OPENAI_API_KEY
python agent.py
```

## Token management

- The PII masker runs before the model call, so phone numbers and emails never
  leave the machine - this also keeps prompts shorter.
- The retriever returns only the 3 most relevant chunks (`similarity_top_k=3`)
  instead of whole documents, keeping context small.
- The vector index is persisted to disk, so embeddings are only generated once.
- Conversation memory is kept in memory for the session and never written to
  disk.

## Compliance guardrails

- Kenyan PII (phones, emails) is masked before the cloud model sees any text.
- The agent refuses to give medical advice or diagnoses - it only classifies
  routing priority, and a clinician reviews every case.
- Answers must come from the knowledge base; the system prompt forbids
  inventing policy or clinical facts, and the de-masking step only restores
  values the user themselves provided.
