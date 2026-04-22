# AutoStream Social-to-Lead Agent (LangGraph)

Production-oriented conversational AI agent for the fictional AutoStream SaaS product. This implementation is a true agentic workflow (not a static chatbot): it classifies intent with an LLM, uses FAISS-backed RAG for grounded answers, maintains state across turns, and executes a lead-capture tool only when all required data is complete.

> **LLM**: Gemini 2.5 Flash  |  **Embeddings**: Gemini Embedding (models/embedding-001)  |  **Framework**: LangGraph

## Features

- LLM-based intent classification into exactly one label: `greeting`, `product_query`, or `high_intent`
- RAG pipeline over a local knowledge base (`knowledge/autostream.json`) using Gemini embeddings + FAISS
- Strict grounded answering with fallback response:
  - `I don't have information on that.` when no relevant context is found
- Stateful multi-turn conversation via LangGraph + memory checkpointing
- Controlled lead qualification flow with dynamic missing-field detection
- Tool execution guardrails to avoid premature lead capture
- Defensive error handling (`try/except`) with automatic retry and rate-limit back-off for the Gemini API
- Built-in fix for OpenMP Windows conflicts with FAISS (`KMP_DUPLICATE_LIB_OK=TRUE`)

## Project Structure

```text
project/
|
|-- main.py
|-- agent/
|   |-- graph.py
|   |-- state.py
|   |-- nodes/
|   |   |-- intent.py
|   |   |-- rag.py
|   |   |-- response.py
|   |   |-- lead.py
|   |   |-- tool.py
|
|-- knowledge/
|   |-- autostream.json
|
|-- utils/
|   |-- embeddings.py
|   |-- llm.py
|
|-- requirements.txt
|-- pyproject.toml
|-- .env.example
|-- README.md
```

## Setup

1. Create and activate a virtual environment. (Python 3.13+)
2. Install dependencies via `pip` utilizing the `pyproject.toml` or `requirements.txt`:

```bash
pip install -r requirements.txt
# or via pip install .
```

3. Create `.env` from `.env.example` and add your Gemini key:

```env
GOOGLE_API_KEY=your_google_api_key_here
```

## How To Run

**Scripted demo** (runs through a fixed conversation):
```bash
python main.py
```
> **Note**: The scripted demo includes strict `time.sleep(20)` delays between prompts to carefully respect the free-tier API rate limits (5 Requests Per Minute) of `gemini-2.5-flash`.

**Interactive chat** (talk to the agent yourself):
```bash
python main.py --interactive
```

The scripted demo exercises the full workflow:
- pricing query
- RAG grounded answer
- intent shift to high intent
- progressive lead detail collection (name → email → platform)
- final tool execution (`mock_lead_capture`)

## Architecture (LangGraph) ~200 words

This system is modeled as a directed state graph where each node performs one specialized responsibility and returns a partial state update. The `Input` node appends the incoming user message to conversation history and resets per-turn transient values. The `Intent Classifier` node uses Gemini 2.5 Flash with a constrained prompt to output exactly one of three labels. Routing then branches deterministically: `product_query` goes to RAG retrieval, `greeting` goes directly to response generation, and `high_intent` enters lead management. 

The `RAG Retrieval` node queries a FAISS index populated from local AutoStream pricing and policy documents. Retrieval is followed by an LLM-based relevance gate to reduce off-topic grounding. The `Response Generator` node uses a strict context-only prompt for product answers to minimize hallucination; if context is absent or irrelevant, it returns the mandated fallback sentence. 

For conversion flow, the `Lead Manager` node incrementally tracks missing lead fields and asks only one missing value per turn. Once `name`, `email`, and `platform` are all present, it sets `should_run_tool=True`. The `Tool Execution` node then calls the mock lead-capture function and records completion. LangGraph memory checkpointer preserves conversation state across turns, enabling robust, stateful, and extensible behavior.

## Why LangGraph

LangGraph is a strong fit because this use case is a conditional, multi-step state machine. It provides explicit node boundaries, deterministic branch routing, and persistent state checkpointing. That combination makes it easy to enforce strict control flow (for example, no premature tool calls), inspect intermediate decisions, and extend the workflow (adding moderation, CRM integration, analytics, or human-in-the-loop review) without rewriting the full agent loop.

## State Management

State is stored in `AgentState` and persisted across turns with a fixed `thread_id`. Core fields include:

- `intent`
- `retrieved_context`
- `user_name`
- `user_email`
- `user_platform`
- `lead_complete`
- `missing_field`
- `lead_in_progress`
- `should_run_tool`
- `tool_executed`
- `conversation_history`

Lead capture logic always computes the next missing field in order and asks exactly one question at a time. The tool node executes only when `lead_complete` is true.

## WhatsApp Integration (Webhook + Twilio + Agent Loop)

To integrate this agent with WhatsApp in production, use Twilio WhatsApp Sandbox or a verified Twilio WhatsApp sender. Twilio sends inbound WhatsApp messages to your backend through a webhook (typically an HTTPS POST containing sender number, message body, and metadata). Your backend should map each phone number to a stable conversation key (for example, `thread_id=whatsapp:+91xxxx`) so LangGraph state persists per user across turns. On each inbound event, the backend calls the agent graph with the latest message, receives the generated response, and sends it back through Twilio's Messaging API.

A robust implementation includes idempotency keys for webhook retries, request signature validation (`X-Twilio-Signature`), rate limiting, and structured logging/trace IDs. If external systems fail, return a safe fallback reply and retry asynchronously. For lead capture, once the tool node marks completion, store the lead in your CRM asynchronously and send a confirmation message. This creates a reliable message -> reasoning -> action -> response loop suitable for social-to-lead automation.

```text
+-------------------+       HTTPS Webhook       +-----------------------+
| WhatsApp User     | ------------------------> | Backend API (FastAPI) |
+-------------------+                           +-----------+-----------+
                                                            |
                                                            | invoke (thread_id=phone)
                                                            v
                                               +----------------------------+
                                               | LangGraph Agent Workflow   |
                                               | Intent -> RAG/Lead -> Tool |
                                               +-------------+--------------+
                                                             |
                                                             | response text
                                                             v
                                         +--------------------------------------+
                                         | Twilio WhatsApp Messaging API         |
                                         +------------------+-------------------+
                                                            |
                                                            v
                                                   +-------------------+
                                                   | WhatsApp User     |
                                                   +-------------------+
```

## Demo Script (What it Simulates)

1. User asks pricing -> `product_query` -> RAG retrieval -> grounded answer
2. User asks plan detail -> `product_query` -> grounded answer
3. User expresses signup intent -> `high_intent` -> lead flow starts
4. Agent asks for name, then email, then platform (one-by-one)
5. Tool executes only after all details are present

## Notes

- If retrieval returns no relevant context, the agent responds exactly:
  - `I don't have information on that.`
- The required mock tool is implemented in `agent/nodes/tool.py`:

```python
def mock_lead_capture(name, email, platform):
    print(f"Lead captured successfully: {name}, {email}, {platform}")
```
