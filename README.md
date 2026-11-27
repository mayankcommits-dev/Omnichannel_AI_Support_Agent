# Omnichannel AI Support Agent (WhatsApp + Voice)

A production-oriented Proof of Concept (POC) demonstrating a unified **LangGraph** AI support agent serving both **WhatsApp Cloud API webhooks** and **real-time Voice turns** from a single shared reasoning brain, persistent session memory, and deterministic tool-execution guardrails.

## Architecture

```text
  [ WhatsApp Webhook ] ──(JSON + Idempotency)──┐
                                               ▼
                                  ┌─────────────────────────┐
                                  │   FastAPI Orchestrator  │
                                  └────────────┬────────────┘
                                               ▼
  [ Voice Audio Turn ] ──(Whisper STT)──► [ LangGraph Agent ] ◄──► [ MemorySaver (thread_id) ]
         ▲                                     │
         └───(Edge-TTS MP3)────────────────────┼──► check_slots / book_slots
                                               ├──► check_order / return_order (confirmed=True gate)
                                               └──► escalate_to_human (structured handoff JSON)


Key Engineering Features
Channel-Agnostic Agent Core: Decouples transport adapters (WhatsApp JSON vs. Voice STT/TTS) from run_agent(), injecting channel-specific formatting rules dynamically (concise spoken sentences without markdown/emojis for voice vs. structured text for WhatsApp).

Deterministic Action Guardrails: Sensitive state-mutating tools (book_slots, return_order) enforce a code-level confirmed: bool parameter—preventing hallucinated or premature bookings/returns regardless of prompt phrasing.

Webhook Idempotency: Deduplicates incoming WhatsApp webhook retries using message ID tracking (msg_ids) so duplicate network deliveries never trigger double tool executions.

Sub-Second Agent Latency & Reasoning Hygiene: Uses Groq (openai/gpt-oss-20b with reasoning_format="hidden" + whisper-large-v3-turbo) and edge-tts (en-IN-NeerjaNeural) to achieve ~1s end-to-end voice turn latency without leaking internal chain-of-thought tokens.

Human-in-the-Loop Escalation: Automatically detects ineligible return policies (e.g., outside return window) or explicit user requests and triggers escalate_to_human with a structured JSON summary for live agent handoff.

Quickstart
Install dependencies:

Bash
pip install -r requirements.txt
Configure environment:
Create a .env file in the root directory:

Code snippet
GROQ_API_KEY=your_groq_api_key_here
Run the server:

Bash
python -m uvicorn poc_agent:app
Test via Swagger UI:
Open http://127.0.0.1:8000/docs to test POST /webhook/whatsapp and POST /voice/turn.