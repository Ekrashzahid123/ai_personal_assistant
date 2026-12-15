# AI Personal Assistant (Features 1–4 & 6–8)

Implementation of **Features 1, 2, 3, 4, 6, 7, and 8** for the Axis Cyber Technologies AI Engineering Assessment using **Python, FastAPI, Google Gemini API, CrewAI, Pydantic, SQLite, and Streamlit**.

---

## Implemented Scope

- **Feature 1: Intelligent Request Understanding**
  - Natural-language parsing via Google Gemini structured outputs (`google-genai` `response_schema`) into strict Pydantic schemas (`LLMStructuredResponse`).
  - Single-action and ordered multi-action extraction, timezone-aware relative date/time parsing, missing-information checks, and synthetic contact ambiguity detection.

- **Feature 2: Contextual Conversation**
  - Unique `conversation_id` per session with SQLite persistence (`conversations`, `messages`, `pending_tasks`).
  - Multi-turn follow-ups, corrections, participant edits, side-query interruptions without overwriting pending tasks, and strict `user_id` isolation across restarts.

- **Feature 3: Persistent Memory**
  - Cross-session user preferences stored in SQLite (`user_preferences`), isolated by `user_id` (without sending full historical chat logs).
  - Supports storing, updating, removing, and detecting/resolving conflicting preferences (e.g., `"Never schedule my internal meetings before 11 AM, and keep them to 30 minutes by default"`).
  - Endpoints: `GET /preferences?user_id=...` and `DELETE /preferences/{preference_key}?user_id=...`.

- **Feature 4: Image-to-Action Workflow (Business Card)**
  - Multimodal business card extraction (`POST /chat/upload`) with untrusted-input prompt-injection guards.
  - Validates email/phone formats, flags uncertain fields, detects duplicates in the user's contact directory, and chains subsequent actions (`save_contact` → `draft_email` → `create_reminder`).

- **Feature 6: Tool Execution and Action Chaining (CrewAI)**
  - Implements 4 tool capabilities via user-scoped `crewai.tools.BaseTool` tools backed by SQLite (`app/tools/assistant_tools.py` & `app/services/crew_service.py`):
    1. Search or create a contact (`search_contact` & `save_contact`)
    2. Create or update a meeting (`create_or_update_meeting`)
    3. Create a task or reminder (`create_reminder`)
    4. Draft an email (`draft_email`, strictly persisting `status="draft"`, never sent)
  - Enforces explicit user approval before calendar mutations or external drafts, requires re-approval whenever an approved action is modified, and isolates all workspace data by Python-bound `user_id`.
  - Inspect observable workspace state via `GET /workspace?user_id=...`.

- **Feature 7: Failure Handling & Recovery**
  - Supports repeatable simulated tool failures (`simulate_failure_tool` on `POST /chat`, `POST /chat/upload`, and the Streamlit sidebar).
  - When a later tool in an action chain fails, earlier succeeded actions stay persisted (`simulated_executed`), the failing step is reported honestly as `failed` (`task_status="partial_failure"`), and downstream steps stay `planned`.
  - Retrying (`"retry"` / `"Yes, confirm"`) resumes only failed/pending steps without creating duplicate records.

- **Feature 8: Security & User Isolation**
  - Simulated multi-user token authentication (`AuthService` with SHA-256 hashed tokens: `sk-user1-demo-token` for `user_1`, `sk-user2-demo-token` for `user_2`) via `Authorization: Bearer <token>` or `X-Auth-Token`.
  - Rejects invalid tokens (`401`) and cross-user spoofing (`403`), enforces `user_id` ownership across all endpoints and SQLite queries, ignores `user_id` claims inside chat text/model output, treats uploaded card content as untrusted data, and redacts credentials from logs/error responses.

- **Not Implemented Yet**
  - Knowledge-base RAG (Feature 5) & Check calendar availability tool
  - Real external calendar/email integrations (all calendar/email/reminder actions are simulated locally in SQLite)

---

## Project Structure

```text
ai_personal_assistant/
├── app/
│   ├── main.py                     # FastAPI app factory, lifespan, and HTTP endpoints
│   ├── config.py                   # Environment settings & logging setup
│   ├── models/
│   │   └── schemas.py              # Pydantic v2 API, state, memory, card, and LLM schemas
│   ├── services/
│   │   ├── llm_service.py          # Google Gemini structured text & multimodal card client
│   │   ├── intent_service.py       # Entity merging, memory/card checks, ambiguity, simulation
│   │   ├── memory_service.py       # Persistent cross-session preference & conflict management
│   │   ├── card_service.py         # Business card field validation & duplicate detection
│   │   ├── crew_service.py         # CrewAI Agent/Task/Crew execution orchestration
│   │   ├── context_service.py      # Recent history & pending task retrieval
│   │   └── conversation_service.py # End-to-end chat & upload orchestration
│   ├── tools/
│   │   └── assistant_tools.py      # User-scoped CrewAI BaseTool implementations
│   ├── database/
│   │   ├── connection.py           # SQLAlchemy engine, session factory, synthetic seeding
│   │   ├── models.py               # ORM tables (conversations, messages, pending_tasks, contacts, preferences, meetings, reminders, email_drafts)
│   │   └── repository.py           # User-isolated persistence queries
│   └── utils/
│       └── date_parser.py          # Timezone-aware relative date, time, and reminder parser
├── tests/
│   ├── test_intent.py              # Feature 1 tests
│   ├── test_conversation.py        # Feature 2 tests
│   ├── test_memory.py              # Feature 3 tests
│   ├── test_business_card.py       # Feature 4 tests
│   └── test_crew_tools.py          # Feature 6 CrewAI tools, approval, and isolation tests
├── streamlit_app.py                # Streamlit UI (chat, memory sidebar, business card uploader, inspector)
├── .env.example
├── requirements.txt
└── README.md
```

---

## Setup & Running

1. **Install dependencies:**
   ```powershell
   cd "d:\AI Personal Assistant\ai_personal_assistant"
   pip install -r requirements.txt
   ```
2. **Configure `.env`** (copy from `.env.example` and set `GEMINI_API_KEY`):
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.1-flash-lite
   DATABASE_URL=sqlite:///./assistant.db
   DEFAULT_TIMEZONE=Asia/Karachi
   ```
3. **Start FastAPI (Terminal 1):**
   ```powershell
   cd "d:\AI Personal Assistant\ai_personal_assistant"
   python -m uvicorn app.main:app --port 8080
   ```
   *(If you want auto-reload during development, pass `--reload --reload-dir app` so SQLite writes do not trigger reloads.)*
   - Swagger UI: `http://127.0.0.1:8080/docs`
   - Health check: `http://127.0.0.1:8080/health`
4. **Start Streamlit UI (Terminal 2):**
   ```powershell
   cd "d:\AI Personal Assistant\ai_personal_assistant"
   python -m streamlit run streamlit_app.py
   ```
5. **Run Automated Tests:**
   ```powershell
   cd "d:\AI Personal Assistant\ai_personal_assistant"
   python -m pytest -v
   ```
