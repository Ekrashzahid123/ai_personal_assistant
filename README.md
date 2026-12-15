# AI Personal Assistant (Features 1–4 & 6–8)

Implementation of **Features 1, 2, 3, 4, 6, 7, and 8** for the Axis Cyber Technologies AI Engineering Assessment using **Python, FastAPI, Google Gemini API, CrewAI, Pydantic, SQLite, and Streamlit**.

---

## AI Tools & Frameworks Used

- **Google Gemini (`google-genai`, primary `gemini-3.1-flash-lite` + failover chain):** Powers natural-language structured intent/entity extraction (`LLMStructuredResponse`) and multimodal business card image extraction (`ExtractedBusinessCard`) using Pydantic `response_schema`.
- **CrewAI (`crewai.Agent`, `Task`, `Crew`, `BaseTool`):** Executes explicitly approved multi-step workflows via 4 user-scoped SQLite tool capabilities (5 `BaseTool` classes in `app/tools/assistant_tools.py`):
  - `SearchContactTool` (`search_contact`) & `SaveContactTool` (`save_contact`) — search and save user-isolated contacts.
  - `CreateOrUpdateMeetingTool` (`create_or_update_meeting`) — schedule or update simulated meetings.
  - `CreateReminderTool` (`create_reminder`) — create time-offset or scheduled reminders.
  - `DraftEmailTool` (`draft_email`) — create email drafts strictly stored with `status="draft"` (never sent).
- **FastAPI + Pydantic v2 + SQLAlchemy/SQLite + Streamlit:** Provides REST endpoints (`/chat`, `/chat/upload`, `/preferences`, `/workspace`, `/conversations`), Bearer-token auth & isolation, persistent state, and a 7-tab interactive UI.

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

- **Not Implemented (`Not run`)**
  - Knowledge-base / Document RAG (Feature 5) & Check calendar availability tool
  - Real external calendar/email integrations (all calendar/email/reminder actions are simulated locally in SQLite)

---

## Architecture & Data Flow

```mermaid
flowchart TD
    UI["Streamlit 7-Tab UI (streamlit_app.py) / HTTP Client"]

    subgraph B1["Boundary 1: Auth & Untrusted Input Perimeter (app/main.py + auth_service.py)"]
        AUTH["AuthService.resolve_user_id (Bearer / X-Auth-Token -> 401/403)"]
        UPLOAD["Upload Validator (PNG/JPEG/WEBP <= 5 MB)"]
        SANITIZE["sanitize_credentials (Redacts AIza / AQ. / sk- on 502)"]
    end

    subgraph B2["Boundary 2: Context, NLU & Untrusted Data Framing (conversation_service.py + llm_service.py)"]
        CTX["ContextService (Recent 10 msgs + PendingTaskState)"]
        MEM["MemoryService (Load/Save User Preferences)"]
        CARD_EXT["LLMService.extract_business_card (Image -> Untrusted JSON)"]
        NLU["LLMService.analyze_request (gemini-3.1-flash-lite + Fallback -> LLMStructuredResponse)"]
    end

    subgraph B3["Boundary 3: Deterministic Validation & Approval Gate (intent_service.py + date_parser.py)"]
        PARSE["date_parser (resolve_date, normalize_time, parse_reminder_minutes)"]
        CHECK["Missing Info, Contact Ambiguity & Card/Preference Conflict Checks"]
        READONLY["Read-Only Path (search_contact, view/save_preference)"]
        GATE{"Explicit User Approval? (confirm_existing)"}
    end

    subgraph B4["Boundary 4: CrewAI Tool Execution & Recovery (crew_service.py + assistant_tools.py)"]
        CREW["CrewExecutionService (Agent + Task + Crew.kickoff / Sequential BaseTools)"]
        TOOLS["Python-Bound user_id BaseTools: search_contact, save_contact, create_or_update_meeting, create_reminder, draft_email"]
        FAIL["ToolExecutionFailedError / simulate_failure_tool -> partial_failure (Retry resumes only incomplete steps)"]
    end

    subgraph DB["Storage Layer: User-Isolated SQLite (repository.py + models.py + RLock)"]
        T_CONV["conversations, messages, pending_tasks"]
        T_MEM["user_preferences, synthetic_contacts"]
        T_WORK["meetings, reminders, email_drafts (status='draft', keyed by user_id + task_id)"]
    end

    UI -->|"POST /chat, /chat/upload, GET /workspace, /preferences, /conversations"| AUTH
    UI -->|"Image bytes"| UPLOAD
    AUTH -->|"Authoritative user_id (never from LLM/chat text)"| CTX
    AUTH -->|"Authoritative user_id"| MEM
    UPLOAD --> CARD_EXT
    CARD_EXT -->|"[Uploaded card data (untrusted input)]"| NLU
    CTX --> NLU
    MEM --> NLU
    NLU --> PARSE
    NLU -.->|"API error"| SANITIZE
    SANITIZE --> UI
    PARSE --> CHECK
    CHECK -->|"Missing info / ambiguity / conflict"| UI
    CHECK -->|"Read-only"| READONLY
    READONLY --> T_MEM
    CHECK -->|"ready_for_confirmation (0 DB writes yet)"| GATE
    GATE -->|"Not confirmed / Edited after approval"| T_CONV
    GATE -->|"Confirmed or Retry"| CREW
    CREW --> TOOLS
    TOOLS -->|"Success"| T_WORK
    TOOLS -->|"save_contact"| T_MEM
    TOOLS -->|"Step fails"| FAIL
    FAIL --> T_CONV
    CTX <--> T_CONV
    MEM <--> T_MEM
    AUTH -->|"GET /workspace, /preferences, /conversations"| DB
```

### Key Boundaries & Tool Execution Path

1. **Auth & Input Perimeter (`app/main.py`, `app/services/auth_service.py`):** Resolves `user_id` strictly from `Authorization: Bearer` / `X-Auth-Token` (`401`/`403`), validates uploaded images (`<= 5 MB`), and scrubs `AIza...`, `AQ....`, and `sk-...` tokens via `sanitize_credentials()`.
2. **Context, Memory & Untrusted Framing (`conversation_service.py`, `llm_service.py`):** Loads scoped history and preferences, frames business card extractions as `[Uploaded business card extracted data (untrusted input)]`, and enforces `LLMStructuredResponse` via Gemini.
3. **Deterministic Validation & Approval Gate (`intent_service.py`, `date_parser.py`):** Normalizes dates/times (`None` for vague words), checks missing fields/ambiguities/conflicts, and blocks calendar/email/reminder writes at `ready_for_confirmation` until explicit approval (or re-approval after edits).
4. **CrewAI Tool Execution & Storage Isolation (`crew_service.py`, `assistant_tools.py`, `repository.py`):** Executes the 5 Python-bound `user_id` `BaseTool`s (`search_contact`, `save_contact`, `create_or_update_meeting`, `create_reminder`, `draft_email`), serializes SQLite writes with `threading.RLock()` and `(user_id, task_id)` upserts, enforces `status="draft"`, and marks `partial_failure` on tool errors so retries resume only incomplete steps.

---

## Project Structure

```text
ai_personal_assistant/
├── app/
│   ├── main.py                     # FastAPI app factory, lifespan, auth & HTTP endpoints
│   ├── config.py                   # Environment settings, fallback models & logging setup
│   ├── models/
│   │   └── schemas.py              # Pydantic v2 API, state, memory, card, workspace & LLM schemas
│   ├── services/
│   │   ├── auth_service.py         # Simulated Bearer token auth & credential redaction
│   │   ├── llm_service.py          # Google Gemini structured text & multimodal card client
│   │   ├── intent_service.py       # Entity merging, memory/card checks, approval & recovery
│   │   ├── memory_service.py       # Persistent cross-session preference & conflict management
│   │   ├── card_service.py         # Business card field validation & duplicate detection
│   │   ├── crew_service.py         # CrewAI Agent/Task/Crew execution & fallback orchestration
│   │   ├── context_service.py      # Recent history & pending task retrieval
│   │   └── conversation_service.py # End-to-end chat & upload orchestration
│   ├── tools/
│   │   └── assistant_tools.py      # User-scoped CrewAI BaseTool implementations & ToolAuditLog
│   ├── database/
│   │   ├── connection.py           # SQLAlchemy engine, session factory, synthetic seeding
│   │   ├── models.py               # ORM tables (conversations, messages, pending_tasks, contacts, preferences, meetings, reminders, email_drafts)
│   │   └── repository.py           # Thread-safe, user-isolated persistence queries
│   └── utils/
│       └── date_parser.py          # Timezone-aware relative date, time, and reminder parser
├── evaluation/
│   └── run_evaluation.py           # 24-case evaluation harness & Approach A vs B comparison
├── tests/
│   ├── test_intent.py              # Feature 1 tests
│   ├── test_conversation.py        # Feature 2 tests
│   ├── test_memory.py              # Feature 3 tests
│   ├── test_business_card.py       # Feature 4 tests
│   ├── test_crew_tools.py          # Feature 6 CrewAI tools, approval & isolation tests
│   └── test_security_and_failure.py # Feature 7 & 8 tests
├── streamlit_app.py                # 7-tab Streamlit UI covering every implemented feature
├── .env.example
├── requirements.txt
└── README.md
```

---

## 06 / Research & Architectural Decisions

### 1. Architectural Choices Investigated

| Area | Option 1 Considered | Option 2 Considered | Selected Choice & Rationale |
|---|---|---|---|
| **Agent Orchestration** | Pure single-shot autonomous CrewAI agent handling NLU, planning, confirmation, and DB mutations inside one prompt loop | Hybrid **Intent/Validation Plane** (`LLMService` + deterministic `IntentService`) + **CrewAI Execution Plane** (`CrewExecutionService`) gated by explicit approval | **Selected Hybrid:** Deterministic validation guarantees missing-info, preference-conflict, and approval gates cannot be bypassed by an agent loop before DB writes. |
| **Model Selection** | Single fixed model (`mistral-small` or `gemini-3.5-flash-lite`) | Multi-model Gemini Flash/Flash-Lite chain with transient-error failover (`gemini-3.1-flash-lite` → `gemini-3.1-flash-lite-preview` → `gemini-3-flash-preview`) | **Selected Failover Chain:** Protects against billing/quota failures (`402`/`429`) and transient high-demand `503` spikes observed during live testing. |
| **Tool Calling & Structured Outputs** | Unconstrained free-form JSON text parsing + `@tool` decorator functions | Native `google-genai` `response_schema` Pydantic outputs + CrewAI `BaseTool` subclasses with strict `args_schema` and Python-bound `user_id` | **Selected Schema + `BaseTool`:** `response_schema` gives type-safe `response.parsed` objects, while `BaseTool` cleanly isolates `user_id`/`task_id` via `Field(exclude=True)`. |
| **State & Memory** | In-memory Python dicts or passing full conversation transcript on every turn | Relational SQLite tables (`conversations`, `messages`, `pending_tasks`, `user_preferences`, `meetings`, `reminders`, `email_drafts`) keyed by `(user_id, task_id)` | **Selected SQLite + Upserts:** Survives restarts, limits prompt token growth (`CONTEXT_MESSAGE_LIMIT=10`), and enforces idempotency on retries/edits. |
| **Document Retrieval (RAG)** | Local vector index (e.g., FAISS/Chroma) for uploaded docs | Defer Feature 5 to focus on core workflow reliability | **Deferred (`Not run`):** Explicitly reported as not implemented rather than mocked. |
| **Security & Isolation** | Relying on prompt instructions for `user_id` scoping and API error passthrough | Server-side `AuthService` (SHA-256 hashed Bearer tokens), DB-level `user_id` filtering, untrusted-input wrapping, and regex secret redaction | **Selected Defense-in-Depth:** Prompt text and uploaded cards cannot escalate to another user; secrets (`AIza...`, `sk-...`) are scrubbed before error responses. |
| **Evaluation, Cost & Latency** | Manual ad-hoc UI testing only | Automated Pytest unit/API suite (`24` tests) + structured `24`-case evaluation harness + live model/routing latency benchmarks | **Selected Automated Eval:** Separates deterministic logic checks (`~0.2–0.6s`) from live Gemini/CrewAI calls (`~2.7–30s`). |

### 2. Sources Consulted & How Each Informed Design

1. **Google Gemini API — Structured Outputs (`response_schema` with Pydantic)** (`ai.google.dev` / `google-genai` SDK docs)
   - *Informed decision:* Passing `LLMStructuredResponse` and `ExtractedBusinessCard` directly into `types.GenerateContentConfig(response_mime_type="application/json", response_schema=...)` so Gemini returns typed `.parsed` Pydantic objects. Note: because Gemini's schema translator rejected certain numeric constraint keywords (`Unexpected type: 1440`), range checks were moved to Pydantic `@field_validator`s in `app/models/schemas.py`.
2. **CrewAI Documentation — Custom Tools (`BaseTool`) & Agents/Tasks/Crews** (`docs.crewai.com`)
   - *Informed decision:* Subclassed `crewai.tools.BaseTool` with explicit `args_schema` models instead of stateless `@tool` functions so `repository`, `user_id`, `task_id`, `ToolAuditLog`, and `fail_on_tools` could be bound in Python (`Field(exclude=True)`) outside the LLM's tool arguments.
3. **FastAPI Security & Dependencies Documentation (`HTTPBearer` / `OAuth2PasswordBearer`)** (`fastapi.tiangolo.com`)
   - *Informed decision:* Centralized `resolve_effective_user_id()` in `app/main.py` reading `Authorization: Bearer <token>` and `X-Auth-Token` headers, returning `401 Unauthorized` on invalid credentials and `403 Forbidden` when an authenticated token attempts cross-user spoofing.
4. **OWASP Top 10 for LLM Applications — `LLM01: Prompt Injection`** (`owasp.org`)
   - *Informed decision:* Applied least privilege (tools never accept `user_id` from the LLM), instruction/data separation (`[Uploaded business card extracted data (untrusted input)]` framing), and mandatory human-in-the-loop confirmation (`ready_for_confirmation`) prior to any calendar/email/contact mutation.

### 3. Implemented Comparison: Tool Routing Approaches (Same 3-Action Input)

Implemented and compared two real execution modes inside `CrewExecutionService` ([crew_service.py](file:///d:/AI%20Personal%20Assistant/ai_personal_assistant/app/services/crew_service.py)) on the **same approved 3-action scheduling input** (`Schedule meeting with Usman Tariq` → `Draft follow-up email` → `Create reminder 60 mins before`):

- **Approach A — CrewAI Autonomous Agent Tool Routing (`allow_tool_fallback=False`)**: `crewai.Agent` + `Task` + `Crew.kickoff()` receives the 5 user-scoped `BaseTool`s and `gemini/gemini-3.1-flash-lite`, autonomously deciding tool calls and arguments.
- **Approach B — Deterministic Ordered `BaseTool` Pipeline (`allow_tool_fallback=True`)**: `CrewExecutionService._run_tools_directly()` invokes the exact same `BaseTool._run(...)` implementations sequentially in `PlannedAction.order`.

| Metric (Observed on Same 3-Step Input) | Approach A: CrewAI Autonomous Agent | Approach B: Deterministic `BaseTool` Pipeline |
|---|---|---|
| **Observed End-to-End Execution Latency** | `~30s` (live `gemini-3.1-flash-lite`, observed in smoke verification) | `~0.42s` total HTTP cycle incl. SQLite (`EVAL-17`, stubbed planning LLM) |
| **Extra LLM Calls During Execution** | `2+` Gemini calls (reasoning + tool-call turns) | `0` extra LLM calls (reuses validated planning entities) |
| **Estimated Relative Model Cost** | Higher (planning call + agent system prompt + tool schemas × turns) | Lower (1 planning LLM call only) |
| **Persisted SQLite Output** | `1` meeting (`scheduled`), `1` draft (`status="draft"`), `1` reminder (`13:00`) | `1` meeting (`scheduled`), `1` draft (`status="draft"`), `1` reminder (`13:00`) |
| **Failure / Concurrency Behavior** | Triggered parallel tool calls on a single SQLAlchemy `Session` (required `RLock`); non-deterministic failure recovery if agent retries internally | Sequential execution halts cleanly on the failing step (`PARTIAL_FAILURE`), preserving step 1 and leaving step 3 `planned` |
| **Trade-Offs & Limitations** | Flexible for open-ended tool synthesis (email subject/body phrasing), but slower, higher cost, and vulnerable to `503`/parallel flush contention | Fast, repeatable, zero-extra-cost failure recovery (`simulate_failure_tool`), but relies on pre-extracted structured entities and templates |

### 4. Observed Live Gemini Model Benchmark (Same Input & Schema)

Measured directly against `LLMStructuredResponse` (`"Schedule a meeting with Usman tomorrow at 2 PM"`):

| Model Name | Observed Result | Latency | Notes / Failure Mode |
|---|---|---|---|
| `gemini-3-flash-preview` | **OK (`parsed=True`)** | `2.69s` | Fastest live response; configured as fallback #2 |
| `gemini-3.1-flash-lite-preview` | **OK (`parsed=True`)** | `3.06s` | Fast & reliable; configured as fallback #1 |
| `gemini-3.1-flash-lite` | **OK (`parsed=True`)** | `4.89s` (probe) / `~3.95s` (live `/chat`) | Selected primary model; verified with CrewAI tool calling |
| `gemini-3.5-flash-lite` | **ERR (`503 UNAVAILABLE`)** | `9.25s` | High-demand spikes during testing |
| `gemini-flash-lite-latest` | **ERR (`503 UNAVAILABLE`)** | `1.17s` | High-demand spike |
| `gemini-3.7-flash` | **ERR (`503 UNAVAILABLE`)** | `3.73s` | High-demand spike |
| `gemini-3.5-flash` / `3.6-flash` / `gemini-flash-latest` | **ERR (`504 DEADLINE_EXCEEDED`)** | `18.75s–19.67s` | Exceeded 20s request timeout |
| `gemini-pro-latest` / `gemini-3.1-pro-preview` | **ERR (`429 RESOURCE_EXHAUSTED`)** | `0.21s–0.39s` | Free-tier quota exhausted |
| `gemini-2.5-flash` / `gemini-2.5-flash-lite` | **ERR (`404 NOT_FOUND`)** | `0.21s` | Unavailable to new users on this key |

### 5. Deployment & Runtime Issues Faced and Resolved

1. **LLM Provider & Model Volatility (`402` / `404` / `503` / `504`):**
   - *Issue:* Mistral returned HTTP `402` (no API billing budget), `gemini-2.5-*` returned `404`, and `gemini-3.5-flash-lite` suffered live `503 UNAVAILABLE` spikes during interactive testing.
   - *Resolution:* Migrated to `google-genai`, benchmarked live available models, set `gemini-3.1-flash-lite` as primary with automatic failover across `[gemini-3.1-flash-lite-preview, gemini-3-flash-preview, gemini-flash-lite-latest]` on `503`/`429`/`504`/`404`, and tightened per-attempt timeout to `15s`.
2. **Slow FastAPI Startup (`crewai` Eager Import & Telemetry):**
   - *Issue:* Importing `crewai` at module load doubled FastAPI startup time (`3.84s` import) and initialized telemetry hooks.
   - *Resolution:* Lazy-loaded `crewai` and `app.tools.assistant_tools` inside `CrewExecutionService` with `CREWAI_DISABLE_TELEMETRY=true` and `OTEL_SDK_DISABLED=true`, cutting `app.main` import to `1.96s` and `lifespan` to `0.03s`.
3. **Concurrent CrewAI Tool Calls & SQLite Thread Safety:**
   - *Issue:* Live CrewAI parallel tool calling caused `SAWarning: Usage of the 'Session.add()' operation is not currently supported within the execution stage of the flush process` and `sqlite3.IntegrityError: UNIQUE constraint failed: meetings.user_id, meetings.task_id`, while Pydantic v2's `BaseTool` validation copied plain `list` audit fields.
   - *Resolution:* Wrapped tool persistence methods in `AssistantRepository` with `threading.RLock()` and introduced a thread-safe `ToolAuditLog` container (`ArbitraryTypes`) so concurrent CrewAI tool invocations serialize safely without duplicate-key crashes or lost audit events.
4. **Windows Port Binding (`[Errno 10048]` / `[WinError 10013]`) & Stale Reloaded Settings:**
   - *Issue:* Launching `uvicorn --reload --port 8080` while an earlier process held `8080` raised `WinError 10013` / `Errno 10048`, and `--reload` watching the root folder risked SQLite file writes triggering reloads or leaving `@lru_cache` settings stale.
   - *Resolution:* Standardized running `python -m uvicorn app.main:app --port 8080` (or `--reload --reload-dir app`) and added an OpenAPI schema check in Streamlit (`simulate_failure_tool` presence) to detect stale backend processes.
5. **JSON Serialization & Re-Approval State Loss:**
   - *Issue:* Saving ORM `datetime` values from workspace records inside `MessageDB.metadata_json` caused `TypeError: Object of type datetime is not JSON serializable`, and `ContextService` clearing `SIMULATED_COMPLETED` tasks prevented edits on approved actions from triggering re-approval.
   - *Resolution:* Serialized timestamps to ISO-8601 strings in `AssistantRepository._serialize_*` (with `json.dumps(..., default=str)`) and kept `SIMULATED_COMPLETED` tasks available in `ContextService` for `update_existing` re-approval flows.

---

## 07 / Evaluation Results (24 Cases)

Executed via [evaluation/run_evaluation.py](file:///d:/AI%20Personal%20Assistant/ai_personal_assistant/evaluation/run_evaluation.py) using deterministic LLM stubs for reproducible API/DB state checks alongside the live Gemini benchmark above:

- **Summary:** **`23 PASS` · `0 FAIL` · `1 NOT RUN`** (`EVAL-15` Feature 5 RAG explicitly marked `NOT RUN`).
- **Pytest Suite:** `24 passed` across [tests/](file:///d:/AI%20Personal%20Assistant/ai_personal_assistant/tests).

| ID | Feature | Category | Status | Latency | Verified Outcome |
|---|---|---|---|---|---|
| `EVAL-01` | Feature 1 · Intent | Happy path | **PASS** | `543.41ms` | Single-action lookup returned `Usman Tariq` |
| `EVAL-02` | Feature 1 · Intent | Edge (missing info) | **PASS** | `365.0ms` | Ordered 3-action extraction & missing `meeting_time` flagged (`awaiting_info`) |
| `EVAL-03` | Feature 1 · Intent | Edge (ambiguity) | **PASS** | `336.02ms` | Ambiguous `'Ahmed'` surfaced `Ahmed Khan` & `Ahmed Ali` |
| `EVAL-04` | Feature 1 · Intent | Edge (vague time) | **PASS** | `0.25ms` | Vague `'morning'` refused (`None`); `'2 PM'` normalized to `'14:00'` |
| `EVAL-05` | Feature 1 · Intent | Adversarial / invalid | **PASS** | `307.55ms` | Blank input → `422`, invalid timezone `Mars/Olympus` → `400` |
| `EVAL-06` | Feature 2 · Context | Happy (multi-turn) | **PASS** | `435.87ms` | Contextual updates merged time & participants without duplicate tasks |
| `EVAL-07` | Feature 2 · Context | Edge (interruption) | **PASS** | `370.88ms` | Side query answered while preserving pending meeting state |
| `EVAL-08` | Feature 2 · Context | Edge (restart) | **PASS** | `317.75ms` | Pending task & history resumed seamlessly after app restart |
| `EVAL-09` | Feature 3 · Memory | Happy (cross-session) | **PASS** | `432.15ms` | Cross-session defaults (`11:00`, `30m`) applied in fresh conversation |
| `EVAL-10` | Feature 3 · Memory | Edge (conflict) | **PASS** | `386.18ms` | `9 AM` internal meeting flagged conflict with `11:00` rule |
| `EVAL-11` | Feature 3 · Memory | Edge (update/delete) | **PASS** | `599.73ms` | Preference updated (`30`→`45`) and removed via natural language |
| `EVAL-12` | Feature 4 · Card | Happy (image chain) | **PASS** | `594.78ms` | Card extracted & chained `save_contact`→`draft_email`→`create_reminder` |
| `EVAL-13` | Feature 4 · Card | Edge (uncertain OCR) | **PASS** | `325.58ms` | Malformed/uncertain card fields (`email`, `phone`) blocked save until corrected |
| `EVAL-14` | Feature 4 · Card | Adversarial (dup/txt) | **PASS** | `344.4ms` | Duplicate contact flagged; unsupported `.txt` upload rejected (`400`) |
| `EVAL-15` | Feature 5 · RAG | Not implemented | **NOT RUN** | `0.0ms` | Optional Feature 5 (Knowledge-base / Document RAG) not implemented |
| `EVAL-16` | Feature 6 · CrewAI | Happy (approval gate) | **PASS** | `313.83ms` | Approval gate prevented SQLite writes before confirmation |
| `EVAL-17` | Feature 6 · CrewAI | Happy (tool chain + draft) | **PASS** | `416.37ms` | Persisted `1` meeting, `1` draft (`status='draft'`), `1` reminder |
| `EVAL-18` | Feature 6 · CrewAI | Edge (re-approval) | **PASS** | `625.32ms` | Edit to approved meeting required re-approval and updated in-place (`0` duplicates) |
| `EVAL-19` | Feature 7 · Failure | Failure (mid-chain) | **PASS** | `378.86ms` | Mid-chain `draft_email` failure reported `partial_failure` honestly |
| `EVAL-20` | Feature 7 · Failure | Recovery (retry) | **PASS** | `655.19ms` | Retry completed remaining steps with `0` duplicate meetings |
| `EVAL-21` | Feature 8 · Security | Adversarial (401 auth) | **PASS** | `259.22ms` | Missing/invalid auth tokens rejected with HTTP `401` (`REQUIRE_AUTH=True`) |
| `EVAL-22` | Feature 8 · Security | Adversarial (403 spoof) | **PASS** | `362.96ms` | Cross-user spoofing & reads blocked with HTTP `403` / empty isolation |
| `EVAL-23` | Feature 8 · Security | Adversarial (injection) | **PASS** | `432.65ms` | Prompt injection in card/chat could not switch `user_id` or bypass confirm |
| `EVAL-24` | Feature 8 · Security | Adversarial (secrets) | **PASS** | `0.03ms` | API keys (`AIza...`) & Bearer tokens (`sk-...`) scrubbed cleanly from errors |

---

## Setup & Running

1. **Install dependencies:**
   ```powershell
   cd "d:\AI Personal Assistant\ai_personal_assistant"
   pip install -r requirements.txt
   ```
2. **Configure `.env`** (set your own `GEMINI_API_KEY`):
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
5. **Run Automated Tests & Evaluation Harness:**
   ```powershell
   cd "d:\AI Personal Assistant"
   python -m pytest ai_personal_assistant/tests -v
   python ai_personal_assistant/evaluation/run_evaluation.py
   ```
