"""Streamlit UI for AI Personal Assistant (Features 1-4, 6, 7 & 8)."""

import os
import uuid
from dotenv import load_dotenv
import httpx
import streamlit as st

load_dotenv()


def detect_backend_url() -> str:
    """Return configured FASTAPI_URL if reachable, otherwise probe ports 8000 and 8080."""
    configured = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000").rstrip("/")
    candidates = [configured, "http://127.0.0.1:8000", "http://127.0.0.1:8080"]
    for url in dict.fromkeys(candidates):
        try:
            resp = httpx.get(f"{url}/health", timeout=1.5)
            if resp.status_code == 200:
                return url
        except Exception:
            continue
    return configured


st.set_page_config(
    page_title="AI Personal Assistant",
    page_icon="🤖",
    layout="wide",
)

st.title("AI Personal Assistant")
st.caption(
    "Features 1-4 & 6-8: Request Understanding · Context · Memory · Business Card · CrewAI Tools · Failure Recovery · Security & Isolation"
)

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_response" not in st.session_state:
    st.session_state.last_response = None
if "api_base_url" not in st.session_state:
    st.session_state.api_base_url = detect_backend_url()

with st.sidebar:
    st.header("Session Settings")
    api_base_url = st.text_input(
        "FastAPI Backend URL",
        value=st.session_state.api_base_url,
    ).rstrip("/")
    st.session_state.api_base_url = api_base_url

    user_id = st.selectbox("User Identity", ["user_1", "user_2", "custom"])
    if user_id == "custom":
        user_id = st.text_input("Custom User ID", value="user_custom")

    DEMO_TOKENS = {
        "user_1": "sk-user1-demo-token",
        "user_2": "sk-user2-demo-token",
    }
    auth_mode = st.selectbox(
        "Auth Mode (Feature 8)",
        [
            "Authenticated (Valid Token)",
            "Invalid Token (Test 401)",
            "Cross-User Spoof (Test 403)",
            "No Token Header",
        ],
    )
    auth_headers: dict[str, str] = {}
    if auth_mode == "Authenticated (Valid Token)" and user_id in DEMO_TOKENS:
        auth_headers["Authorization"] = f"Bearer {DEMO_TOKENS[user_id]}"
    elif auth_mode == "Invalid Token (Test 401)":
        auth_headers["Authorization"] = "Bearer sk-invalid-test-token"
    elif auth_mode == "Cross-User Spoof (Test 403)":
        other_user = "user_2" if user_id == "user_1" else "user_1"
        auth_headers["Authorization"] = f"Bearer {DEMO_TOKENS[other_user]}"

    simulate_failure_tool = st.selectbox(
        "Simulate Tool Failure (Feature 7)",
        [
            "None",
            "draft_email",
            "create_reminder",
            "create_or_update_meeting",
            "save_contact",
            "search_contact",
        ],
        help="Forces the selected CrewAI tool to fail during confirmation so partial failure & retry can be tested repeatably.",
    )
    failure_tool_param = None if simulate_failure_tool == "None" else simulate_failure_tool

    timezone = st.selectbox(
        "Timezone",
        ["Asia/Karachi", "UTC", "America/New_York", "Europe/London"],
    )

    conv_input = st.text_input(
        "Conversation ID",
        value=st.session_state.conversation_id,
    )
    if conv_input != st.session_state.conversation_id:
        st.session_state.conversation_id = conv_input

    col1, col2 = st.columns(2)
    with col1:
        if st.button("New Chat", use_container_width=True):
            st.session_state.conversation_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.session_state.last_response = None
            st.rerun()
    with col2:
        if st.button("Load History", use_container_width=True):
            try:
                resp = httpx.get(
                    f"{api_base_url}/conversations/{st.session_state.conversation_id}",
                    params={"user_id": user_id},
                    headers=auth_headers,
                    timeout=10.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.messages = [
                        {"role": m["role"], "content": m["content"]}
                        for m in data.get("messages", [])
                    ]
                    st.session_state.last_response = data.get("pending_task")
                    st.success("History loaded.")
                else:
                    st.error(f"Error {resp.status_code}: {resp.json().get('detail')}")
            except Exception as exc:
                st.error(f"Connection failed: {exc}")

    st.divider()
    try:
        health = httpx.get(f"{api_base_url}/health", timeout=3.0).json()
        st.success(
            f"Backend: {health['status']} | DB: {health['database_status']} | LLM configured: {health['llm_configured']}"
        )
    except Exception:
        detected = detect_backend_url()
        if detected != api_base_url:
            st.session_state.api_base_url = detected
            st.rerun()
        st.warning("FastAPI backend not reachable. Start it with uvicorn.")

    st.divider()
    st.subheader("Saved Preferences (Feature 3)")
    try:
        pref_resp = httpx.get(
            f"{api_base_url}/preferences",
            params={"user_id": user_id},
            headers=auth_headers,
            timeout=3.0,
        )
        if pref_resp.status_code == 200:
            prefs = pref_resp.json().get("preferences", [])
            if prefs:
                for p in prefs:
                    st.markdown(f"- `{p['preference_key']}`: **{p['preference_value']}**")
            else:
                st.caption("No saved preferences for this user.")
    except Exception:
        st.caption("Preferences unavailable while backend is offline.")

    st.divider()
    st.subheader("Business Card Upload (Feature 4)")
    uploaded_card = st.file_uploader(
        "Attach a business card image",
        type=["png", "jpg", "jpeg", "webp"],
        help="Upload a business card, then send an instruction in the chat box.",
    )
    if uploaded_card is not None:
        st.image(uploaded_card, caption=uploaded_card.name, use_container_width=True)

chat_col, inspect_col = st.columns([3, 2])

with chat_col:
    st.subheader("Conversation")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    prompt = st.chat_input(
        "Ask to schedule a meeting, save preferences, or process an uploaded business card..."
    )
    if prompt:
        display_prompt = (
            f"[Card: {uploaded_card.name}] {prompt}"
            if uploaded_card is not None
            else prompt
        )
        st.session_state.messages.append({"role": "user", "content": display_prompt})
        with st.chat_message("user"):
            st.write(display_prompt)

        try:
            if uploaded_card is not None:
                resp = httpx.post(
                    f"{api_base_url}/chat/upload",
                    data={
                        "user_id": user_id,
                        "conversation_id": st.session_state.conversation_id,
                        "message": prompt,
                        "timezone": timezone,
                        **({"simulate_failure_tool": failure_tool_param} if failure_tool_param else {}),
                    },
                    headers=auth_headers,
                    files={
                        "file": (
                            uploaded_card.name,
                            uploaded_card.getvalue(),
                            uploaded_card.type or "image/png",
                        )
                    },
                    timeout=45.0,
                )
            else:
                resp = httpx.post(
                    f"{api_base_url}/chat",
                    json={
                        "user_id": user_id,
                        "conversation_id": st.session_state.conversation_id,
                        "message": prompt,
                        "timezone": timezone,
                        "simulate_failure_tool": failure_tool_param,
                    },
                    headers=auth_headers,
                    timeout=35.0,
                )

            if resp.status_code == 200:
                data = resp.json()
                st.session_state.last_response = data
                assistant_text = data["assistant_message"]
                st.session_state.messages.append(
                    {"role": "assistant", "content": assistant_text}
                )
                with st.chat_message("assistant"):
                    st.write(assistant_text)
            else:
                detail = resp.json().get("detail", resp.text)
                st.error(f"API Error ({resp.status_code}): {detail}")
        except Exception as exc:
            st.error(f"Failed to reach FastAPI backend: {exc}")

with inspect_col:
    tab_intent, tab_workspace = st.tabs(
        ["Structured Understanding", "Workspace State (CrewAI Tools)"]
    )
    with tab_intent:
        if st.session_state.last_response:
            data = st.session_state.last_response
            st.markdown(f"**Task Status:** `{data.get('task_status') or data.get('status')}`")
            if "execution_note" in data:
                st.info(data["execution_note"])

            if data.get("applied_preferences"):
                st.success(f"Applied Preferences: {data['applied_preferences']}")
            if data.get("preference_conflicts"):
                st.warning("Preference Conflicts: " + " | ".join(data["preference_conflicts"]))

            if data.get("missing_information"):
                st.warning(f"Missing Info: {', '.join(data['missing_information'])}")
            if data.get("uncertain_card_fields"):
                st.warning(f"Uncertain Card Fields: {', '.join(data['uncertain_card_fields'])}")
            if data.get("duplicate_contacts"):
                st.warning("Duplicate Contact Detected")
                st.json(data["duplicate_contacts"])
            if data.get("ambiguous_contacts"):
                st.warning("Ambiguous Contacts Detected")
                st.json(data["ambiguous_contacts"])
            if data.get("extracted_card"):
                st.markdown("**Extracted Business Card**")
                st.json(data["extracted_card"])

            st.markdown("**Ordered Actions**")
            st.json(data.get("actions", []))

            st.markdown("**Extracted Entities**")
            st.json(data.get("extracted_entities") or data.get("entities") or {})
        else:
            st.info("Send a message to inspect structured intent, memory, card extraction, and state.")

    with tab_workspace:
        st.caption(f"Persisted SQLite state for `{user_id}` (strictly isolated per user).")
        try:
            ws_resp = httpx.get(
                f"{api_base_url}/workspace",
                params={"user_id": user_id},
                headers=auth_headers,
                timeout=3.0,
            )
            if ws_resp.status_code == 200:
                ws = ws_resp.json()
                st.markdown(f"**Meetings ({len(ws.get('meetings', []))})**")
                if ws.get("meetings"):
                    st.json(ws["meetings"])
                else:
                    st.caption("No scheduled meetings yet.")

                st.markdown(f"**Email Drafts ({len(ws.get('email_drafts', []))}) — never sent**")
                if ws.get("email_drafts"):
                    st.json(ws["email_drafts"])
                else:
                    st.caption("No email drafts yet.")

                st.markdown(f"**Reminders ({len(ws.get('reminders', []))})**")
                if ws.get("reminders"):
                    st.json(ws["reminders"])
                else:
                    st.caption("No reminders yet.")

                st.markdown(f"**Contacts ({len(ws.get('contacts', []))})**")
                if ws.get("contacts"):
                    st.json(ws["contacts"])
                else:
                    st.caption("No contacts yet.")
            else:
                st.warning(f"Workspace endpoint returned {ws_resp.status_code}")
        except Exception:
            st.caption("Workspace unavailable while backend is offline.")
