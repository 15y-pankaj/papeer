import html
import mimetypes

import streamlit as st
from dotenv import load_dotenv

from backend.api_client import APIClientError, PapeerAPIClient

load_dotenv()

st.set_page_config(page_title="Papeer", page_icon="📚", layout="wide")

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

_PROGRESS_MARKERS = {"complete": "✓", "running": "⏳", "error": "✗"}
_EXAMPLE_QUESTIONS = (
    "What are the main findings of my papers?",
    "How does retrieval-augmented generation work?",
    "Has this research claim been superseded?",
)


def _truncate_session_name(name: str, limit: int = 30) -> str:
    if len(name) <= limit:
        return name
    return f"{name[:limit - 1].rstrip()}…"


@st.cache_resource
def get_api_client() -> PapeerAPIClient:
    return PapeerAPIClient()


def _provider_error_message(code: str | None, fallback: str) -> str:
    if code == "credits_exhausted":
        return (
            "API credits or quota are exhausted. Please wait for the quota "
            "to reset/refill, or check your provider account."
        )
    if code == "rate_limited":
        return (
            "The provider is receiving too many requests. Please wait briefly "
            "and try again."
        )
    return fallback


def create_session(api: PapeerAPIClient) -> str:
    session = api.create_session()
    sid = session["id"]
    st.session_state.sessions_meta[sid] = session
    st.session_state.chats[sid] = []
    st.session_state.turns[sid] = 0
    return sid


def load_session_chats(api: PapeerAPIClient, session_id: str) -> list[dict]:
    try:
        return api.get_history(session_id)
    except Exception as exc:
        st.error(f"Could not restore chat history for this session: {exc}")
        return []


def switch_session(api: PapeerAPIClient, session_id: str) -> None:
    st.session_state.active_session_id = session_id
    if session_id not in st.session_state.chats:
        st.session_state.chats[session_id] = load_session_chats(api, session_id)
    if session_id not in st.session_state.turns:
        turn_count = sum(1 for m in st.session_state.chats[session_id] if m["role"] == "assistant")
        st.session_state.turns[session_id] = turn_count


def _activate_latest_session_after_delete(
    api: PapeerAPIClient, deleted_session_id: str
) -> None:
    st.session_state.sessions_meta.pop(deleted_session_id, None)
    st.session_state.chats.pop(deleted_session_id, None)
    st.session_state.turns.pop(deleted_session_id, None)
    for key in (
        f"processed_files_{deleted_session_id}",
        f"uploader_{deleted_session_id}",
        f"url_area_{deleted_session_id}",
        f"arxiv_input_{deleted_session_id}",
    ):
        st.session_state.pop(key, None)
    st.session_state.pop("pending_delete_session_id", None)

    remaining = sorted(
        st.session_state.sessions_meta.values(),
        key=lambda session: session["created_at"],
        reverse=True,
    )
    if remaining:
        switch_session(api, remaining[0]["id"])
    else:
        st.session_state.pop("active_session_id", None)
        new_session_id = create_session(api)
        st.session_state.active_session_id = new_session_id


@st.dialog("Delete this chat?")
def _confirm_session_delete(api: PapeerAPIClient, session_id: str) -> None:
    session = st.session_state.sessions_meta.get(session_id)
    if session is None:
        st.session_state.pop("pending_delete_session_id", None)
        return

    st.write("Delete this chat and its documents?")
    st.caption(session["name"])
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", key="cancel_session_delete"):
        st.session_state.pop("pending_delete_session_id", None)
        st.rerun()
    if confirm.button(
        "Delete chat",
        key="confirm_session_delete",
        type="primary",
    ):
        try:
            api.delete_session(session_id)
        except APIClientError as exc:
            st.error(f"Could not delete chat: {exc.user_message}")
            return
        try:
            _activate_latest_session_after_delete(api, session_id)
        except APIClientError as exc:
            st.error(
                "The chat was deleted, but a replacement chat could not be opened: "
                f"{exc.user_message}"
            )
            st.stop()
        st.rerun()


api = get_api_client()

# ── Bootstrap ──────────────────────────────────────────────────────────────────
try:
    sessions = api.list_sessions()
    st.session_state.sessions_meta = {session["id"]: session for session in sessions}
except APIClientError as exc:
    st.error(f"Papeer API unavailable: {exc}")
    st.session_state.sessions_meta = st.session_state.get("sessions_meta", {})
if "chats" not in st.session_state:
    st.session_state.chats = {}
if "turns" not in st.session_state:
    st.session_state.turns = {}
if (
    "active_session_id" not in st.session_state
    or st.session_state.active_session_id not in st.session_state.sessions_meta
):
    if st.session_state.sessions_meta:
        latest = max(
            st.session_state.sessions_meta.values(),
            key=lambda s: s["created_at"],
        )
        switch_session(api, latest["id"])
    else:
        try:
            st.session_state.active_session_id = create_session(api)
        except APIClientError as exc:
            st.error(f"Could not create a session: {exc}")
            st.stop()

active_sid = st.session_state.active_session_id

doc_titles_error = None
try:
    doc_titles = api.list_documents(active_sid)
except APIClientError as exc:
    doc_titles = None
    doc_titles_error = exc.user_message

theme_colors = (
    {
        "mode": "dark",
        "background": "#0B0B0F",
        "surface": "#15151C",
        "raised": "#1B1B24",
        "input": "#111117",
        "text": "#F5F5F7",
        "muted": "#A1A1AA",
        "border": "rgba(148, 163, 184, 0.22)",
        "accent": "#8B8CF6",
        "tag": "rgba(139, 140, 246, 0.12)",
        "submit_disabled_background": "#292932",
        "submit_disabled_text": "#858596",
    }
    if st.session_state.dark_mode
    else {
        "mode": "light",
        "background": "#F8F9FC",
        "surface": "#FFFFFF",
        "raised": "#F1F2F7",
        "input": "#FFFFFF",
        "text": "#202437",
        "muted": "#656B7A",
        "border": "rgba(100, 116, 139, 0.25)",
        "accent": "#5B5BD6",
        "tag": "rgba(99, 102, 241, 0.08)",
        "submit_disabled_background": "#ECECF2",
        "submit_disabled_text": "#656B7A",
    }
)

theme_css = """
    <style>
    :root {
        color-scheme: __MODE__;
        --papeer-background: __BACKGROUND__;
        --papeer-surface: __SURFACE__;
        --papeer-raised: __RAISED__;
        --papeer-input: __INPUT__;
        --papeer-text: __TEXT__;
        --papeer-muted: __MUTED__;
        --papeer-border: __BORDER__;
        --papeer-accent: __ACCENT__;
        --papeer-tag: __TAG__;
        --papeer-submit-disabled-background: __SUBMIT_DISABLED_BACKGROUND__;
        --papeer-submit-disabled-text: __SUBMIT_DISABLED_TEXT__;
    }
    body,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: var(--papeer-background);
        color: var(--papeer-text);
    }
    [data-testid="stSidebar"] {
        background-color: var(--papeer-surface);
        color: var(--papeer-text);
    }
    [data-testid="stHeader"] {
        background-color: var(--papeer-background);
    }
    [data-testid="stBottom"] {
        background: linear-gradient(transparent, var(--papeer-background) 35%);
    }
    [data-testid="stBottom"] > div {
        background-color: var(--papeer-background) !important;
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1080px;
        padding: 2.25rem 2rem 6rem;
    }
    [data-testid="stChatMessage"] {
        background-color: var(--papeer-raised);
        border: 1px solid var(--papeer-border);
        color: var(--papeer-text);
        border-radius: 1rem;
        padding: 0.85rem 1rem;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] *,
    [data-testid="stChatMessage"] summary,
    [data-testid="stChatMessage"] summary * {
        color: var(--papeer-text) !important;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stChatInput"] textarea {
        background-color: var(--papeer-input);
        border-color: var(--papeer-border);
        color: var(--papeer-text);
    }
    [data-testid="stChatInput"] > div:first-child {
        background-color: var(--papeer-surface) !important;
        border-color: var(--papeer-border);
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--papeer-muted);
        opacity: 1;
    }
    [data-testid="stChatInputSubmitButton"] {
        background-color: var(--papeer-accent);
        color: #FFFFFF;
    }
    [data-testid="stChatInputSubmitButton"]:disabled {
        background-color: var(--papeer-submit-disabled-background);
        border-color: var(--papeer-border);
        color: var(--papeer-submit-disabled-text);
    }
    [data-testid="stExpander"],
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--papeer-surface);
        border-color: var(--papeer-border);
    }
    [data-testid="stButton"] button[kind="secondary"] {
        background-color: var(--papeer-surface);
        border-color: var(--papeer-border);
        color: var(--papeer-text);
    }
    [data-testid="stButton"] button[kind="primary"] {
        background-color: var(--papeer-accent);
        border-color: var(--papeer-accent);
        color: #FFFFFF;
    }
    .st-key-theme_header [data-testid="stHorizontalBlock"],
    .st-key-session_rows [data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap;
        align-items: center;
        gap: 0.5rem;
    }
    .st-key-theme_header [data-testid="stColumn"],
    .st-key-session_rows [data-testid="stColumn"] {
        min-width: 0 !important;
    }
    .st-key-theme_header [data-testid="stColumn"]:first-child,
    .st-key-session_rows [data-testid="stColumn"]:first-child {
        flex: 1 1 auto !important;
    }
    .st-key-theme_header [data-testid="stColumn"]:last-child,
    .st-key-session_rows [data-testid="stColumn"]:last-child {
        flex: 0 0 2rem !important;
    }
    .st-key-theme_header [data-testid="stColumn"]:last-child [data-testid="stButton"] button,
    .st-key-session_rows [data-testid="stColumn"]:last-child [data-testid="stButton"] button {
        width: 2rem !important;
        min-width: 2rem !important;
        height: 2rem !important;
        min-height: 2rem !important;
        padding: 0 !important;
    }
    .document-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.35rem 0 1.25rem;
    }
    .document-tag {
        display: inline-block;
        max-width: 100%;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        border: 1px solid var(--papeer-border);
        border-radius: 999px;
        padding: 0.3rem 0.7rem;
        background: var(--papeer-tag);
        font-size: 0.82rem;
    }
    .sidebar-documents {
        display: flex;
        flex-direction: column;
        gap: 0.35rem;
        max-height: 220px;
        overflow-y: auto;
    }
    .sidebar-document {
        overflow-wrap: anywhere;
        border-radius: 0.5rem;
        padding: 0.35rem 0.5rem;
        background: var(--papeer-tag);
        font-size: 0.8rem;
    }
    @media (max-width: 700px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.25rem 0.8rem 5rem;
        }
        [data-testid="stChatMessage"] {
            padding: 0.6rem 0.7rem;
        }
        .document-tags {
            gap: 0.35rem;
        }
        .document-tag {
            font-size: 0.75rem;
            max-width: 100%;
        }
    }
    </style>
    """
for key, value in theme_colors.items():
    theme_css = theme_css.replace(f"__{key.upper()}__", value)
st.markdown(theme_css, unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    with st.container(key="theme_header"):
        brand, theme_control = st.columns(
            [1, 0.18],
            gap="small",
            vertical_alignment="center",
            wrap=False,
        )
        brand.markdown("### 📚 Papeer")
        if theme_control.button(
            "☀️" if st.session_state.dark_mode else "🌙",
            key="theme_toggle",
            help=(
                "Switch to light mode"
                if st.session_state.dark_mode
                else "Switch to dark mode"
            ),
            use_container_width=True,
        ):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()
    if st.button("+ New Chat", use_container_width=True):
        try:
            new_sid = create_session(api)
        except APIClientError as exc:
            st.error(f"Could not create a session: {exc}")
            st.stop()
        st.session_state.active_session_id = new_sid
        active_sid = new_sid
        st.rerun()
    st.markdown("#### 💬 Chats")

    sorted_sessions = sorted(
        st.session_state.sessions_meta.values(),
        key=lambda s: s["created_at"],
        reverse=True,
    )
    with st.container(height=230, border=False, key="session_rows"):
        for session in sorted_sessions:
            sid = session["id"]
            is_active = sid == st.session_state.active_session_id
            btn_type = "primary" if is_active else "secondary"
            session_button, delete_button = st.columns(
                [1, 0.16],
                gap="small",
                vertical_alignment="center",
                wrap=False,
            )
            if session_button.button(
                _truncate_session_name(session["name"]),
                key=f"sess_{sid}",
                use_container_width=True,
                type=btn_type,
                help=session["name"],
            ):
                if not is_active:
                    switch_session(api, sid)
                    st.rerun()
            if delete_button.button(
                "🗑",
                key=f"delete_session_{sid}",
                help="Delete this chat",
                use_container_width=True,
            ):
                st.session_state["pending_delete_session_id"] = sid
                st.rerun()

    st.divider()
    with st.expander("📄 Upload files", expanded=False):
        uploaded_files = st.file_uploader(
            "PDF, TXT, or Markdown",
            type=["pdf", "txt", "md", "markdown"],
            accept_multiple_files=True,
            key=f"uploader_{active_sid}",
        )
        if st.button("Add files", use_container_width=True, key="btn_add_files"):
            if uploaded_files:
                if len(uploaded_files) > 5:
                    st.error("Upload no more than five files at a time.")
                    st.stop()
                processed_key = f"processed_files_{active_sid}"
                if processed_key not in st.session_state:
                    st.session_state[processed_key] = set()
                with st.spinner("Processing files…"):
                    files_to_upload = [
                        file
                        for file in uploaded_files
                        if file.name not in st.session_state[processed_key]
                    ]
                    for file in uploaded_files:
                        if file.name in st.session_state[processed_key]:
                            st.info(f"Already loaded: {file.name}")
                    if not files_to_upload:
                        st.info("All selected files have already been loaded.")
                    else:
                        try:
                            results = api.upload_documents(
                                active_sid,
                                [
                                    (
                                        file.name,
                                        file.getvalue(),
                                        file.type
                                        or mimetypes.guess_type(file.name)[0]
                                        or "application/octet-stream",
                                    )
                                    for file in files_to_upload
                                ],
                            )
                            for result in results:
                                if result["ok"]:
                                    st.session_state[processed_key].add(
                                        result["filename"]
                                    )
                                    st.success(f"Added: {result['filename']}")
                                else:
                                    st.error(
                                        f"Failed: {result['filename']} — "
                                        f"{_provider_error_message(result.get('error_code'), result['error'])}"
                                    )
                        except APIClientError as exc:
                            st.error(f"File upload failed: {exc.user_message}")
                st.rerun()
            else:
                st.warning("No files selected.")

    with st.expander("🔗 Web URLs", expanded=False):
        url_input = st.text_area(
            "URLs (one per line)",
            key=f"url_area_{active_sid}",
            height=80,
            placeholder="https://example.com/paper",
        )
        if st.button("Load URLs", use_container_width=True, key="btn_load_urls"):
            urls = [url.strip() for url in url_input.splitlines() if url.strip()]
            if urls:
                if len(urls) > 5:
                    st.error("Load no more than five URLs at a time.")
                    st.stop()
                with st.spinner("Loading web pages…"):
                    try:
                        results = api.load_urls(active_sid, urls)
                        for result in results:
                            if result["ok"]:
                                st.success(f"Loaded: {result['url'][:60]}")
                            else:
                                st.error(
                                    f"Failed: {result['url'][:60]} — "
                                    f"{_provider_error_message(result.get('error_code'), result['error'])}"
                                )
                    except APIClientError as exc:
                        st.error(f"URL loading failed: {exc.user_message}")
                st.rerun()
            else:
                st.warning("Enter at least one URL.")

    with st.expander("📚 ArXiv", expanded=False):
        arxiv_title = st.text_input(
            "Paper title or ArXiv ID",
            key=f"arxiv_input_{active_sid}",
            placeholder="1706.03762 or Attention Is All You Need",
        )
        if st.button(
            "Load ArXiv paper", use_container_width=True, key="btn_load_arxiv"
        ):
            if arxiv_title.strip():
                with st.spinner("Loading from ArXiv…"):
                    try:
                        result = api.load_arxiv(active_sid, arxiv_title.strip())
                        st.success(f"Loaded: {result['title']}")
                    except APIClientError as exc:
                        st.error(f"ArXiv loading failed: {exc.user_message}")
                st.rerun()
            else:
                st.warning("Enter a paper title or ArXiv ID.")

    st.divider()
    st.markdown("#### 📄 Loaded documents")
    if doc_titles:
        sidebar_tags = "".join(
            f'<div class="sidebar-document">📄 {html.escape(title)}</div>'
            for title in doc_titles
        )
        st.markdown(
            f'<div class="sidebar-documents">{sidebar_tags}</div>',
            unsafe_allow_html=True,
        )
    elif doc_titles == []:
        st.caption("No documents in this chat yet.")
    elif doc_titles_error:
        st.caption(f"Could not load documents: {doc_titles_error}")

pending_delete_session_id = st.session_state.get("pending_delete_session_id")
if pending_delete_session_id:
    _confirm_session_delete(api, pending_delete_session_id)

# ── Page header ────────────────────────────────────────────────────────────────
st.title("Papeer")
st.caption("Explore your papers, search the web, and verify research claims.")

if doc_titles:
    tags = "".join(
        f'<span class="document-tag" title="{html.escape(title, quote=True)}">'
        f'{html.escape(title)}</span>'
        for title in doc_titles
    )
    st.markdown("**In this chat**")
    st.markdown(
        f'<div class="document-tags">{tags}</div>',
        unsafe_allow_html=True,
    )
elif doc_titles == []:
    st.caption("No documents in this chat yet. Add papers from the sidebar.")

st.divider()

# ── Chat display ───────────────────────────────────────────────────────────────

chat_history = st.session_state.chats.get(active_sid, [])
if not chat_history:
    with st.container(border=True):
        st.markdown("### Start a conversation")
        st.caption("Ask a question, or try one of these:")
        example_columns = st.columns(3)
        for index, question in enumerate(_EXAMPLE_QUESTIONS):
            if example_columns[index].button(
                question,
                key=f"example_question_{index}",
                use_container_width=True,
            ):
                st.session_state["suggested_prompt"] = question
                st.rerun()

for msg in chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "user" and msg.get("progress"):
            with st.expander("Workflow activity", expanded=False):
                for step in msg["progress"]:
                    if isinstance(step, dict):
                        marker = _PROGRESS_MARKERS.get(step.get("state"), "•")
                        label = step.get("message", "")
                    else:
                        marker, label = "•", step
                    st.markdown(f"- {marker} {label}")
        if msg["role"] == "assistant":
            with st.expander(f"Debug · turn {msg['turn']}", expanded=False):
                st.json(msg["graph_state"])

# ── Chat input ─────────────────────────────────────────────────────────────────
prompt = st.session_state.pop("suggested_prompt", None)
if prompt is None:
    prompt = st.chat_input("Ask about your papers, verify a claim, or search the web…")

if prompt:
    is_btw = prompt.strip().lower().startswith("/btw")

    if is_btw:
        query = prompt.strip()[4:].strip()

        with st.chat_message("user"):
            st.markdown(prompt)
            st.caption("Side channel — not saved to session history.")

        with st.chat_message("assistant"):
            if not query:
                st.markdown("Please add a question after `/btw`, e.g. `/btw What is attention?`")
            else:
                placeholder = st.empty()
                response_text = ""
                try:
                    for event in api.btw_stream(query):
                        if event["event"] == "token":
                            response_text += event["data"].get("text", "")
                            placeholder.markdown(response_text + "▌")
                        elif event["event"] == "error":
                            error = event["data"]
                            raise APIClientError(
                                502,
                                error.get("detail", "API error"),
                                code=error.get("code"),
                            )
                    placeholder.markdown(response_text or "No response generated.")
                except APIClientError as exc:
                    st.error(f"/btw request failed: {exc.user_message}")
            st.caption("Side channel — not saved to session history.")

    else:
        if active_sid not in st.session_state.chats:
            st.session_state.chats[active_sid] = []
        if active_sid not in st.session_state.turns:
            st.session_state.turns[active_sid] = 0

        st.session_state.turns[active_sid] += 1
        current_turn = st.session_state.turns[active_sid]

        user_message = {"role": "user", "content": prompt, "progress": []}
        with st.chat_message("user"):
            st.markdown(prompt)
            activity = st.status("Routing question...", expanded=True)
            progress_display = activity.empty()
        st.session_state.chats[active_sid].append(user_message)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            response_text = ""
            state_snapshot = {}
            completed = False
            try:
                for event in api.chat_stream(active_sid, prompt):
                    if event["event"] == "status":
                        message = event["data"].get("message")
                        if not message or message == "Preparing your session...":
                            continue
                        progress = user_message["progress"]
                        if progress:
                            progress[-1]["state"] = "complete"
                        progress.append({"message": message, "state": "running"})
                        activity.update(label=message, state="running", expanded=True)
                        progress_display.markdown(
                            "\n".join(
                                f"- {_PROGRESS_MARKERS[step['state']]} {step['message']}"
                                for step in progress
                            )
                        )
                    elif event["event"] == "token":
                        response_text += event["data"].get("text", "")
                        placeholder.markdown(response_text + "▌")
                    elif event["event"] == "done":
                        response_text = event["data"].get("answer") or response_text
                        state_snapshot = event["data"].get("graph_state", {})
                        completed = True
                    elif event["event"] == "error":
                        error = event["data"]
                        raise APIClientError(
                            502,
                            error.get("detail", "Chat request failed."),
                            code=error.get("code"),
                        )
                if not completed:
                    raise APIClientError(502, "The API stream ended before completion.")
                placeholder.markdown(response_text or "No response generated.")
                for step in user_message["progress"]:
                    step["state"] = "complete"
                progress_display.markdown(
                    "\n".join(
                        f"- {_PROGRESS_MARKERS[step['state']]} {step['message']}"
                        for step in user_message["progress"]
                    )
                )
                activity.update(label="Answer ready", state="complete", expanded=False)
            except APIClientError as exc:
                if user_message["progress"]:
                    user_message["progress"][-1]["state"] = "error"
                    progress_display.markdown(
                        "\n".join(
                            f"- {_PROGRESS_MARKERS[step['state']]} {step['message']}"
                            for step in user_message["progress"]
                        )
                    )
                activity.update(label="Request failed", state="error", expanded=True)
                st.error(f"Chat request failed: {exc.user_message}")

            if completed:
                with st.expander(f"Debug · turn {current_turn}", expanded=False):
                    st.json(state_snapshot)
                st.session_state.chats[active_sid].append(
                    {
                        "role": "assistant",
                        "content": response_text or "No response generated.",
                        "graph_state": state_snapshot,
                        "turn": current_turn,
                    }
                )