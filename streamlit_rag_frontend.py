import hashlib
import os
import uuid
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from db_helpers import extract_text
from voice_helpers import parse_voice_command, synthesize_speech, transcribe_audio
from streamlit_rag_backend import (
    chatbot,
    delete_thread,
    generate_smart_title,
    get_thread_title,
    ingest_pdf,
    rename_thread,
    retrieve_all_threads,
    save_thread_title,
    thread_document_metadata,
)

load_dotenv()

# --- Page Config ---
st.set_page_config(page_title="LangGraph AI Assistant", page_icon=":material/smart_toy:", layout="wide")

# --- Conversation & Helper Functions ---
SUGGESTIONS = {
    ":material/description: Summarize my PDF": "Summarize the key points from the uploaded PDF.",
    ":material/trending_up: Check AAPL stock": "What is the latest stock price for AAPL?",
    ":material/search: Latest AI news": "Search the web for the latest AI developments this week.",
    ":material/calculate: Quick calculation": "Calculate 18.5% of 2450 using the calculator.",
}

def start_new_chat() -> None:
    st.session_state["thread_id"] = str(uuid.uuid4())
    st.session_state["message_history"] = []
    st.session_state.pop("pending_prompt", None)

def load_conversation(thread_id: str) -> list[dict[str, str]]:
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    messages = (state.values or {}).get("messages", [])
    history = []
    for msg in messages:
        text = extract_text(msg).strip()
        if not text:
            continue
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": text})
        elif isinstance(msg, AIMessage):
            history.append({"role": "assistant", "content": text})
    return history

# --- Session Initialization ---
if "thread_id" not in st.session_state:
    saved = retrieve_all_threads()
    if saved:
        first_tid = saved[0]["thread_id"]
        st.session_state["thread_id"] = first_tid
        st.session_state["message_history"] = load_conversation(first_tid)
    else:
        start_new_chat()
st.session_state.setdefault("message_history", [])
st.session_state.setdefault("indexed_files", {})
if "pending_voice_toggle" in st.session_state:
    st.session_state["voice_reply_enabled"] = st.session_state.pop("pending_voice_toggle")
st.session_state.setdefault("voice_reply_enabled", True)
st.session_state.setdefault("voice_nonce", 0)
st.session_state.setdefault("last_audio_hash", None)
active_tid = str(st.session_state["thread_id"])
all_threads = retrieve_all_threads()
doc_meta = thread_document_metadata(active_tid)

# --- Sidebar: ChatGPT-Style Named History & PDF RAG ---
with st.sidebar:
    st.subheader("LangGraph AI")
    if st.button("New chat", icon=":material/add_comment:", type="primary", width="stretch"):
        start_new_chat()
        st.rerun()
    search_text = st.text_input("Search chats", placeholder="Search conversations...", label_visibility="collapsed")
    st.caption("Conversations")
    visible_threads = [
        t for t in all_threads
        if not search_text or search_text.lower() in t["title"].lower()
    ]
    if not visible_threads:
        st.caption("No conversations yet.")
    for item in visible_threads:
        tid, title = item["thread_id"], item["title"]
        icon = ":material/description:" if item.get("pdf_name") else ":material/chat_bubble_outline:"
        btn_type = "primary" if tid == active_tid else "secondary"
        if st.button(title, key=f"side_{tid}", icon=icon, type=btn_type, width="stretch"):
            st.session_state["thread_id"] = tid
            st.session_state["message_history"] = load_conversation(tid)
            st.rerun()

    # --- Persistent PDF Upload Section ---
    with st.container(border=True):
        st.caption("Document RAG")
        if doc_meta:
            st.badge(
                f"{doc_meta['filename']} ({doc_meta['chunks']} chunks)",
                icon=":material/check_circle:",
                color="green",
            )
        else:
            st.caption("Upload a PDF to chat with it.")
        uploaded_pdf = st.file_uploader("Upload PDF", type=["pdf"], key=f"pdf_{active_tid}", label_visibility="collapsed")
        if uploaded_pdf:
            already_indexed = st.session_state["indexed_files"].get(active_tid) == uploaded_pdf.name
            if not already_indexed and doc_meta.get("filename") != uploaded_pdf.name:
                if not os.getenv("GOOGLE_API_KEY", "").strip():
                    st.warning("Add GOOGLE_API_KEY in settings below before indexing PDFs.")
                else:
                    with st.status(f"Indexing {uploaded_pdf.name}...", expanded=True) as status_box:
                        try:
                            summary = ingest_pdf(uploaded_pdf.getvalue(), thread_id=active_tid, filename=uploaded_pdf.name)
                            st.session_state["indexed_files"][active_tid] = uploaded_pdf.name
                            status_box.update(
                                label=f"Indexed {summary['filename']} ({summary['chunks']} chunks)",
                                state="complete",
                                expanded=False,
                            )
                            st.rerun()
                        except Exception as exc:
                            status_box.update(label=f"PDF error: {exc}", state="error")

    # --- Voice Command Settings ---
    with st.container(border=True):
        st.caption("Voice commands")
        st.toggle("Speak voice replies", key="voice_reply_enabled")
        st.caption("Say 'New chat', 'Summarize PDF', 'List chats', or ask anything.")

    # --- API & LangSmith Status ---
    with st.expander("API & tracing", icon=":material/settings:"):
        has_google = bool(os.getenv("GOOGLE_API_KEY", "").strip())
        has_stock = bool(os.getenv("ALPHA_VANTAGE_API_KEY", "").strip())
        has_ls = bool(os.getenv("LANGCHAIN_API_KEY", "").strip() or os.getenv("LANGSMITH_API_KEY", "").strip())
        st.caption(f"Gemini: {'Configured' if has_google else 'Missing'} | Stocks: {'Configured' if has_stock else 'Optional'} | LangSmith: {'Active' if has_ls else 'Optional'}")
        google_input = st.text_input("Google API key", type="password", placeholder="Paste key for this session")
        if google_input:
            os.environ["GOOGLE_API_KEY"] = google_input.strip()
            st.toast("Google API key set for this session.", icon=":material/check:")
        stock_input = st.text_input("Alpha Vantage key", type="password", placeholder="Optional stock key")
        if stock_input:
            os.environ["ALPHA_VANTAGE_API_KEY"] = stock_input.strip()
            st.toast("Alpha Vantage key set for this session.", icon=":material/check:")

# --- Main Header Bar ---
active_title = get_thread_title(active_tid)
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader(active_title)
        st.badge("Gemini 2.5 Flash", icon=":material/psychology:", color="blue")
        if doc_meta:
            st.badge(doc_meta["filename"], icon=":material/description:", color="green")
    if st.session_state["message_history"] or doc_meta:
        with st.popover("Actions", icon=":material/more_horiz:"):
            updated_name = st.text_input("Rename chat", value=active_title, key=f"rename_input_{active_tid}")
            if st.button("Save name", icon=":material/check:", width="stretch"):
                rename_thread(active_tid, updated_name)
                st.rerun()
            if st.button("Delete chat", icon=":material/delete:", width="stretch"):
                delete_thread(active_tid)
                start_new_chat()
                st.rerun()

# --- Welcome Screen (Empty Chat) or Message History ---
if not st.session_state["message_history"]:
    with st.container(border=True):
        st.markdown("### How can I help you today?")
        st.caption("Ask questions, search the web, check stock prices, run math, or upload a PDF in the sidebar.")
        chosen = st.pills("Try a prompt:", list(SUGGESTIONS.keys()), label_visibility="collapsed")
        if chosen:
            st.session_state["pending_prompt"] = SUGGESTIONS[chosen]
            st.rerun()
else:
    for msg in st.session_state["message_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

if tts_bytes := st.session_state.pop("last_tts_audio", None):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(":material/volume_up: Spoken response")
        st.audio(tts_bytes, format="audio/wav", autoplay=True)

# --- Voice Command Bar & Chat Input ---
audio_clip = st.audio_input(
    "Voice command",
    key=f"voice_rec_{st.session_state['voice_nonce']}",
    label_visibility="collapsed",
)
if audio_clip is not None:
    audio_bytes = audio_clip.getvalue()
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()
    if audio_hash != st.session_state["last_audio_hash"]:
        st.session_state["last_audio_hash"] = audio_hash
        st.session_state["voice_nonce"] += 1
        with st.spinner("Listening to voice command..."):
            try:
                transcript = transcribe_audio(audio_bytes, getattr(audio_clip, "type", "audio/wav") or "audio/wav")
                action, payload = parse_voice_command(transcript)
                if action == "new_chat":
                    start_new_chat()
                    if st.session_state["voice_reply_enabled"]:
                        st.session_state["last_tts_audio"] = synthesize_speech("Started a new chat.")
                    st.toast("Started a new chat.", icon=":material/add_comment:")
                elif action == "voice_on":
                    st.session_state["pending_voice_toggle"] = True
                    st.session_state["last_tts_audio"] = synthesize_speech("Voice replies enabled.")
                    st.toast("Voice replies enabled.", icon=":material/volume_up:")
                elif action == "voice_off":
                    st.session_state["pending_voice_toggle"] = False
                    st.toast("Voice replies muted.", icon=":material/volume_off:")
                elif action == "list_chats":
                    names = ", ".join(t["title"] for t in all_threads[:8]) or "No conversations yet."
                    reply = f"Your recent conversations: {names}"
                    st.session_state["message_history"].append({"role": "user", "content": f":material/mic: {transcript}"})
                    st.session_state["message_history"].append({"role": "assistant", "content": reply})
                    if st.session_state["voice_reply_enabled"]:
                        st.session_state["last_tts_audio"] = synthesize_speech(reply)
                else:
                    st.session_state["pending_prompt"] = payload
                    st.session_state["pending_from_voice"] = True
                st.rerun()
            except Exception as exc:
                st.error(f"Voice error: {exc}")

typed_input = st.chat_input("Ask about your PDF, stocks, web search, or type a prompt...")
from_voice = st.session_state.pop("pending_from_voice", False)
user_input = typed_input or st.session_state.pop("pending_prompt", None)

if user_input:
    is_first_turn = not st.session_state["message_history"]
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    if not os.getenv("GOOGLE_API_KEY", "").strip():
        st.error("GOOGLE_API_KEY is missing. Add it to .env or enter it under API & tracing in the sidebar.")
    else:
        config = {
            "configurable": {"thread_id": active_tid},
            "metadata": {"thread_id": active_tid},
            "run_name": "chat_turn",
        }
        with st.chat_message("assistant"):
            status_holder = {"box": None, "tools": []}

            def ai_only_stream():
                for chunk, _ in chatbot.stream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=config,
                    stream_mode="messages",
                ):
                    if isinstance(chunk, ToolMessage):
                        tool_name = getattr(chunk, "name", "tool")
                        status_holder["tools"].append(tool_name)
                        if status_holder["box"] is None:
                            status_holder["box"] = st.status(f"Running {tool_name}...", expanded=True)
                        else:
                            status_holder["box"].update(label=f"Running {tool_name}...", state="running")
                    elif isinstance(chunk, AIMessage):
                        text = extract_text(chunk)
                        if text:
                            yield text

            try:
                ai_message = st.write_stream(ai_only_stream())
                if status_holder["box"] is not None:
                    used = ", ".join(dict.fromkeys(status_holder["tools"]))
                    status_holder["box"].update(label=f"Used {used}", state="complete", expanded=False)
                st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
                if is_first_turn or get_thread_title(active_tid) == "New chat":
                    save_thread_title(active_tid, generate_smart_title(user_input))
                if from_voice and st.session_state["voice_reply_enabled"]:
                    tts_wav = synthesize_speech(ai_message)
                    if tts_wav:
                        st.session_state["last_tts_audio"] = tts_wav
                st.rerun()
            except Exception as exc:
                st.error(f"Could not generate response: {exc}")
