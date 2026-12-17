import os
import uuid
import streamlit as st
from langchain_core.messages import HumanMessage
from backend import chatbot
from db_helpers import extract_text, make_chat_title

# --- Page Config ---
st.set_page_config(page_title="Threaded LangGraph chatbot", page_icon=":material/forum:")

# --- Thread & History Helpers ---
def new_thread() -> None:
    tid = str(uuid.uuid4())
    st.session_state["thread_id"] = tid
    st.session_state["chat_threads"].append(tid)
    st.session_state["thread_titles"][tid] = "New chat"
    st.session_state["message_history"] = []

def load_conversation(thread_id: str) -> list[dict[str, str]]:
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    messages = (state.values or {}).get("messages", [])
    return [
        {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": extract_text(m)}
        for m in messages
    ]

# --- Session Initialization ---
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())
st.session_state.setdefault("chat_threads", [st.session_state["thread_id"]])
st.session_state.setdefault("thread_titles", {st.session_state["thread_id"]: "New chat"})
st.session_state.setdefault("message_history", [])
active_tid = st.session_state["thread_id"]

# --- Sidebar: ChatGPT-Style Named History ---
with st.sidebar:
    st.subheader("LangGraph chat")
    if st.button("New chat", icon=":material/add_comment:", type="primary", width="stretch"):
        new_thread()
        st.rerun()
    st.caption("Conversations")
    for tid in reversed(st.session_state["chat_threads"]):
        title = st.session_state["thread_titles"].get(tid, "New chat")
        btn_type = "primary" if tid == active_tid else "secondary"
        if st.button(title, key=f"thread_{tid}", icon=":material/chat_bubble_outline:", type=btn_type, width="stretch"):
            st.session_state["thread_id"] = tid
            st.session_state["message_history"] = load_conversation(tid)
            st.rerun()

# --- Main Chat Area ---
st.title(st.session_state["thread_titles"].get(active_tid, "New chat"))
for msg in st.session_state["message_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Streaming Response ---
if user_input := st.chat_input("Message chatbot..."):
    if st.session_state["thread_titles"].get(active_tid, "New chat") == "New chat":
        st.session_state["thread_titles"][active_tid] = make_chat_title(user_input)
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY is missing. Add it to your .env file.")
    else:
        config = {"configurable": {"thread_id": active_tid}}
        with st.chat_message("assistant"):
            stream = (
                extract_text(chunk)
                for chunk, meta in chatbot.stream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=config,
                    stream_mode="messages",
                )
                if meta.get("langgraph_node") == "chat_node"
            )
            ai_message = st.write_stream(stream)
        st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
        st.rerun()
