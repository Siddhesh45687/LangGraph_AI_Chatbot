import os
import uuid
import streamlit as st
from langchain_core.messages import HumanMessage
from db_helpers import extract_text, make_chat_title
from langraph_database_backend import (
    chatbot,
    delete_thread,
    get_thread_title,
    rename_thread,
    retrieve_all_threads,
    save_thread_title,
)

# --- LangSmith & Page Config ---
os.environ.setdefault("LANGCHAIN_PROJECT", "simple-chatbot")
st.set_page_config(page_title="Persistent LangGraph chat", page_icon=":material/database:")

# --- Conversation Helpers ---
def new_chat() -> None:
    tid = str(uuid.uuid4())
    st.session_state["thread_id"] = tid
    st.session_state["message_history"] = []

def load_conversation(thread_id: str) -> list[dict[str, str]]:
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    messages = (state.values or {}).get("messages", [])
    return [
        {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": extract_text(m)}
        for m in messages
    ]

# --- Session Initialization ---
if "thread_id" not in st.session_state:
    threads = retrieve_all_threads()
    if threads:
        first_tid = threads[0]["thread_id"]
        st.session_state["thread_id"] = first_tid
        st.session_state["message_history"] = load_conversation(first_tid)
    else:
        st.session_state["thread_id"] = str(uuid.uuid4())
        st.session_state["message_history"] = []
st.session_state.setdefault("message_history", [])
active_tid = str(st.session_state["thread_id"])
saved_threads = retrieve_all_threads()

# --- Sidebar: ChatGPT-Style Named History ---
with st.sidebar:
    st.subheader("LangGraph chat")
    if st.button("New chat", icon=":material/add_comment:", type="primary", width="stretch"):
        new_chat()
        st.rerun()
    search_query = st.text_input("Search chats", placeholder="Search conversations...", label_visibility="collapsed")
    st.caption("Chat history")
    filtered = [
        t for t in saved_threads
        if not search_query or search_query.lower() in t["title"].lower()
    ]
    if not filtered:
        st.caption("No conversations yet.")
    for item in filtered:
        tid, title = item["thread_id"], item["title"]
        btn_type = "primary" if tid == active_tid else "secondary"
        if st.button(title, key=f"db_thread_{tid}", icon=":material/chat_bubble_outline:", type=btn_type, width="stretch"):
            st.session_state["thread_id"] = tid
            st.session_state["message_history"] = load_conversation(tid)
            st.rerun()

# --- Main Header & Rename/Delete Actions ---
active_title = get_thread_title(active_tid)
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    st.title(active_title)
    if st.session_state["message_history"]:
        with st.popover("Options", icon=":material/more_horiz:"):
            new_name = st.text_input("Rename chat", value=active_title, key=f"rename_{active_tid}")
            if st.button("Save name", icon=":material/check:", width="stretch"):
                rename_thread(active_tid, new_name)
                st.rerun()
            if st.button("Delete chat", icon=":material/delete:", width="stretch"):
                delete_thread(active_tid)
                new_chat()
                st.rerun()

# --- Render Messages & Stream Reply ---
for msg in st.session_state["message_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Message chatbot..."):
    if not st.session_state["message_history"] or get_thread_title(active_tid) == "New chat":
        save_thread_title(active_tid, make_chat_title(user_input))
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY is missing. Add it to your .env file.")
    else:
        config = {"configurable": {"thread_id": active_tid}, "run_name": "chat_turn"}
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
