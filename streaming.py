import os
import streamlit as st
from langchain_core.messages import HumanMessage
from backend import chatbot
from db_helpers import extract_text

# --- Page Config & Session ---
st.set_page_config(page_title="Streaming LangGraph chatbot", page_icon=":material/bolt:")
st.title("Streaming LangGraph chatbot")
CONFIG = {"configurable": {"thread_id": "thread-1"}}
st.session_state.setdefault("message_history", [])

# --- Display Chat History ---
for msg in st.session_state["message_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Stream Response Token by Token ---
if user_input := st.chat_input("Type a message..."):
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY is missing. Add it to your .env file.")
    else:
        with st.chat_message("assistant"):
            stream = (
                extract_text(chunk)
                for chunk, meta in chatbot.stream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=CONFIG,
                    stream_mode="messages",
                )
                if meta.get("langgraph_node") == "chat_node"
            )
            ai_message = st.write_stream(stream)
        st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
