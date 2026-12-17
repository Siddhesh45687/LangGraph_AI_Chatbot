import os
import streamlit as st
from langchain_core.messages import HumanMessage
from backend import chatbot
from db_helpers import extract_text

# --- Page Config & Session ---
st.set_page_config(page_title="Simple LangGraph chatbot", page_icon=":material/chat:")
st.title("Simple LangGraph chatbot")
CONFIG = {"configurable": {"thread_id": "thread-1"}}
st.session_state.setdefault("message_history", [])

# --- Display Existing Chat ---
for msg in st.session_state["message_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Handle New User Input ---
if user_input := st.chat_input("Type a message..."):
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY is missing. Add it to your .env file.")
    else:
        with st.chat_message("assistant"):
            response = chatbot.invoke({"messages": [HumanMessage(content=user_input)]}, config=CONFIG)
            ai_message = extract_text(response["messages"][-1])
            st.markdown(ai_message)
        st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
