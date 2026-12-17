import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from db_helpers import (
    delete_thread_data,
    get_sqlite_checkpointer,
    get_sqlite_connection,
    get_thread_info,
    list_threads,
    make_chat_title,
    rename_thread as _rename_thread,
    sync_threads_from_checkpoints,
    upsert_thread,
)

# --- Environment & Model Setup ---
load_dotenv()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chatbot.db")
MODEL_NAME = "gemini-2.5-flash"
_llm_cache: dict[str, ChatGoogleGenerativeAI] = {}

def get_llm() -> ChatGoogleGenerativeAI:
    """Return a cached Gemini model for the current GOOGLE_API_KEY."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing. Add it to .env or enter it in the sidebar.")
    if api_key not in _llm_cache:
        _llm_cache[api_key] = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=api_key)
    return _llm_cache[api_key]

# --- Graph State & Node ---
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Always respond in clear, natural conversational text. "
    "Use markdown headings, lists, or code blocks only when helpful."
)

def chat_node(state: ChatState) -> dict:
    """Invoke Gemini with the system prompt and full thread history."""
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    return {"messages": [get_llm().invoke(messages)]}

# --- SQLite Checkpointer & Compiled Graph ---
conn = get_sqlite_connection(DB_PATH)
checkpointer = get_sqlite_checkpointer(conn)
sync_threads_from_checkpoints(conn, checkpointer)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)
chatbot = graph.compile(checkpointer=checkpointer)

# --- ChatGPT-Style Thread & Title Helpers ---
def retrieve_all_threads() -> list[dict]:
    """Return all threads with names and timestamps, newest first."""
    sync_threads_from_checkpoints(conn, checkpointer)
    return list_threads(conn)

def save_thread_title(thread_id: str, title: str) -> None:
    upsert_thread(conn, thread_id, title=title)

def get_thread_title(thread_id: str) -> str:
    return get_thread_info(conn, thread_id)["title"]

def rename_thread(thread_id: str, new_title: str) -> None:
    _rename_thread(conn, thread_id, new_title)

def delete_thread(thread_id: str) -> None:
    delete_thread_data(conn, checkpointer, thread_id)
