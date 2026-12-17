import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

# --- Environment & Model Setup ---
load_dotenv()
MODEL_NAME = "gemini-2.5-flash"
_llm = None

def get_llm() -> ChatGoogleGenerativeAI:
    """Return a cached Gemini chat model instance (created on first use)."""
    global _llm
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing. Add it to .env or enter it in settings.")
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=api_key)
    return _llm

# --- Graph State & Prompt ---
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Respond in clear, natural conversational text. "
    "Use markdown lists or code blocks only when helpful."
)

# --- Graph Node & Compilation ---
def chat_node(state: ChatState) -> dict:
    """Generate the next assistant message from conversation state."""
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = get_llm().invoke(messages)
    return {"messages": [response]}

checkpointer = InMemorySaver()
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)
chatbot = graph.compile(checkpointer=checkpointer)
