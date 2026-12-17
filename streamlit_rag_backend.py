import contextvars
import json
import os
import shutil
import tempfile
from typing import Annotated, Any, TypedDict
import numpy as np
import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from db_helpers import (
    delete_thread_data,
    extract_text,
    get_sqlite_checkpointer,
    get_sqlite_connection,
    get_thread_info,
    list_threads,
    make_chat_title,
    rename_thread as _rename_thread,
    sync_threads_from_checkpoints,
    upsert_thread,
)

# --- 1. Environment & Paths ---
load_dotenv()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chatbot.db")
RAG_DIR = os.path.join(BASE_DIR, "rag_store")
os.environ.setdefault("LANGCHAIN_PROJECT", "langgraph-chatbot")
_ACTIVE_THREAD: contextvars.ContextVar[str | None] = contextvars.ContextVar("_active_thread", default=None)

# --- 2. Gemini LLM & Embeddings (Lazy & Cached) ---
_llm_cache: dict[str, Any] = {}
_emb_cache: dict[str, GoogleGenerativeAIEmbeddings] = {}

def _require_google_key() -> str:
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        raise ValueError("GOOGLE_API_KEY is missing. Add it in .env or sidebar settings.")
    return key

def get_llm() -> ChatGoogleGenerativeAI:
    key = _require_google_key()
    if f"base:{key}" not in _llm_cache:
        _llm_cache[f"base:{key}"] = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", temperature=0, google_api_key=key, max_retries=2
        )
    return _llm_cache[f"base:{key}"]

def get_llm_with_tools():
    key = _require_google_key()
    if f"tools:{key}" not in _llm_cache:
        _llm_cache[f"tools:{key}"] = get_llm().bind_tools(TOOLS)
    return _llm_cache[f"tools:{key}"]

def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    key = _require_google_key()
    if key not in _emb_cache:
        _emb_cache[key] = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=key)
    return _emb_cache[key]

# --- 3. Persistent PDF RAG Store (Disk + SQLite) ---
_RETRIEVER_CACHE: dict[str, Any] = {}

class _NumpyRetriever:
    """Disk-backed cosine similarity retriever used when faiss-cpu is not installed."""

    def __init__(self, docs: list[Document], vectors: np.ndarray, embeddings: GoogleGenerativeAIEmbeddings, k: int = 4):
        self.docs = docs
        self.vectors = vectors
        self.embeddings = embeddings
        self.k = k

    def invoke(self, query: str) -> list[Document]:
        q = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        q_norm = q / (np.linalg.norm(q) + 1e-10)
        d_norms = self.vectors / (np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-10)
        scores = d_norms @ q_norm
        top_idx = np.argsort(scores)[::-1][: self.k]
        return [self.docs[int(i)] for i in top_idx]

def _thread_rag_dir(thread_id: str) -> str:
    safe_id = "".join(c for c in str(thread_id) if c.isalnum() or c in ("-", "_"))
    return os.path.join(RAG_DIR, safe_id)

def _save_vector_store(chunks: list[Document], thread_id: str) -> Any:
    store_dir = _thread_rag_dir(thread_id)
    os.makedirs(store_dir, exist_ok=True)
    emb = get_embeddings()
    try:
        from langchain_community.vectorstores import FAISS
        vs = FAISS.from_documents(documents=chunks, embedding=emb)
        vs.save_local(store_dir)
        return vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    except ImportError:
        vectors = np.array(emb.embed_documents([c.page_content for c in chunks]), dtype=np.float32)
        np.savez_compressed(os.path.join(store_dir, "vectors.npz"), vectors=vectors)
        payload = [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks]
        with open(os.path.join(store_dir, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return _NumpyRetriever(chunks, vectors, emb, k=4)

def _get_retriever(thread_id: str | None) -> Any:
    if not thread_id:
        return None
    tid = str(thread_id)
    if tid in _RETRIEVER_CACHE:
        return _RETRIEVER_CACHE[tid]
    store_dir = _thread_rag_dir(tid)
    if not os.path.isdir(store_dir):
        return None
    emb = get_embeddings()
    if os.path.exists(os.path.join(store_dir, "index.faiss")):
        from langchain_community.vectorstores import FAISS
        vs = FAISS.load_local(store_dir, emb, allow_dangerous_deserialization=True)
        retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    elif os.path.exists(os.path.join(store_dir, "vectors.npz")):
        vectors = np.load(os.path.join(store_dir, "vectors.npz"))["vectors"]
        with open(os.path.join(store_dir, "chunks.json"), "r", encoding="utf-8") as f:
            docs = [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in json.load(f)]
        retriever = _NumpyRetriever(docs, vectors, emb, k=4)
    else:
        return None
    _RETRIEVER_CACHE[tid] = retriever
    return retriever

def ingest_pdf(file_bytes: bytes, thread_id: str, filename: str | None = None) -> dict[str, Any]:
    """Extract, split, embed, and persist a PDF index for the given thread."""
    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")
    if not thread_id:
        raise ValueError("thread_id is required.")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            temp_path = tmp.name
        docs = PyPDFLoader(temp_path).load()
        if not docs:
            raise ValueError("The PDF contains no readable text.")
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        ).split_documents(docs)
        if not chunks:
            raise ValueError("No text chunks extracted from the PDF.")
        tid = str(thread_id)
        _RETRIEVER_CACHE[tid] = _save_vector_store(chunks, tid)
        pdf_name = filename or os.path.basename(temp_path)
        upsert_thread(conn, tid, pdf_name=pdf_name, pdf_pages=len(docs), pdf_chunks=len(chunks))
        return {"filename": pdf_name, "documents": len(docs), "chunks": len(chunks)}
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

# --- 4. Tools ---
@tool
def web_search(query: str) -> dict[str, Any]:
    """Search the web for recent facts, news, or general external information."""
    try:
        from ddgs import DDGS
        results = list(DDGS().text(query, max_results=5))
        return {"query": query, "results": results}
    except ImportError:
        try:
            resp = requests.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1},
                timeout=12,
            )
            resp.raise_for_status()
            data = resp.json()
            topics = [t.get("Text") for t in data.get("RelatedTopics", [])[:5] if isinstance(t, dict) and t.get("Text")]
            return {"query": query, "abstract": data.get("AbstractText", ""), "related": topics}
        except Exception as e:
            return {"error": f"Web search unavailable (install ddgs for full search): {e}"}
    except Exception as e:
        return {"error": str(e)}

@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict[str, Any]:
    """Perform arithmetic on two numbers. Supported operations: add, sub, mul, div."""
    ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: None if b == 0 else a / b,
    }
    if operation not in ops:
        return {"error": f"Unsupported operation: {operation}"}
    result = ops[operation](first_num, second_num)
    if result is None:
        return {"error": "Division by zero is not allowed."}
    return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}

@tool
def get_stock_price(symbol: str) -> dict[str, Any]:
    """Fetch the latest stock quote for a ticker symbol (e.g., AAPL, TSLA, IBM)."""
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
    if not api_key:
        return {"error": "ALPHA_VANTAGE_API_KEY is not configured in .env or sidebar settings."}
    try:
        resp = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": "GLOBAL_QUOTE", "symbol": symbol.strip().upper(), "apikey": api_key},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        if "Global Quote" not in data or not data["Global Quote"]:
            return {"error": data.get("Note") or data.get("Information") or data.get("Error Message") or "No quote found."}
        return data["Global Quote"]
    except requests.RequestException as e:
        return {"error": str(e)}

@tool
def rag_tool(query: str, thread_id: str | None = None) -> dict[str, Any]:
    """Retrieve relevant passages from the PDF uploaded in the active chat thread."""
    tid = str(thread_id or _ACTIVE_THREAD.get() or "")
    retriever = _get_retriever(tid)
    if retriever is None:
        return {"error": "No PDF indexed for this chat. Upload a PDF first.", "query": query}
    try:
        docs = retriever.invoke(query)
        return {
            "query": query,
            "source_file": thread_document_metadata(tid).get("filename"),
            "context": [d.page_content for d in docs],
            "metadata": [d.metadata for d in docs],
        }
    except Exception as e:
        return {"error": str(e)}

TOOLS = [web_search, get_stock_price, calculator, rag_tool]

# --- 5. LangGraph Agent Workflow ---
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    """Run Gemini with tools bound and current thread context."""
    tid = (config or {}).get("configurable", {}).get("thread_id")
    token = _ACTIVE_THREAD.set(str(tid) if tid else None)
    try:
        system_msg = SystemMessage(
            content=(
                "You are a helpful AI assistant powered by Google Gemini.\n"
                "Available tools: web_search, get_stock_price, calculator, rag_tool.\n"
                f"Active thread_id: {tid}.\n"
                "Rules: For questions about an uploaded PDF, call rag_tool first. "
                "Use web_search for current news/facts, calculator for math, and get_stock_price for stocks. "
                "Never invent tool outputs; explain clearly if data or a PDF is unavailable."
            )
        )
        response = get_llm_with_tools().invoke([system_msg, *state["messages"]], config=config)
        return {"messages": [response]}
    finally:
        _ACTIVE_THREAD.reset(token)

_tool_node = ToolNode(TOOLS)

def _run_tools_with_thread(state: ChatState, config: RunnableConfig | None = None) -> dict:
    tid = (config or {}).get("configurable", {}).get("thread_id")
    token = _ACTIVE_THREAD.set(str(tid) if tid else None)
    try:
        return _tool_node.invoke(state, config=config)
    finally:
        _ACTIVE_THREAD.reset(token)

conn = get_sqlite_connection(DB_PATH)
checkpointer = get_sqlite_checkpointer(conn)
sync_threads_from_checkpoints(conn, checkpointer)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", _run_tools_with_thread)
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")
chatbot = graph.compile(checkpointer=checkpointer)

# --- 6. Thread History, Titles & Utility API ---
def retrieve_all_threads() -> list[dict[str, Any]]:
    sync_threads_from_checkpoints(conn, checkpointer)
    return list_threads(conn)

def generate_smart_title(first_message: str) -> str:
    """Create a concise 3-5 word ChatGPT-style title using Gemini, with instant fallback."""
    fallback = make_chat_title(first_message)
    if not os.getenv("GOOGLE_API_KEY", "").strip():
        return fallback
    try:
        prompt = (
            "Write a short 2 to 5 word title summarizing this chat prompt. "
            "Return ONLY the title text, with no quotes or trailing punctuation:\n\n"
            f"{first_message[:300]}"
        )
        msg = get_llm().invoke(prompt, config={"run_name": "generate_title"})
        title = " ".join(extract_text(msg).strip().strip('"\'').split())
        return title[:40] if title else fallback
    except Exception:
        return fallback

def save_thread_title(thread_id: str, title: str) -> None:
    upsert_thread(conn, thread_id, title=title)

def get_thread_title(thread_id: str) -> str:
    return get_thread_info(conn, thread_id)["title"]

def rename_thread(thread_id: str, new_title: str) -> None:
    _rename_thread(conn, thread_id, new_title)

def delete_thread(thread_id: str) -> None:
    tid = str(thread_id)
    _RETRIEVER_CACHE.pop(tid, None)
    shutil.rmtree(_thread_rag_dir(tid), ignore_errors=True)
    delete_thread_data(conn, checkpointer, tid)

def thread_has_document(thread_id: str) -> bool:
    return bool(thread_document_metadata(thread_id)) or os.path.isdir(_thread_rag_dir(str(thread_id)))

def thread_document_metadata(thread_id: str) -> dict[str, Any]:
    info = get_thread_info(conn, str(thread_id))
    if not info["pdf_name"]:
        return {}
    return {"filename": info["pdf_name"], "documents": info["pdf_pages"], "chunks": info["pdf_chunks"]}

def chat_with_gemini(user_input: str, thread_id: str) -> str:
    """CLI helper to send one message and print the response."""
    cfg = {"configurable": {"thread_id": str(thread_id)}}
    res = chatbot.invoke({"messages": [("human", user_input)]}, config=cfg)
    return str(res["messages"][-1].content)
