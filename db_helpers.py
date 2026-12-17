import json
import os
import random
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Iterator, Sequence
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

# --- Message & Title Helpers ---
def extract_text(message: Any) -> str:
    """Extract plain text from a string, dict block list, or LangChain message."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""

def make_chat_title(text: str, max_len: int = 36) -> str:
    """Turn a user prompt into a short ChatGPT-style sidebar title."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return "New chat"
    title = cleaned[0].upper() + cleaned[1:]
    if len(title) <= max_len:
        return title
    cutoff = title[:max_len].rsplit(" ", 1)[0]
    return (cutoff if len(cutoff) >= 12 else title[:max_len - 3]) + "..."

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

# --- Built-in SQLite Checkpointer Fallback ---
class LocalSqliteSaver(BaseCheckpointSaver[str]):
    """Lightweight SQLite checkpointer compatible with LangGraph's checkpoint schema."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        super().__init__()
        self.conn = conn
        self._lock = threading.RLock()

    def setup(self) -> None:
        with self._lock:
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT,
                    checkpoint BLOB,
                    metadata BLOB,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )"""
            )
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT,
                    value BLOB,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                )"""
            )
            self.conn.commit()

    def _load_writes(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> list:
        rows = self.conn.execute(
            """SELECT task_id, channel, type, value FROM writes
               WHERE thread_id=? AND checkpoint_ns=? AND checkpoint_id=?
               ORDER BY task_path, task_id, idx""",
            (thread_id, checkpoint_ns, checkpoint_id),
        ).fetchall()
        return [(tid, ch, self.serde.loads_typed((t, v))) for tid, ch, t, v in rows]

    def _decode_metadata(self, meta_blob: bytes | None) -> dict[str, Any]:
        if not meta_blob:
            return {}
        if meta_blob.lstrip().startswith(b"{"):
            return self.serde.loads_typed(("json", meta_blob))
        data = self.serde.loads_typed(("msgpack", meta_blob))
        return data if isinstance(data, dict) else {}

    def _row_to_tuple(self, row: tuple) -> CheckpointTuple:
        tid, ns, cid, parent_id, cp_type, cp_blob, meta_blob = row
        checkpoint = self.serde.loads_typed((cp_type, cp_blob))
        metadata = self._decode_metadata(meta_blob)
        parent_cfg = (
            {"configurable": {"thread_id": tid, "checkpoint_ns": ns, "checkpoint_id": parent_id}}
            if parent_id else None
        )
        return CheckpointTuple(
            config={"configurable": {"thread_id": tid, "checkpoint_ns": ns, "checkpoint_id": cid}},
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_cfg,
            pending_writes=self._load_writes(tid, ns, cid),
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        tid = str(config["configurable"]["thread_id"])
        ns = config["configurable"].get("checkpoint_ns", "")
        cid = get_checkpoint_id(config)
        with self._lock:
            if cid:
                row = self.conn.execute(
                    "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata "
                    "FROM checkpoints WHERE thread_id=? AND checkpoint_ns=? AND checkpoint_id=?",
                    (tid, ns, cid),
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata "
                    "FROM checkpoints WHERE thread_id=? AND checkpoint_ns=? ORDER BY checkpoint_id DESC LIMIT 1",
                    (tid, ns),
                ).fetchone()
            return self._row_to_tuple(row) if row else None

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        clauses, params = [], []
        if config:
            clauses.append("thread_id=?")
            params.append(str(config["configurable"]["thread_id"]))
            if "checkpoint_ns" in config["configurable"]:
                clauses.append("checkpoint_ns=?")
                params.append(config["configurable"]["checkpoint_ns"])
        if before and (before_id := get_checkpoint_id(before)):
            clauses.append("checkpoint_id < ?")
            params.append(before_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata "
            f"FROM checkpoints {where} ORDER BY checkpoint_id DESC"
        )
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        count = 0
        for row in rows:
            metadata = self._decode_metadata(row[6])
            if filter and not all(metadata.get(k) == v for k, v in filter.items()):
                continue
            yield self._row_to_tuple(row)
            count += 1
            if limit is not None and count >= limit:
                break

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        tid = str(config["configurable"]["thread_id"])
        ns = config["configurable"].get("checkpoint_ns", "")
        parent_id = config["configurable"].get("checkpoint_id")
        cp_type, cp_blob = self.serde.dumps_typed(checkpoint)
        meta_blob = json.dumps(get_checkpoint_metadata(config, metadata), default=str).encode("utf-8")
        with self._lock:
            self.conn.execute(
                """INSERT OR REPLACE INTO checkpoints
                   (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (tid, ns, checkpoint["id"], parent_id, cp_type, cp_blob, meta_blob),
            )
            self.conn.commit()
        return {"configurable": {"thread_id": tid, "checkpoint_ns": ns, "checkpoint_id": checkpoint["id"]}}

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        tid = str(config["configurable"]["thread_id"])
        ns = config["configurable"].get("checkpoint_ns", "")
        cid = config["configurable"]["checkpoint_id"]
        with self._lock:
            for idx, (channel, value) in enumerate(writes):
                mapped_idx = WRITES_IDX_MAP.get(channel, idx)
                val_type, val_blob = self.serde.dumps_typed(value)
                self.conn.execute(
                    """INSERT OR IGNORE INTO writes
                       (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, value)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (tid, ns, cid, task_id, task_path, mapped_idx, channel, val_type, val_blob),
                )
            self.conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        tid = str(thread_id)
        with self._lock:
            self.conn.execute("DELETE FROM checkpoints WHERE thread_id=?", (tid,))
            self.conn.execute("DELETE FROM writes WHERE thread_id=?", (tid,))
            self.conn.commit()

    def get_next_version(self, current: str | None, channel: None) -> str:
        cur = 0 if current is None else (current if isinstance(current, int) else int(current.split(".")[0]))
        return f"{cur + 1:032}.{random.random():016}"

# --- SQLite Checkpointer & Thread Metadata Store ---
_DB_LOCK = threading.RLock()

def get_sqlite_connection(db_path: str) -> sqlite3.Connection:
    """Open a thread-safe SQLite connection and initialize metadata tables."""
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    conn = sqlite3.connect(database=db_path, check_same_thread=False)
    with _DB_LOCK:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS chat_threads (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                pdf_name TEXT,
                pdf_pages INTEGER DEFAULT 0,
                pdf_chunks INTEGER DEFAULT 0
            )"""
        )
        conn.commit()
    return conn

def get_sqlite_checkpointer(conn: sqlite3.Connection) -> BaseCheckpointSaver:
    """Use langgraph-checkpoint-sqlite if installed, otherwise LocalSqliteSaver."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        saver = SqliteSaver(conn=conn)
    except ImportError:
        saver = LocalSqliteSaver(conn=conn)
    saver.setup()
    return saver

def sync_threads_from_checkpoints(conn: sqlite3.Connection, checkpointer: BaseCheckpointSaver) -> None:
    """Backfill ChatGPT-style titles for any existing threads stored in checkpoints."""
    with _DB_LOCK:
        existing = {r[0] for r in conn.execute("SELECT thread_id FROM chat_threads").fetchall()}
        cp_threads = [r[0] for r in conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()]
        for tid in cp_threads:
            if tid in existing:
                continue
            title = "Previous chat"
            ts = _now_iso()
            latest = checkpointer.get_tuple({"configurable": {"thread_id": tid}})
            if latest and latest.checkpoint:
                ts = latest.checkpoint.get("ts") or ts
                for msg in latest.checkpoint.get("channel_values", {}).get("messages", []):
                    if isinstance(msg, HumanMessage):
                        title = make_chat_title(extract_text(msg))
                        break
            conn.execute(
                "INSERT OR IGNORE INTO chat_threads (thread_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (tid, title, ts, ts),
            )
        conn.commit()

def upsert_thread(
    conn: sqlite3.Connection,
    thread_id: str,
    title: str | None = None,
    pdf_name: str | None = None,
    pdf_pages: int | None = None,
    pdf_chunks: int | None = None,
) -> None:
    """Create or update a conversation's title, timestamp, and optional PDF metadata."""
    tid, now = str(thread_id), _now_iso()
    with _DB_LOCK:
        row = conn.execute("SELECT title, pdf_name, pdf_pages, pdf_chunks FROM chat_threads WHERE thread_id=?", (tid,)).fetchone()
        if row is None:
            conn.execute(
                """INSERT INTO chat_threads (thread_id, title, created_at, updated_at, pdf_name, pdf_pages, pdf_chunks)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (tid, title or "New chat", now, now, pdf_name, pdf_pages or 0, pdf_chunks or 0),
            )
        else:
            conn.execute(
                """UPDATE chat_threads
                   SET title=?, updated_at=?, pdf_name=?, pdf_pages=?, pdf_chunks=?
                   WHERE thread_id=?""",
                (
                    title if title is not None else row[0],
                    now,
                    pdf_name if pdf_name is not None else row[1],
                    pdf_pages if pdf_pages is not None else row[2],
                    pdf_chunks if pdf_chunks is not None else row[3],
                    tid,
                ),
            )
        conn.commit()

def list_threads(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all conversations ordered from most recently updated to oldest."""
    with _DB_LOCK:
        rows = conn.execute(
            "SELECT thread_id, title, updated_at, pdf_name, pdf_pages, pdf_chunks FROM chat_threads ORDER BY updated_at DESC"
        ).fetchall()
    return [
        {
            "thread_id": r[0],
            "title": r[1],
            "updated_at": r[2],
            "pdf_name": r[3],
            "pdf_pages": r[4] or 0,
            "pdf_chunks": r[5] or 0,
        }
        for r in rows
    ]

def get_thread_info(conn: sqlite3.Connection, thread_id: str) -> dict[str, Any]:
    """Fetch title and PDF metadata for a single conversation thread."""
    with _DB_LOCK:
        row = conn.execute(
            "SELECT title, pdf_name, pdf_pages, pdf_chunks FROM chat_threads WHERE thread_id=?",
            (str(thread_id),),
        ).fetchone()
    if not row:
        return {"title": "New chat", "pdf_name": None, "pdf_pages": 0, "pdf_chunks": 0}
    return {"title": row[0], "pdf_name": row[1], "pdf_pages": row[2] or 0, "pdf_chunks": row[3] or 0}

def rename_thread(conn: sqlite3.Connection, thread_id: str, new_title: str) -> None:
    """Rename a conversation in SQLite."""
    clean = " ".join((new_title or "").split()).strip() or "New chat"
    upsert_thread(conn, str(thread_id), title=clean)

def delete_thread_data(conn: sqlite3.Connection, checkpointer: BaseCheckpointSaver, thread_id: str) -> None:
    """Delete checkpoints and metadata for a conversation thread."""
    tid = str(thread_id)
    with _DB_LOCK:
        if hasattr(checkpointer, "delete_thread"):
            checkpointer.delete_thread(tid)
        else:
            conn.execute("DELETE FROM checkpoints WHERE thread_id=?", (tid,))
            conn.execute("DELETE FROM writes WHERE thread_id=?", (tid,))
        conn.execute("DELETE FROM chat_threads WHERE thread_id=?", (tid,))
        conn.commit()
