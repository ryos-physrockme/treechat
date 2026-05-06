"""
TreeChat — ツリー型AIチャット & メモ管理アプリ
FastAPI バックエンド
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator, Optional

import httpx
import tiktoken
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Paths & database
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
DB_PATH = BASE_DIR / "treechat.db"


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id         TEXT PRIMARY KEY,
            name       TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS nodes (
            id              TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            parent_id       TEXT,
            type            TEXT NOT NULL,
            content         TEXT NOT NULL,
            enabled         INTEGER NOT NULL DEFAULT 1,
            created_at      TEXT NOT NULL,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id),
            FOREIGN KEY (parent_id)       REFERENCES nodes(id)
        );

        CREATE TABLE IF NOT EXISTS settings (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    defaults = {
        "ai_provider": "openai",
        "api_base_url": "https://api.openai.com/v1",
        "api_key": "",
        "model": "gpt-4o-mini",
        "context_window": "128000",
        "summarize_threshold": "0.7",
    }
    for k, v in defaults.items():
        conn.execute(
            "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v)
        )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    STATIC_DIR.mkdir(exist_ok=True)
    init_db()
    yield


app = FastAPI(title="TreeChat", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------
_ENCODER = None


def count_tokens(text: str) -> int:
    global _ENCODER
    try:
        if _ENCODER is None:
            _ENCODER = tiktoken.get_encoding("cl100k_base")
        return len(_ENCODER.encode(text))
    except Exception:
        # Rough fallback: ~3 chars per token (handles Japanese)
        return max(1, len(text) // 3)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _get_settings(conn: sqlite3.Connection) -> dict:
    rows = conn.execute("SELECT key, value FROM settings").fetchall()
    return {r["key"]: r["value"] for r in rows}


def _get_node_path(conn: sqlite3.Connection, node_id: str) -> list[dict]:
    """Return ancestor chain from root → node_id (inclusive)."""
    path: list[dict] = []
    current = node_id
    while current:
        row = conn.execute("SELECT * FROM nodes WHERE id=?", (current,)).fetchone()
        if not row:
            break
        path.append(dict(row))
        current = row["parent_id"]
    path.reverse()
    return path


def _delete_subtree(conn: sqlite3.Connection, node_id: str) -> None:
    children = conn.execute(
        "SELECT id FROM nodes WHERE parent_id=?", (node_id,)
    ).fetchall()
    for c in children:
        _delete_subtree(conn, c["id"])
    conn.execute("DELETE FROM nodes WHERE id=?", (node_id,))


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class ConversationCreate(BaseModel):
    name: str


class NodeCreate(BaseModel):
    conversation_id: str
    parent_id: Optional[str] = None
    type: str  # system | user | assistant | summary
    content: str


class NodeUpdate(BaseModel):
    content: Optional[str] = None
    enabled: Optional[bool] = None


class ChatRequest(BaseModel):
    node_id: str  # parent node to respond to (must be user/system)
    stream: bool = True


class SummarizeRequest(BaseModel):
    node_ids: list[str]
    conversation_id: str


class SettingsUpdate(BaseModel):
    ai_provider: Optional[str] = None
    api_base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    context_window: Optional[str] = None
    summarize_threshold: Optional[str] = None


# ---------------------------------------------------------------------------
# API — Conversations
# ---------------------------------------------------------------------------
@app.get("/api/conversations")
def list_conversations():
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM conversations ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/api/conversations", status_code=201)
def create_conversation(data: ConversationCreate):
    conn = get_db()
    cid = str(uuid.uuid4())
    now = datetime.now().isoformat()
    conn.execute(
        "INSERT INTO conversations VALUES (?,?,?)", (cid, data.name, now)
    )
    conn.commit()
    conn.close()
    return {"id": cid, "name": data.name, "created_at": now}


@app.get("/api/conversations/{conv_id}")
def get_conversation(conv_id: str):
    conn = get_db()
    conv = conn.execute(
        "SELECT * FROM conversations WHERE id=?", (conv_id,)
    ).fetchone()
    if not conv:
        raise HTTPException(404, "Conversation not found")
    nodes = conn.execute(
        "SELECT * FROM nodes WHERE conversation_id=? ORDER BY created_at",
        (conv_id,),
    ).fetchall()
    conn.close()
    return {"conversation": dict(conv), "nodes": [dict(n) for n in nodes]}


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: str):
    conn = get_db()
    conn.execute("DELETE FROM nodes WHERE conversation_id=?", (conv_id,))
    conn.execute("DELETE FROM conversations WHERE id=?", (conv_id,))
    conn.commit()
    conn.close()
    return {"ok": True}


# ---------------------------------------------------------------------------
# API — Nodes
# ---------------------------------------------------------------------------
@app.post("/api/nodes", status_code=201)
def create_node(data: NodeCreate):
    conn = get_db()
    nid = str(uuid.uuid4())
    now = datetime.now().isoformat()
    conn.execute(
        "INSERT INTO nodes (id,conversation_id,parent_id,type,content,enabled,created_at)"
        " VALUES (?,?,?,?,?,1,?)",
        (nid, data.conversation_id, data.parent_id, data.type, data.content, now),
    )
    conn.commit()
    conn.close()
    return {
        "id": nid,
        "conversation_id": data.conversation_id,
        "parent_id": data.parent_id,
        "type": data.type,
        "content": data.content,
        "enabled": True,
        "created_at": now,
        "token_count": count_tokens(data.content),
    }


@app.put("/api/nodes/{node_id}")
def update_node(node_id: str, data: NodeUpdate):
    conn = get_db()
    node = conn.execute("SELECT * FROM nodes WHERE id=?", (node_id,)).fetchone()
    if not node:
        raise HTTPException(404, "Node not found")
    if data.content is not None:
        conn.execute("UPDATE nodes SET content=? WHERE id=?", (data.content, node_id))
    if data.enabled is not None:
        conn.execute(
            "UPDATE nodes SET enabled=? WHERE id=?",
            (1 if data.enabled else 0, node_id),
        )
    conn.commit()
    updated = conn.execute("SELECT * FROM nodes WHERE id=?", (node_id,)).fetchone()
    conn.close()
    result = dict(updated)
    result["token_count"] = count_tokens(result["content"])
    return result


@app.delete("/api/nodes/{node_id}")
def delete_node(node_id: str):
    conn = get_db()
    _delete_subtree(conn, node_id)
    conn.commit()
    conn.close()
    return {"ok": True}


@app.get("/api/nodes/{node_id}/path")
def get_node_path(node_id: str):
    """Return the path from root to node with token usage stats."""
    conn = get_db()
    path = _get_node_path(conn, node_id)
    settings = _get_settings(conn)
    conn.close()

    total_tokens = sum(
        count_tokens(n["content"]) for n in path if n["enabled"]
    )
    ctx_window = int(settings.get("context_window", 128000))
    usage_pct = (total_tokens / ctx_window * 100) if ctx_window > 0 else 0.0

    return {
        "path": path,
        "total_tokens": total_tokens,
        "context_window": ctx_window,
        "usage_pct": round(usage_pct, 2),
    }


# ---------------------------------------------------------------------------
# API — Chat (streaming)
# ---------------------------------------------------------------------------
@app.post("/api/chat")
async def chat(req: ChatRequest):
    conn = get_db()
    settings = _get_settings(conn)
    path = _get_node_path(conn, req.node_id)
    node_row = conn.execute("SELECT * FROM nodes WHERE id=?", (req.node_id,)).fetchone()
    conn.close()

    if not node_row:
        raise HTTPException(404, "Node not found")

    # Build message list
    messages: list[dict] = []
    for n in path:
        if not n["enabled"]:
            continue
        role = n["type"]
        if role == "summary":
            role = "user"
        if role in ("system", "user", "assistant"):
            messages.append({"role": role, "content": n["content"]})

    if not messages:
        raise HTTPException(400, "No enabled nodes in path")

    provider = settings.get("ai_provider", "openai")
    api_key = settings.get("api_key", "")
    base_url = settings.get("api_base_url", "https://api.openai.com/v1").rstrip("/")
    model = settings.get("model", "gpt-4o-mini")
    conv_id = node_row["conversation_id"]

    if provider == "ollama":
        url = f"{base_url}/api/chat"
        payload: dict = {"model": model, "messages": messages, "stream": True}
        headers: dict = {}
    else:
        url = f"{base_url}/chat/completions"
        payload = {"model": model, "messages": messages, "stream": True}
        headers = {"Authorization": f"Bearer {api_key}"}

    async def _stream() -> AsyncIterator[str]:
        full_content = ""
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream(
                    "POST", url, json=payload, headers=headers
                ) as response:
                    if response.status_code != 200:
                        body = await response.aread()
                        yield f"data: {json.dumps({'error': body.decode()})}\n\n"
                        return

                    if provider == "ollama":
                        async for line in response.aiter_lines():
                            if not line:
                                continue
                            try:
                                data = json.loads(line)
                                delta = data.get("message", {}).get("content", "")
                                if delta:
                                    full_content += delta
                                    yield f"data: {json.dumps({'delta': delta})}\n\n"
                                if data.get("done"):
                                    break
                            except Exception:
                                pass
                    else:
                        async for line in response.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            raw = line[6:]
                            if raw == "[DONE]":
                                break
                            try:
                                data = json.loads(raw)
                                delta = (
                                    data["choices"][0]["delta"].get("content") or ""
                                )
                                if delta:
                                    full_content += delta
                                    yield f"data: {json.dumps({'delta': delta})}\n\n"
                            except Exception:
                                pass
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            return

        # Persist assistant response
        new_conn = get_db()
        nid = str(uuid.uuid4())
        now = datetime.now().isoformat()
        new_conn.execute(
            "INSERT INTO nodes (id,conversation_id,parent_id,type,content,enabled,created_at)"
            " VALUES (?,?,?,?,?,1,?)",
            (nid, conv_id, req.node_id, "assistant", full_content, now),
        )
        new_conn.commit()
        new_conn.close()
        yield f"data: {json.dumps({'done': True, 'node_id': nid, 'content': full_content})}\n\n"

    return StreamingResponse(_stream(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# API — Summarize
# ---------------------------------------------------------------------------
@app.post("/api/summarize")
async def summarize(req: SummarizeRequest):
    conn = get_db()
    settings = _get_settings(conn)
    pieces: list[str] = []
    for nid in req.node_ids:
        row = conn.execute("SELECT * FROM nodes WHERE id=?", (nid,)).fetchone()
        if row:
            label = {"system": "システム", "user": "ユーザー", "assistant": "アシスタント"}.get(
                row["type"], row["type"]
            )
            pieces.append(f"[{label}]: {row['content']}")
    conn.close()

    if not pieces:
        raise HTTPException(400, "No nodes found")

    combined = "\n\n".join(pieces)
    prompt = (
        "以下の会話を簡潔に日本語で要約してください。"
        "重要な情報、決定事項、コンテキストを必ず保持してください。\n\n"
        + combined
    )

    provider = settings.get("ai_provider", "openai")
    api_key = settings.get("api_key", "")
    base_url = settings.get("api_base_url", "https://api.openai.com/v1").rstrip("/")
    model = settings.get("model", "gpt-4o-mini")

    if provider == "ollama":
        url = f"{base_url}/api/chat"
        payload: dict = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        req_headers: dict = {}
    else:
        url = f"{base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        req_headers = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, json=payload, headers=req_headers)
        if resp.status_code != 200:
            raise HTTPException(500, f"AI error: {resp.text}")
        result = resp.json()

    if provider == "ollama":
        summary_text: str = result["message"]["content"]
    else:
        summary_text = result["choices"][0]["message"]["content"]

    return {"summary": summary_text}


# ---------------------------------------------------------------------------
# API — Settings
# ---------------------------------------------------------------------------
@app.get("/api/settings")
def get_settings_api():
    conn = get_db()
    s = _get_settings(conn)
    conn.close()
    safe = {k: v for k, v in s.items() if k != "api_key"}
    safe["api_key_set"] = bool(s.get("api_key", ""))
    return safe


@app.put("/api/settings")
def update_settings_api(data: SettingsUpdate):
    conn = get_db()
    for k, v in data.model_dump(exclude_none=True).items():
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (k, str(v))
        )
    conn.commit()
    conn.close()
    return {"ok": True}


# ---------------------------------------------------------------------------
# Static files & root
# ---------------------------------------------------------------------------
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
