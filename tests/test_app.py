"""
Basic API tests for TreeChat backend.
Run with: pytest tests/
"""
import json
import pytest
from fastapi.testclient import TestClient

# Use a temporary database for tests
import os
os.environ["TREECHAT_TEST"] = "1"

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app import app, init_db, DB_PATH, BASE_DIR
from pathlib import Path

# Redirect DB to temp location during tests
TEST_DB = BASE_DIR / "treechat_test.db"


@pytest.fixture(autouse=True)
def use_test_db(tmp_path, monkeypatch):
    """Use a fresh temp database for each test."""
    db = tmp_path / "test.db"
    monkeypatch.setattr("app.DB_PATH", db)
    # Re-init db with temp path
    import app as app_module
    app_module.DB_PATH = db
    init_db()
    yield
    if db.exists():
        db.unlink()


@pytest.fixture
def client():
    return TestClient(app)


# -------------------------------------------------------------------
# Conversations
# -------------------------------------------------------------------
class TestConversations:
    def test_list_empty(self, client):
        r = client.get("/api/conversations")
        assert r.status_code == 200
        assert r.json() == []

    def test_create(self, client):
        r = client.post("/api/conversations", json={"name": "テスト会話"})
        assert r.status_code == 201
        data = r.json()
        assert data["name"] == "テスト会話"
        assert "id" in data
        assert "created_at" in data

    def test_list_after_create(self, client):
        client.post("/api/conversations", json={"name": "A"})
        client.post("/api/conversations", json={"name": "B"})
        r = client.get("/api/conversations")
        assert r.status_code == 200
        assert len(r.json()) == 2

    def test_get(self, client):
        cid = client.post("/api/conversations", json={"name": "Test"}).json()["id"]
        r = client.get(f"/api/conversations/{cid}")
        assert r.status_code == 200
        d = r.json()
        assert d["conversation"]["id"] == cid
        assert d["nodes"] == []

    def test_get_not_found(self, client):
        r = client.get("/api/conversations/nonexistent")
        assert r.status_code == 404

    def test_delete(self, client):
        cid = client.post("/api/conversations", json={"name": "Del"}).json()["id"]
        r = client.delete(f"/api/conversations/{cid}")
        assert r.status_code == 200
        assert r.json()["ok"] is True
        assert client.get(f"/api/conversations/{cid}").status_code == 404


# -------------------------------------------------------------------
# Nodes
# -------------------------------------------------------------------
class TestNodes:
    def _conv(self, client):
        return client.post("/api/conversations", json={"name": "C"}).json()["id"]

    def test_create_system_node(self, client):
        cid = self._conv(client)
        r = client.post("/api/nodes", json={
            "conversation_id": cid,
            "parent_id": None,
            "type": "system",
            "content": "あなたは親切なアシスタントです。",
        })
        assert r.status_code == 201
        d = r.json()
        assert d["type"] == "system"
        assert d["enabled"] is True
        assert "token_count" in d

    def test_create_user_node(self, client):
        cid = self._conv(client)
        r = client.post("/api/nodes", json={
            "conversation_id": cid,
            "parent_id": None,
            "type": "user",
            "content": "こんにちは！",
        })
        assert r.status_code == 201
        assert r.json()["type"] == "user"

    def test_node_parent_child(self, client):
        cid = self._conv(client)
        sys_node = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": None, "type": "system", "content": "Sys"
        }).json()
        usr_node = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": sys_node["id"], "type": "user", "content": "User"
        }).json()
        assert usr_node["parent_id"] == sys_node["id"]

        conv = client.get(f"/api/conversations/{cid}").json()
        assert len(conv["nodes"]) == 2

    def test_update_content(self, client):
        cid = self._conv(client)
        nid = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": None, "type": "user", "content": "旧内容"
        }).json()["id"]
        r = client.put(f"/api/nodes/{nid}", json={"content": "新内容"})
        assert r.status_code == 200
        assert r.json()["content"] == "新内容"

    def test_update_enabled(self, client):
        cid = self._conv(client)
        nid = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": None, "type": "user", "content": "msg"
        }).json()["id"]
        r = client.put(f"/api/nodes/{nid}", json={"enabled": False})
        assert r.status_code == 200
        assert r.json()["enabled"] == 0  # SQLite stores as int

    def test_delete_node(self, client):
        cid = self._conv(client)
        nid = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": None, "type": "user", "content": "del"
        }).json()["id"]
        r = client.delete(f"/api/nodes/{nid}")
        assert r.status_code == 200
        # Conversation should now have no nodes
        conv = client.get(f"/api/conversations/{cid}").json()
        assert len(conv["nodes"]) == 0

    def test_delete_cascades(self, client):
        cid = self._conv(client)
        parent = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": None, "type": "user", "content": "parent"
        }).json()
        client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": parent["id"], "type": "assistant", "content": "child"
        })
        r = client.delete(f"/api/nodes/{parent['id']}")
        assert r.status_code == 200
        conv = client.get(f"/api/conversations/{cid}").json()
        assert len(conv["nodes"]) == 0  # parent + child both deleted


# -------------------------------------------------------------------
# Path
# -------------------------------------------------------------------
class TestPath:
    def test_path_single_node(self, client):
        cid = client.post("/api/conversations", json={"name": "P"}).json()["id"]
        nid = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": None, "type": "system", "content": "Hello"
        }).json()["id"]
        r = client.get(f"/api/nodes/{nid}/path")
        assert r.status_code == 200
        d = r.json()
        assert len(d["path"]) == 1
        assert d["total_tokens"] > 0
        assert "context_window" in d
        assert "usage_pct" in d

    def test_path_chain(self, client):
        cid = client.post("/api/conversations", json={"name": "P"}).json()["id"]
        n1 = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": None, "type": "system", "content": "Sys"
        }).json()
        n2 = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": n1["id"], "type": "user", "content": "Usr"
        }).json()
        n3 = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": n2["id"], "type": "assistant", "content": "Ast"
        }).json()
        r = client.get(f"/api/nodes/{n3['id']}/path")
        assert r.status_code == 200
        assert len(r.json()["path"]) == 3

    def test_path_excluded_disabled(self, client):
        cid = client.post("/api/conversations", json={"name": "P"}).json()["id"]
        n1 = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": None, "type": "system", "content": "A" * 100
        }).json()
        n2 = client.post("/api/nodes", json={
            "conversation_id": cid, "parent_id": n1["id"], "type": "user", "content": "B" * 100
        }).json()
        # Get baseline
        r1 = client.get(f"/api/nodes/{n2['id']}/path")
        tokens_before = r1.json()["total_tokens"]
        # Disable n1
        client.put(f"/api/nodes/{n1['id']}", json={"enabled": False})
        r2 = client.get(f"/api/nodes/{n2['id']}/path")
        tokens_after = r2.json()["total_tokens"]
        assert tokens_after < tokens_before


# -------------------------------------------------------------------
# Settings
# -------------------------------------------------------------------
class TestSettings:
    def test_get_defaults(self, client):
        r = client.get("/api/settings")
        assert r.status_code == 200
        d = r.json()
        assert "ai_provider" in d
        assert "model" in d
        assert "api_key" not in d  # secret not returned
        assert "api_key_set" in d

    def test_update_settings(self, client):
        r = client.put("/api/settings", json={"model": "llama3", "ai_provider": "ollama"})
        assert r.status_code == 200
        s = client.get("/api/settings").json()
        assert s["model"] == "llama3"
        assert s["ai_provider"] == "ollama"

    def test_api_key_not_returned(self, client):
        client.put("/api/settings", json={"api_key": "sk-secret"})
        s = client.get("/api/settings").json()
        assert "api_key" not in s
        assert s["api_key_set"] is True


# -------------------------------------------------------------------
# Static files & root
# -------------------------------------------------------------------
class TestStatic:
    def test_root_returns_html(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]


# -------------------------------------------------------------------
# Token counting
# -------------------------------------------------------------------
class TestTokenCounting:
    def test_count_tokens_basic(self):
        from app import count_tokens
        n = count_tokens("Hello world")
        assert n > 0

    def test_count_tokens_japanese(self):
        from app import count_tokens
        n = count_tokens("こんにちは世界")
        assert n > 0

    def test_count_tokens_empty(self):
        from app import count_tokens
        # Empty string: 1 minimum
        assert count_tokens("") >= 0
