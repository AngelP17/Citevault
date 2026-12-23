from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from citevault import api

from .conftest import DEMO


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CITEVAULT_VAULT", str(DEMO))
    api._DOCS_CACHE.clear()
    return TestClient(api.app, base_url="http://127.0.0.1:8765")


def test_ask_returns_the_answer_and_how_it_was_found(client):
    body = client.post("/api/ask", json={"query": "Which breaker feeds the oven?"}).json()
    assert "Breaker 14" in body["answer"]
    assert body["citations"][0]["source"] == "Kitchen/Oven Runbook.md"
    assert body["retrieval"]["final"][0]["source"] == "Kitchen/Oven Runbook.md"
    assert client.get("/api/traces").json()[0]["answer_id"] == body["answer_id"]


def test_a_request_cannot_choose_another_folder(client, tmp_path):
    (tmp_path / "other.md").write_text("Breaker 99 feeds the oven.", encoding="utf-8")
    body = client.post("/api/ask", json={"query": "Which breaker feeds the oven?", "vault": str(tmp_path)}).json()
    assert "99" not in body["answer"]


def test_other_host_names_are_refused(client):
    assert client.get("/api/status", headers={"Host": "evil.example"}).status_code == 400


def test_token_protects_everything_but_health(client, monkeypatch):
    monkeypatch.setenv("CITEVAULT_API_TOKEN", "unit-test-token")
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/status").status_code == 401
    assert client.get("/api/status", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/status", headers={"Authorization": "Bearer unit-test-token"}).status_code == 200


def test_held_back_notes_are_reported_but_not_in_the_graph(client):
    held = {row["path"]: row["stage"] for row in client.get("/api/security").json()["held_back"]}
    assert held == {"Security/Restricted Example.md": "frontmatter", "Security/secrets/Fake API Key.md": "folder"}
    graph = client.get("/api/graph").json()
    assert not {node["id"] for node in graph["nodes"]} & set(held)
    assert {"source": "Kitchen/Oven Runbook.md", "target": "Kitchen/Croissant Schedule.md"} in graph["edges"]


def test_evals_are_empty_until_someone_runs_them(client):
    assert client.get("/api/evals").json() == {"retrieval": {}, "answers": {}}


def test_unknown_memory_and_decision(client):
    assert client.post("/api/memory/mem-nope/approve").status_code == 404
    known = client.get("/api/memory").json()[0]["memory_id"]
    assert client.post(f"/api/memory/{known}/explode").status_code == 422
