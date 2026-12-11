"""Exercise the zero-build client in Node against a local, offline FastAPI + SQLite server."""

import json
import os
import shutil
import socket
import subprocess
import threading
import time
from html.parser import HTMLParser
from pathlib import Path

import pytest
import uvicorn

from course2skill import services
from course2skill.api import app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def server(tmp_path, monkeypatch):
    for name in ("BASE_URL", "API_KEY", "MODEL", "PRESET"):
        monkeypatch.delenv("COURSE2SKILL_" + name, raising=False)
    database = tmp_path / "ui.sqlite"
    services.configure_workspace_store(str(database))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        host, port = listener.getsockname()
        service = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        thread = threading.Thread(target=service.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not service.started:
                assert thread.is_alive() and time.monotonic() < deadline, "UI test server failed to start"
                time.sleep(0.01)
            yield f"http://{host}:{port}", database
        finally:
            service.should_exit = True
            thread.join(5)
            services.configure_workspace_store()


def run_ui(scenario, url="", payload=None):
    node = shutil.which("node")
    assert node, "The production UI tests require Node.js"
    result = subprocess.run(
        [node, "tests/web_production_agent.js", "web/app.js", scenario], cwd=ROOT,
        input=json.dumps(payload), capture_output=True, encoding="utf-8", timeout=45,
        env={**os.environ, "C2S_UI_TEST_ORIGIN": url},
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_workspace_chat_and_jd_survive_database_reopen(server):
    url, database = server
    saved = run_ui("save", url)
    services.configure_workspace_store(str(database))
    restored = run_ui("restore", url, saved)
    assert restored["workspaceCount"] == 0


def test_incremental_utf8_stream_and_all_eight_tool_cards(server):
    run_ui("stream", server[0])


def test_chat_fallback_retry_telemetry_and_diagnostic_locks(server):
    run_ui("fallback", server[0])


class CopilotLabels(HTMLParser):
    """Collect every visible label and translatable attribute in the shipped fifth view."""

    def __init__(self):
        super().__init__()
        self.depth = 0
        self.labels = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "section" and (self.depth or attrs.get("id") == "view-copilot"):
            self.depth += 1
        if self.depth:
            self.labels.extend(attrs[k] for k in ("placeholder", "aria-label", "title") if k in attrs)

    def handle_endtag(self, tag):
        if self.depth and tag == "section":
            self.depth -= 1

    def handle_data(self, data):
        if self.depth and data.strip():
            self.labels.append(data.strip())


def test_tab_labels_chinese_prompts_and_independent_glossary(server):
    labels = CopilotLabels()
    labels.feed((ROOT / "web/index.html").read_text(encoding="utf-8"))
    assert {"Career copilot", "Analyze JD & Upgrade STAR", "Save Workspace"} <= set(labels.labels)
    run_ui("locale", server[0], labels.labels)
