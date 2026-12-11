"""Local workspace persistence on the standard library's SQLite driver.

The default database lives in memory, so nothing outlives the process and unit tests
stay isolated. Naming a file opts in to durable storage in WAL mode. A workspace holds
what the student chose to keep: Copilot turns, tool traces and JD gap reports. The raw
job description is never written, and learned workflow recipes carry public enums and
tool names only.
"""

import json
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

MEMORY = ":memory:"
SCHEMA_VERSION = 1
MAX_WORKSPACES = 512
MAX_TURNS_PER_WORKSPACE = 400
MAX_REPORTS_PER_WORKSPACE = 64
MAX_LEARNED_WORKFLOWS = 256

_SCHEMA = """
CREATE TABLE IF NOT EXISTS workspaces (
    workspace_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    discipline TEXT NOT NULL,
    target_market TEXT NOT NULL,
    target_role TEXT NOT NULL,
    ui_language TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS copilot_turns (
    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_trace_json TEXT NOT NULL,
    deliverables_json TEXT NOT NULL,
    critic_json TEXT NOT NULL,
    telemetry_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS copilot_turns_by_workspace ON copilot_turns(workspace_id, turn_id);
CREATE TABLE IF NOT EXISTS jd_reports (
    report_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    target_market TEXT NOT NULL,
    matched_families_json TEXT NOT NULL,
    markdown TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jd_reports_by_workspace ON jd_reports(workspace_id, created_at);
CREATE TABLE IF NOT EXISTS learned_workflows (
    workflow_id TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""
_WORKSPACE_FIELDS = ("title", "discipline", "target_market", "target_role", "ui_language")


class WorkspaceNotFound(LookupError):
    def __init__(self):
        super().__init__("Unknown workspace")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class WorkspaceStore:
    """One connection guarded by a re-entrant lock, shared by the server's worker threads."""

    def __init__(self, db_path: str | Path = MEMORY):
        self.persistent = str(db_path) != MEMORY
        if self.persistent:
            path = Path(db_path).expanduser().resolve()
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                raise ValueError("Cannot open the workspace database") from None
            self.db_path = str(path)
        else:
            self.db_path = MEMORY
        self._lock = threading.RLock()
        try:
            self._db = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10)
            self._db.row_factory = sqlite3.Row
            if self.persistent:
                self._db.execute("PRAGMA journal_mode=WAL")
                self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            with self._db:
                self._db.executescript(_SCHEMA)
                self._db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            self.journal_mode = self._db.execute("PRAGMA journal_mode").fetchone()[0].lower()
        except sqlite3.Error:
            raise ValueError("Cannot open the workspace database") from None

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def _rows(self, sql, args=()):
        return self._db.execute(sql, args).fetchall()

    # ------------------------------------------------------------ workspaces

    def create_workspace(self, *, title="Career workspace", discipline="all", target_market="global",
                         target_role="", ui_language="en-US") -> dict:
        workspace_id = "ws_" + secrets.token_urlsafe(12)
        now = _now()
        with self._lock, self._db:
            if self._db.execute("SELECT COUNT(*) FROM workspaces").fetchone()[0] >= MAX_WORKSPACES:
                raise ValueError("Workspace limit reached. Delete a workspace first")
            self._db.execute("INSERT INTO workspaces VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                             (workspace_id, title, discipline, target_market, target_role,
                              ui_language, now, now))
        return self.get_workspace(workspace_id)

    def list_workspaces(self) -> list[dict]:
        with self._lock:
            return [dict(row) for row in self._rows(
                "SELECT w.*, (SELECT COUNT(*) FROM copilot_turns t WHERE t.workspace_id = w.workspace_id)"
                " AS turn_count, (SELECT COUNT(*) FROM jd_reports r WHERE r.workspace_id = w.workspace_id)"
                " AS jd_report_count FROM workspaces w ORDER BY w.updated_at DESC, w.rowid DESC")]

    def get_workspace(self, workspace_id: str) -> dict:
        with self._lock:
            rows = self._rows("SELECT * FROM workspaces WHERE workspace_id = ?", (workspace_id,))
        if not rows:
            raise WorkspaceNotFound()
        return dict(rows[0])

    def delete_workspace(self, workspace_id: str) -> None:
        with self._lock, self._db:
            if not self._db.execute("DELETE FROM workspaces WHERE workspace_id = ?",
                                    (workspace_id,)).rowcount:
                raise WorkspaceNotFound()

    def _touch(self, workspace_id: str, now: str) -> None:
        if not self._db.execute("UPDATE workspaces SET updated_at = ? WHERE workspace_id = ?",
                                (now, workspace_id)).rowcount:
            raise WorkspaceNotFound()

    # ------------------------------------------------------------ Copilot turns

    def _insert_turn(self, workspace_id, role, content, now, *, tool_trace=None, deliverables=None,
                     critic=None, telemetry=None) -> int:
        """One row inside the caller's transaction."""
        self._touch(workspace_id, now)
        turn_id = self._db.execute(
            "INSERT INTO copilot_turns (workspace_id, role, content, tool_trace_json, "
            "deliverables_json, critic_json, telemetry_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (workspace_id, role, content, _dump(tool_trace or []), _dump(deliverables or []),
             _dump(critic or {}), _dump(telemetry or {}), now)).lastrowid
        # A rolling history: the oldest turns leave once a workspace reaches its bound.
        self._db.execute(
            "DELETE FROM copilot_turns WHERE workspace_id = ? AND turn_id <= ("
            "SELECT turn_id FROM copilot_turns WHERE workspace_id = ? "
            "ORDER BY turn_id DESC LIMIT 1 OFFSET ?)",
            (workspace_id, workspace_id, MAX_TURNS_PER_WORKSPACE))
        return turn_id

    def append_turn(self, workspace_id: str, role: str, content: str, *, tool_trace=None,
                    deliverables=None, critic=None, telemetry=None) -> dict:
        if role not in ("user", "assistant"):
            raise ValueError("Unknown turn role")
        now = _now()
        with self._lock, self._db:
            turn_id = self._insert_turn(workspace_id, role, content, now, tool_trace=tool_trace,
                                        deliverables=deliverables, critic=critic, telemetry=telemetry)
        return {"turn_id": turn_id, "workspace_id": workspace_id, "role": role, "created_at": now}

    def append_exchange(self, workspace_id: str, message: str, reply: str, *, tool_trace=None,
                        deliverables=None, critic=None, telemetry=None) -> dict:
        """The student's message and the reply to it, written together or not at all.

        A failed reply write leaves no unanswered message behind, and concurrent turns in one
        workspace cannot interleave their rows.
        """
        now = _now()
        with self._lock, self._db:
            self._insert_turn(workspace_id, "user", message, now)
            turn_id = self._insert_turn(workspace_id, "assistant", reply, now, tool_trace=tool_trace,
                                        deliverables=deliverables, critic=critic, telemetry=telemetry)
        return {"turn_id": turn_id, "workspace_id": workspace_id, "role": "assistant", "created_at": now}

    def list_turns(self, workspace_id: str, limit: int | None = None) -> list[dict]:
        """Turns in chronological order. `limit` keeps the most recent ones."""
        with self._lock:
            self.get_workspace(workspace_id)
            rows = self._rows(
                "SELECT * FROM (SELECT * FROM copilot_turns WHERE workspace_id = ? "
                "ORDER BY turn_id DESC LIMIT ?) ORDER BY turn_id",
                (workspace_id, MAX_TURNS_PER_WORKSPACE if limit is None else max(0, limit)))
        return [{"turn_id": row["turn_id"], "workspace_id": row["workspace_id"], "role": row["role"],
                 "content": row["content"], "tool_trace": json.loads(row["tool_trace_json"]),
                 "deliverables": json.loads(row["deliverables_json"]),
                 "critic_review": json.loads(row["critic_json"]),
                 "telemetry": json.loads(row["telemetry_json"]), "created_at": row["created_at"]}
                for row in rows]

    # ------------------------------------------------------------ JD gap reports

    def save_jd_report(self, workspace_id: str, *, title: str, target_market: str,
                       matched_families: list[str], markdown: str) -> dict:
        report_id = "jd_" + secrets.token_urlsafe(12)
        now = _now()
        with self._lock, self._db:
            self._touch(workspace_id, now)
            self._db.execute("INSERT INTO jd_reports VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (report_id, workspace_id, title, target_market,
                              _dump(list(matched_families)), markdown, now))
            self._db.execute(
                "DELETE FROM jd_reports WHERE workspace_id = ? AND report_id NOT IN ("
                "SELECT report_id FROM jd_reports WHERE workspace_id = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                (workspace_id, workspace_id, MAX_REPORTS_PER_WORKSPACE))
        return {"report_id": report_id, "workspace_id": workspace_id, "created_at": now}

    def list_jd_reports(self, workspace_id: str) -> list[dict]:
        with self._lock:
            self.get_workspace(workspace_id)
            rows = self._rows("SELECT * FROM jd_reports WHERE workspace_id = ? "
                              "ORDER BY created_at, rowid", (workspace_id,))
        return [{"report_id": row["report_id"], "workspace_id": row["workspace_id"],
                 "title": row["title"], "target_market": row["target_market"],
                 "matched_families": json.loads(row["matched_families_json"]),
                 "markdown": row["markdown"], "created_at": row["created_at"]} for row in rows]

    # ------------------------------------------------------------ learned workflows

    def upsert_learned_workflow(self, workflow_id: str, payload: dict) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO learned_workflows VALUES (?, ?, ?) ON CONFLICT(workflow_id) DO UPDATE "
                "SET payload_json = excluded.payload_json, updated_at = excluded.updated_at",
                (workflow_id, _dump(payload), _now()))
            self._db.execute(
                "DELETE FROM learned_workflows WHERE workflow_id NOT IN ("
                "SELECT workflow_id FROM learned_workflows ORDER BY updated_at DESC, rowid DESC LIMIT ?)",
                (MAX_LEARNED_WORKFLOWS,))

    def list_learned_workflows(self) -> list[dict]:
        with self._lock:
            rows = self._rows("SELECT * FROM learned_workflows ORDER BY updated_at, workflow_id")
        return [{"workflow_id": row["workflow_id"], "payload": json.loads(row["payload_json"]),
                 "updated_at": row["updated_at"]} for row in rows]

    def delete_learned_workflow(self, workflow_id: str) -> bool:
        with self._lock, self._db:
            return bool(self._db.execute("DELETE FROM learned_workflows WHERE workflow_id = ?",
                                         (workflow_id,)).rowcount)
