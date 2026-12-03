"""One-time cleanup for duplicate memories created before canonical identity matching.

Run once (stop the server first) from ``practical_09``:

    ..\\.venv\\Scripts\\python.exe scripts\\normalize_memories.py

It backs up ``data/memory.db``, merges active memories that share the same
canonical identity (e.g. ``name`` vs ``user_name``, entity ``None`` vs
``"user"``), records old -> new values in ``memory_history``, marks duplicates
as ``superseded``, and rebuilds ``memory.index``.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

PRACTICAL_DIR = Path(__file__).resolve().parents[1]
if str(PRACTICAL_DIR) not in sys.path:
    sys.path.insert(0, str(PRACTICAL_DIR))

from app.core.config import settings  # noqa: E402
from app.database import repository as repo  # noqa: E402
from app.database.connection import session_scope  # noqa: E402
from app.memory.manager import memory_manager  # noqa: E402


def _backup_database() -> Path | None:
    """Create a consistent SQLite backup before mutating data."""
    db_path = Path(settings.db_path)
    if not db_path.is_file():
        return None
    backup_path = db_path.with_suffix(db_path.suffix + ".pre-normalize.bak")
    source = sqlite3.connect(str(db_path))
    try:
        target = sqlite3.connect(str(backup_path))
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()
    return backup_path


def main() -> None:
    backup = _backup_database()
    if backup is not None:
        print(f"Backed up database to {backup}")

    repo.init_db()
    with session_scope() as db:
        repo.ensure_default_user(db, settings.default_user_id)
        summary = memory_manager.normalize_existing_memories(db)

    print(
        "Memory normalization complete: "
        f"{summary['groups_merged']} group(s) merged, "
        f"{summary['superseded']} duplicate row(s) superseded."
    )


if __name__ == "__main__":
    main()
