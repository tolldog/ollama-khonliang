"""SQLite connection helper shared by the knowledge stores."""

import sqlite3
from pathlib import Path


def connect(db_path: str, *, read_only: bool = False) -> sqlite3.Connection:
    """Open ``db_path``; ``read_only`` uses ``mode=ro`` so SQLite rejects writes.

    A read-only open never creates the file: a missing db raises
    ``sqlite3.OperationalError`` instead of producing an empty one.
    """
    if not read_only:
        return sqlite3.connect(db_path)
    return sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
