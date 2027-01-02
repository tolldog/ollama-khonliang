"""
Passage store: addressable sections of large knowledge entries.

A large ``KnowledgeEntry`` (a paper, a book) is split by its owner into
passages: paragraphs or sections with a structural ``path`` and character
offsets into the entry's text. Each passage gets a ``passage_id`` minted
once and kept across re-ingest, so links, triples and summaries that cite a
passage survive edits to the source.

A single hash is not a durable address: a one-character OCR fix changes it.
Following robust-location and web-annotation anchoring practice (Phelps &
Wilensky 2000; Brush et al. 2001; W3C Web Annotation TextQuote/
TextPosition selectors; Hypothesis fuzzy anchoring), each passage stores
several independent descriptors, and ``sync_passages`` re-attaches existing
ids by trying them in order:

1. exact ``content_hash`` (sha256 of normalized text);
2. 64-bit SimHash within Hamming distance 3, same parent path;
3. fuzzy quote match (prefix + text + suffix), same parent path;
4. position: same path, overlapping offsets, still loosely similar text.

A previous passage none of these places is kept with ``status='orphaned'``
(never deleted), and gets its id back if its text reappears later.

Storage: one row per passage in ``knowledge_passages`` in the same db file
as ``knowledge``. Reading a passage reads that row only, never the parent
entry's body. ``knowledge_passages_fts`` indexes passage text and summaries;
``knowledge_passage_bands`` indexes the four 16-bit SimHash bands so
near-duplicate lookup is an index probe (any two 64-bit hashes within
distance 3 share at least one band), not a scan.

Usage:
    passages = PassageStore("knowledge.db")
    passages.sync_passages("paper1", [
        PassageInput(path="1/p1", text="...", char_start=0, char_end=812),
        PassageInput(path="1/p2", text="...", char_start=813, char_end=1630),
    ])
    hits = passages.search_passages("robust locations", limit=5)
    passage = passages.get_passage(hits[0].passage_id)
"""

import hashlib
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from khonliang.knowledge._sqlite import connect

ACTIVE = "active"
ORPHANED = "orphaned"

SIMHASH_MAX_DISTANCE = 3
# Word-bigram Jaccard thresholds for the quote and position stages.
QUOTE_MIN_SIMILARITY = 0.5
POSITION_MIN_SIMILARITY = 0.25
CONTEXT_CHARS = 32
_BANDS = 4
_BAND_BITS = 16
_MASK64 = (1 << 64) - 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_passages (
    rowid        INTEGER PRIMARY KEY,
    passage_id   TEXT NOT NULL UNIQUE,
    entry_id     TEXT NOT NULL,
    seq          INTEGER NOT NULL,
    path         TEXT NOT NULL,
    char_start   INTEGER NOT NULL,
    char_end     INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    simhash      INTEGER NOT NULL,
    prefix       TEXT NOT NULL,
    suffix       TEXT NOT NULL,
    text         TEXT NOT NULL,
    summary      TEXT,
    status       TEXT NOT NULL DEFAULT 'active',
    updated_at   REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_passages_entry_seq ON knowledge_passages(entry_id, seq);
CREATE INDEX IF NOT EXISTS idx_passages_hash ON knowledge_passages(content_hash);

CREATE TABLE IF NOT EXISTS knowledge_passage_bands (
    band          INTEGER NOT NULL,
    value         INTEGER NOT NULL,
    passage_rowid INTEGER NOT NULL,
    PRIMARY KEY (band, value, passage_rowid)
) WITHOUT ROWID;

CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_passages_fts USING fts5(
    text, summary,
    content='knowledge_passages', content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS knowledge_passages_ai AFTER INSERT ON knowledge_passages BEGIN
    INSERT INTO knowledge_passages_fts(rowid, text, summary)
    VALUES (new.rowid, new.text, new.summary);
    INSERT INTO knowledge_passage_bands(band, value, passage_rowid) VALUES
        (0, new.simhash & 65535, new.rowid),
        (1, (new.simhash >> 16) & 65535, new.rowid),
        (2, (new.simhash >> 32) & 65535, new.rowid),
        (3, (new.simhash >> 48) & 65535, new.rowid);
END;

CREATE TRIGGER IF NOT EXISTS knowledge_passages_ad AFTER DELETE ON knowledge_passages BEGIN
    INSERT INTO knowledge_passages_fts(knowledge_passages_fts, rowid, text, summary)
    VALUES ('delete', old.rowid, old.text, old.summary);
    DELETE FROM knowledge_passage_bands WHERE passage_rowid = old.rowid;
END;

CREATE TRIGGER IF NOT EXISTS knowledge_passages_au AFTER UPDATE ON knowledge_passages BEGIN
    INSERT INTO knowledge_passages_fts(knowledge_passages_fts, rowid, text, summary)
    VALUES ('delete', old.rowid, old.text, old.summary);
    INSERT INTO knowledge_passages_fts(rowid, text, summary)
    VALUES (new.rowid, new.text, new.summary);
    DELETE FROM knowledge_passage_bands WHERE passage_rowid = old.rowid;
    INSERT INTO knowledge_passage_bands(band, value, passage_rowid) VALUES
        (0, new.simhash & 65535, new.rowid),
        (1, (new.simhash >> 16) & 65535, new.rowid),
        (2, (new.simhash >> 32) & 65535, new.rowid),
        (3, (new.simhash >> 48) & 65535, new.rowid);
END;
"""

_WORD_RE = re.compile(r"\w+")


def normalize_text(text: str) -> str:
    """NFKC, whitespace runs collapsed to one space, trimmed."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def content_hash(text: str) -> str:
    """sha256 hex of the normalized text."""
    return hashlib.sha256(normalize_text(text).encode()).hexdigest()


def simhash(text: str) -> int:
    """Unsigned 64-bit SimHash over lowercase words.

    Word unigrams, not shingles: passages are ~100 words, and one changed
    word alters n shingles. On 400 corpus passages (~116 words), one edited
    word stayed within distance 3 for 90% of passages with unigrams vs 34%
    with 3-shingles, while unrelated passages stayed >= 8 apart.
    """
    words = _WORD_RE.findall(normalize_text(text).lower())
    weights = [0] * 64
    for word in words:
        h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if (h >> bit) & 1 else -1
    return sum(1 << bit for bit in range(64) if weights[bit] > 0)


def hamming(a: int, b: int) -> int:
    return ((a ^ b) & _MASK64).bit_count()


def _to_sql_int(value: int) -> int:
    """Unsigned 64-bit -> SQLite's signed INTEGER (same bit pattern)."""
    return value - (1 << 64) if value >= 1 << 63 else value


def _from_sql_int(value: int) -> int:
    return value & _MASK64


def _parent_path(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


@dataclass
class PassageInput:
    """One passage as the owner's splitter produced it."""

    path: str
    text: str
    char_start: int
    char_end: int


@dataclass
class Passage:
    passage_id: str
    entry_id: str
    seq: int
    path: str
    char_start: int
    char_end: int
    content_hash: str
    simhash: int
    prefix: str
    suffix: str
    text: str
    summary: Optional[str] = None
    status: str = ACTIVE
    updated_at: float = 0.0


@dataclass
class SyncResult:
    """Outcome of ``sync_passages``.

    ``passage_ids`` is in input order. ``matched`` counts re-attached ids
    per anchor stage (``hash``/``simhash``/``quote``/``position``).
    """

    passage_ids: List[str]
    matched: Dict[str, int] = field(default_factory=dict)
    minted: int = 0
    orphaned: List[str] = field(default_factory=list)


class PassageStore:
    """Addressable passages of knowledge entries. See module docstring.

    ``read_only=True`` opens an existing db with SQLite ``mode=ro`` and
    skips schema setup; write methods raise ``sqlite3.OperationalError``.
    """

    def __init__(self, db_path: str = "data/knowledge.db", *, read_only: bool = False):
        self.db_path = db_path
        self.read_only = read_only
        if not read_only:
            conn = self._conn()
            try:
                conn.executescript(_SCHEMA)
                conn.commit()
            finally:
                conn.close()

    def _conn(self) -> sqlite3.Connection:
        conn = connect(self.db_path, read_only=self.read_only)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _row_to_passage(row: sqlite3.Row) -> Passage:
        return Passage(
            passage_id=row["passage_id"],
            entry_id=row["entry_id"],
            seq=row["seq"],
            path=row["path"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            content_hash=row["content_hash"],
            simhash=_from_sql_int(row["simhash"]),
            prefix=row["prefix"],
            suffix=row["suffix"],
            text=row["text"],
            summary=row["summary"],
            status=row["status"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def sync_passages(self, entry_id: str, passages: Sequence[PassageInput]) -> SyncResult:
        """Make ``passages`` (in reading order) the entry's active passages.

        Existing ids are re-attached through the anchor stages; unmatched
        inputs get new ids; unmatched previous passages become orphaned.
        A re-attached passage whose text changed loses its summary.
        """
        new = [self._describe(entry_id, i, p, passages) for i, p in enumerate(passages)]
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            old = [
                self._row_to_passage(r)
                for r in conn.execute(
                    "SELECT * FROM knowledge_passages WHERE entry_id = ?", (entry_id,)
                )
            ]
            assignment, matched = _reanchor(old, new)
            old_by_id = {p.passage_id: p for p in old}
            taken = {p.passage_id for p in old}
            now = time.time()
            result = SyncResult(passage_ids=[], matched=matched)
            for i, cand in enumerate(new):
                pid = assignment.get(i)
                if pid is None:
                    pid = _mint_id(entry_id, cand.path, cand.content_hash, taken)
                    taken.add(pid)
                    result.minted += 1
                    conn.execute(
                        "INSERT INTO knowledge_passages (passage_id, entry_id, seq, path, "
                        "char_start, char_end, content_hash, simhash, prefix, suffix, text, "
                        "summary, status, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                        (pid, entry_id, cand.seq, cand.path, cand.char_start, cand.char_end,
                         cand.content_hash, _to_sql_int(cand.simhash), cand.prefix,
                         cand.suffix, cand.text, ACTIVE, now),
                    )
                elif _unchanged(old_by_id[pid], cand):
                    pass  # no write: also spares the FTS/band triggers
                else:
                    keep_summary = old_by_id[pid].content_hash == cand.content_hash
                    conn.execute(
                        "UPDATE knowledge_passages SET seq = ?, path = ?, char_start = ?, "
                        "char_end = ?, content_hash = ?, simhash = ?, prefix = ?, suffix = ?, "
                        "text = ?, summary = CASE WHEN ? THEN summary END, status = ?, "
                        "updated_at = ? WHERE passage_id = ?",
                        (cand.seq, cand.path, cand.char_start, cand.char_end,
                         cand.content_hash, _to_sql_int(cand.simhash), cand.prefix,
                         cand.suffix, cand.text, keep_summary, ACTIVE, now, pid),
                    )
                result.passage_ids.append(pid)
            reattached = set(assignment.values())
            for p in old:
                if p.passage_id not in reattached and p.status == ACTIVE:
                    conn.execute(
                        "UPDATE knowledge_passages SET status = ?, seq = -1, updated_at = ? "
                        "WHERE passage_id = ?",
                        (ORPHANED, now, p.passage_id),
                    )
                    result.orphaned.append(p.passage_id)
            conn.commit()
            return result
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _describe(
        entry_id: str, seq: int, p: PassageInput, all_inputs: Sequence[PassageInput]
    ) -> Passage:
        text = normalize_text(p.text)
        prev_text = normalize_text(all_inputs[seq - 1].text) if seq > 0 else ""
        next_text = normalize_text(all_inputs[seq + 1].text) if seq + 1 < len(all_inputs) else ""
        return Passage(
            passage_id="",
            entry_id=entry_id,
            seq=seq,
            path=p.path,
            char_start=p.char_start,
            char_end=p.char_end,
            content_hash=hashlib.sha256(text.encode()).hexdigest(),
            simhash=simhash(text),
            prefix=prev_text[-CONTEXT_CHARS:],
            suffix=next_text[:CONTEXT_CHARS],
            text=text,
        )

    def set_summary(self, passage_id: str, summary: Optional[str]) -> bool:
        conn = self._conn()
        try:
            cur = conn.execute(
                "UPDATE knowledge_passages SET summary = ?, updated_at = ? WHERE passage_id = ?",
                (summary, time.time(), passage_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def remove_passages(self, entry_id: str) -> int:
        """Delete every passage of ``entry_id`` (when the entry itself is removed)."""
        conn = self._conn()
        try:
            cur = conn.execute("DELETE FROM knowledge_passages WHERE entry_id = ?", (entry_id,))
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_passage(self, passage_id: str) -> Optional[Passage]:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM knowledge_passages WHERE passage_id = ?", (passage_id,)
            ).fetchone()
            return self._row_to_passage(row) if row else None
        finally:
            conn.close()

    def get_passages(
        self,
        entry_id: str,
        start_seq: Optional[int] = None,
        end_seq: Optional[int] = None,
        *,
        include_orphaned: bool = False,
    ) -> List[Passage]:
        """Active passages of ``entry_id`` in reading order, seq in ``[start_seq, end_seq)``.

        Orphaned passages (seq -1) follow when ``include_orphaned``.
        """
        conditions = ["entry_id = ?", "status = ?"]
        params: list = [entry_id, ACTIVE]
        if start_seq is not None:
            conditions.append("seq >= ?")
            params.append(start_seq)
        if end_seq is not None:
            conditions.append("seq < ?")
            params.append(end_seq)
        conn = self._conn()
        try:
            rows = conn.execute(
                f"SELECT * FROM knowledge_passages WHERE {' AND '.join(conditions)} "  # nosec B608
                "ORDER BY seq",
                params,
            ).fetchall()
            if include_orphaned:
                rows += conn.execute(
                    "SELECT * FROM knowledge_passages WHERE entry_id = ? AND status = ? "
                    "ORDER BY updated_at",
                    (entry_id, ORPHANED),
                ).fetchall()
            return [self._row_to_passage(r) for r in rows]
        finally:
            conn.close()

    def search_passages(
        self, query: str, limit: int = 10, *, entry_id: Optional[str] = None
    ) -> List[Passage]:
        """Full-text search over active passage text and summaries, best first."""
        words = [
            w for token in query.split() for w in re.split(r"[^\w-]+", token) if len(w) > 1
        ]
        if not words:
            return []
        fts_query = " OR ".join(f'"{w}"' for w in words)
        conditions = ["knowledge_passages_fts MATCH ?", "p.status = ?"]
        params: list = [fts_query, ACTIVE]
        if entry_id is not None:
            conditions.append("p.entry_id = ?")
            params.append(entry_id)
        params.append(limit)
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT p.* FROM knowledge_passages_fts f "
                "JOIN knowledge_passages p ON p.rowid = f.rowid "
                f"WHERE {' AND '.join(conditions)} "  # nosec B608
                "ORDER BY bm25(knowledge_passages_fts) LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_passage(r) for r in rows]
        finally:
            conn.close()

    def near_duplicates(
        self, passage_id: str, max_distance: int = SIMHASH_MAX_DISTANCE
    ) -> List[Tuple[Passage, int]]:
        """Active passages anywhere in the store within ``max_distance`` of ``passage_id``.

        Exact for ``max_distance`` < 4 (band pigeonhole); closest first.
        """
        if max_distance >= _BANDS:
            raise ValueError(f"max_distance must be < {_BANDS} for band lookup")
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT rowid, simhash FROM knowledge_passages WHERE passage_id = ?",
                (passage_id,),
            ).fetchone()
            if row is None:
                return []
            target = _from_sql_int(row["simhash"])
            probes = [
                (b, (target >> (b * _BAND_BITS)) & 0xFFFF) for b in range(_BANDS)
            ]
            where = " OR ".join("(band = ? AND value = ?)" for _ in probes)
            rows = conn.execute(
                "SELECT p.* FROM knowledge_passages p WHERE p.rowid IN ("
                f"SELECT passage_rowid FROM knowledge_passage_bands WHERE {where}"  # nosec B608
                ") AND p.rowid != ? AND p.status = ?",
                [v for probe in probes for v in probe] + [row["rowid"], ACTIVE],
            ).fetchall()
            out = []
            for r in rows:
                p = self._row_to_passage(r)
                d = hamming(target, p.simhash)
                if d <= max_distance:
                    out.append((p, d))
            out.sort(key=lambda pd: pd[1])
            return out
        finally:
            conn.close()


def _unchanged(old: Passage, new: Passage) -> bool:
    return old.status == ACTIVE and (
        old.seq, old.path, old.char_start, old.char_end, old.content_hash, old.prefix, old.suffix
    ) == (
        new.seq, new.path, new.char_start, new.char_end, new.content_hash, new.prefix, new.suffix
    )


def _mint_id(entry_id: str, path: str, chash: str, taken: set) -> str:
    n = 0
    while True:
        seed = f"{entry_id}\x1f{path}\x1f{chash}" + (f"\x1f{n}" if n else "")
        pid = hashlib.sha256(seed.encode()).hexdigest()[:24]
        if pid not in taken:
            return pid
        n += 1


def _bigrams(text: str) -> frozenset:
    words = _WORD_RE.findall(text.lower())
    if len(words) < 2:
        return frozenset(words)
    return frozenset(zip(words, words[1:]))


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _reanchor(old: List[Passage], new: List[Passage]) -> Tuple[Dict[int, str], Dict[str, int]]:
    """Map new-passage index -> re-attached old passage_id, stage by stage.

    Similarity is word-bigram Jaccard over precomputed sets: linear in
    passage length per pair. (difflib ratios were quadratic per pair; a
    155-passage book whose every paragraph changed took ~400 s.)
    """
    assignment: Dict[int, str] = {}
    used: set = set()
    matched = {"hash": 0, "simhash": 0, "quote": 0, "position": 0}

    def take(i: int, pid: str, stage: str) -> None:
        assignment[i] = pid
        used.add(pid)
        matched[stage] += 1

    # 1. exact content hash. Same-path matches are reserved across all
    # inputs first, so a repeated text inserted earlier in reading order
    # cannot take the id of an unchanged occurrence at its own path.
    by_hash_path = {(p.content_hash, p.path): p for p in old}
    for i, n in enumerate(new):
        p = by_hash_path.get((n.content_hash, n.path))
        if p is not None and p.passage_id not in used:
            take(i, p.passage_id, "hash")
    by_hash: Dict[str, List[Passage]] = {}
    for p in old:
        by_hash.setdefault(p.content_hash, []).append(p)
    for i, n in enumerate(new):
        if i in assignment:
            continue
        p = next((p for p in by_hash.get(n.content_hash, []) if p.passage_id not in used), None)
        if p is not None:
            take(i, p.passage_id, "hash")

    def free_old(i: int) -> List[Passage]:
        return [p for p in old if p.passage_id not in used and i not in assignment]

    # 2. SimHash within distance, same parent path
    for i, n in enumerate(new):
        scored = [
            (hamming(n.simhash, p.simhash), p)
            for p in free_old(i)
            if _parent_path(p.path) == _parent_path(n.path)
        ]
        scored = [(d, p) for d, p in scored if d <= SIMHASH_MAX_DISTANCE]
        if scored:
            take(i, min(scored, key=lambda dp: dp[0])[1].passage_id, "simhash")

    # 3. fuzzy quote (prefix + text + suffix), same parent path
    text_grams = {p.passage_id: _bigrams(p.text) for p in old}
    new_text_grams = [_bigrams(n.text) for n in new]
    quote_grams = {
        p.passage_id: _bigrams(p.prefix) | text_grams[p.passage_id] | _bigrams(p.suffix)
        for p in old
    }
    new_quote_grams = [
        _bigrams(n.prefix) | new_text_grams[i] | _bigrams(n.suffix) for i, n in enumerate(new)
    ]
    for i, n in enumerate(new):
        best: Optional[Tuple[float, Passage]] = None
        for p in free_old(i):
            if _parent_path(p.path) != _parent_path(n.path):
                continue
            r = _jaccard(quote_grams[p.passage_id], new_quote_grams[i])
            if r >= QUOTE_MIN_SIMILARITY and (best is None or r > best[0]):
                best = (r, p)
        if best:
            take(i, best[1].passage_id, "quote")

    # 4. position: same path, overlapping offsets, loosely similar text
    for i, n in enumerate(new):
        for p in free_old(i):
            overlaps = p.char_start < n.char_end and n.char_start < p.char_end
            if p.path == n.path and overlaps and (
                _jaccard(text_grams[p.passage_id], new_text_grams[i]) >= POSITION_MIN_SIMILARITY
            ):
                take(i, p.passage_id, "position")
                break

    return assignment, matched
