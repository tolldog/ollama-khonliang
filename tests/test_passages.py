"""Tests for the passage store: stable ids across re-ingest, reads, read-only mode."""

import sqlite3

import pytest

from khonliang.knowledge.passages import (
    ORPHANED,
    PassageInput,
    PassageStore,
    hamming,
    simhash,
)
from khonliang.knowledge.store import KnowledgeEntry, KnowledgeStore, Tier
from khonliang.knowledge.triples import TripleStore

PARAS = [
    "John Smith settled on the north bank of the creek in 1803 and built the first grist "
    "mill in the township, which he ran with his sons until 1821.",
    "Frank Rogers arrived from Maryland in 1810, bought two hundred acres along the old "
    "post road, and served three terms as justice of the peace.",
    "The Methodist congregation met in private homes until 1832, when a log meeting house "
    "was raised on land donated by the widow Ann Tolle.",
    "Smallpox swept the settlement in the winter of 1837; the county records list "
    "forty-one burials in the township cemetery that season.",
]


def _inputs(paras, chapter="ch1"):
    out, pos = [], 0
    for i, text in enumerate(paras):
        out.append(
            PassageInput(
                path=f"{chapter}/p{i + 1}", text=text, char_start=pos, char_end=pos + len(text)
            )
        )
        pos += len(text) + 2
    return out


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "k.db")


def test_reingest_with_one_char_ocr_fix_keeps_every_id(db):
    store = PassageStore(db)
    first = store.sync_passages("book1", _inputs(PARAS))

    fixed = list(PARAS)
    fixed[1] = fixed[1].replace("Maryland", "Maryiand")  # OCR flips one character
    second = store.sync_passages("book1", _inputs(fixed))

    assert second.passage_ids == first.passage_ids
    assert second.minted == 0 and second.orphaned == []
    assert second.matched["hash"] == 3
    assert store.get_passage(first.passage_ids[1]).text == fixed[1]


def test_inserted_paragraph_shifts_paths_but_keeps_ids(db):
    store = PassageStore(db)
    first = store.sync_passages("book1", _inputs(PARAS))

    edited = (
        PARAS[:1]
        + ["A new paragraph about the 1806 flood that washed out the mill dam and both fords."]
        + PARAS[1:]
    )
    second = store.sync_passages("book1", _inputs(edited))

    assert [second.passage_ids[0]] + second.passage_ids[2:] == first.passage_ids
    assert second.minted == 1
    assert [p.passage_id for p in store.get_passages("book1")] == second.passage_ids


def test_repeated_text_inserted_earlier_keeps_ids_of_unchanged_occurrences(db):
    store = PassageStore(db)
    heading = "Chapter notes and sources"

    def at(*paths):
        return [PassageInput(path=p, text=heading, char_start=i * 40, char_end=i * 40 + 25)
                for i, p in enumerate(paths)]

    first = store.sync_passages("book1", at("a/heading", "b/heading"))
    second = store.sync_passages("book1", at("new/heading", "a/heading", "b/heading"))

    assert second.passage_ids[1:] == first.passage_ids
    assert second.minted == 1


def test_deleted_paragraph_is_orphaned_and_returns_with_its_id(db):
    store = PassageStore(db)
    first = store.sync_passages("book1", _inputs(PARAS))
    rogers = first.passage_ids[1]

    without = store.sync_passages("book1", _inputs(PARAS[:1] + PARAS[2:]))
    assert without.orphaned == [rogers]
    orphan = store.get_passage(rogers)
    assert (orphan.status, orphan.text) == (ORPHANED, PARAS[1])
    assert rogers not in [p.passage_id for p in store.get_passages("book1")]
    assert rogers in [p.passage_id for p in store.get_passages("book1", include_orphaned=True)]

    back = store.sync_passages("book1", _inputs(PARAS))
    assert back.passage_ids == first.passage_ids


def test_heavier_edit_reanchors_by_quote_or_position_not_a_new_id(db):
    store = PassageStore(db)
    first = store.sync_passages("book1", _inputs(PARAS))

    edited = list(PARAS)
    edited[3] = (
        "Smallpox swept the settlement during the winter of 1837-38; county records list "
        "41 burials in the township burying ground that season."
    )
    second = store.sync_passages("book1", _inputs(edited))

    assert second.passage_ids == first.passage_ids
    assert second.matched["hash"] == 3
    assert second.matched["simhash"] + second.matched["quote"] + second.matched["position"] == 1


def test_changed_text_drops_summary_unchanged_text_keeps_it(db):
    store = PassageStore(db)
    ids = store.sync_passages("book1", _inputs(PARAS)).passage_ids
    store.set_summary(ids[0], "Smith's mill")
    store.set_summary(ids[1], "Rogers arrives")

    edited = list(PARAS)
    edited[1] = edited[1].replace("1810", "1811")
    store.sync_passages("book1", _inputs(edited))

    assert store.get_passage(ids[0]).summary == "Smith's mill"
    assert store.get_passage(ids[1]).summary is None


def test_get_passage_is_an_index_lookup_on_the_passage_row(db):
    store = PassageStore(db)
    pid = store.sync_passages("book1", _inputs(PARAS)).passage_ids[2]

    conn = sqlite3.connect(db)
    plan = " ".join(
        r[3]
        for r in conn.execute(
            "EXPLAIN QUERY PLAN SELECT * FROM knowledge_passages WHERE passage_id = ?", (pid,)
        )
    )
    conn.close()
    assert "USING INDEX" in plan and "SCAN" not in plan
    assert store.get_passage(pid).text == PARAS[2]


def test_range_read_and_search_return_only_the_matching_paragraph(db):
    store = PassageStore(db)
    ids = store.sync_passages("book1", _inputs(PARAS)).passage_ids
    store.sync_passages(
        "book2", _inputs(["Unrelated text about river freight rates in 1850."], "ch9")
    )

    assert [p.passage_id for p in store.get_passages("book1", 1, 3)] == ids[1:3]
    hits = store.search_passages("Frank Rogers")
    assert [h.passage_id for h in hits] == [ids[1]]
    assert store.search_passages("freight", entry_id="book1") == []


def test_near_duplicates_finds_the_same_paragraph_in_another_book(db):
    store = PassageStore(db)
    ids = store.sync_passages("book1", _inputs(PARAS)).passage_ids
    reprint = PARAS[0].replace("1821", "1822")
    other = store.sync_passages(
        "book2", _inputs([reprint, "Different text entirely about railroads."])
    ).passage_ids

    assert hamming(simhash(PARAS[0]), simhash(reprint)) <= 3
    dups = store.near_duplicates(ids[0])
    assert [(p.passage_id, p.entry_id) for p, _ in dups] == [(other[0], "book2")]


def test_read_only_stores_never_write(tmp_path):
    db = str(tmp_path / "k.db")
    KnowledgeStore(db).add(
        KnowledgeEntry(id="e1", tier=Tier.IMPORTED, title="T", content="body text")
    )
    triples = TripleStore(db)
    triples.add("A", "rel", "B", confidence=0.9, source="paper:e1")
    PassageStore(db).sync_passages("e1", _inputs(PARAS))
    before = (tmp_path / "k.db").read_bytes()

    ks = KnowledgeStore(db, read_only=True)
    ts = TripleStore(db, read_only=True)
    ps = PassageStore(db, read_only=True)
    ks.get("e1")
    ks.search("body")
    ts.get()
    ts.build_context()
    ps.search_passages("Smith")
    assert (tmp_path / "k.db").read_bytes() == before

    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        ps.set_summary(ps.get_passages("e1")[0].passage_id, "x")
    with pytest.raises(sqlite3.OperationalError):
        KnowledgeStore(str(tmp_path / "missing.db"), read_only=True)


def test_metadata_only_reads_skip_content(tmp_path):
    store = KnowledgeStore(str(tmp_path / "k.db"))
    store.add(
        KnowledgeEntry(
            id="e1",
            tier=Tier.IMPORTED,
            title="T",
            content="body",
            tags=["paper"],
            metadata={"url": "u"},
        )
    )

    for entries in (
        [store.get("e1", content=False)],
        store.get_by_tier(Tier.IMPORTED, content=False),
        store.get_by_status("active", content=False),
        store.get_by_scope("global", content=False),
    ):
        assert [(e.id, e.title, e.tags, e.metadata, e.content) for e in entries] == [
            ("e1", "T", ["paper"], {"url": "u"}, "")
        ]
    assert store.get("e1").content == "body"
