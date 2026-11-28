"""Tests for the research pool and engine system."""

import asyncio
import time
from unittest.mock import MagicMock, patch

from khonliang.research.base import BaseResearcher
from khonliang.research.composite import CompositeResearcher
from khonliang.research.engine import BaseEngine, EngineResult
from khonliang.research.http_engine import HttpEngine
from khonliang.research.models import ResearchResult, ResearchStatus, ResearchTask
from khonliang.research.pool import ResearchPool
from khonliang.research.trigger import ResearchTrigger


class MockResearcher(BaseResearcher):
    name = "mock"
    capabilities = ["web_search", "person_lookup"]

    def __init__(self):
        self.calls = []

    async def research(self, task: ResearchTask) -> ResearchResult:
        self.calls.append(task)
        return ResearchResult(
            task_id=task.task_id,
            task_type=task.task_type,
            title=f"Result for: {task.query}",
            content=f"Found info about {task.query}",
            confidence=0.8,
            sources=["https://example.com"],
            scope=task.scope,
        )


def test_task_creation():
    task = ResearchTask(task_type="web_search", query="Timothy Tolle")
    assert task.status == ResearchStatus.PENDING
    assert task.task_id
    assert task.task_type == "web_search"


def test_researcher_registration():
    pool = ResearchPool()
    researcher = MockResearcher()
    pool.register(researcher)

    status = pool.get_status()
    assert "mock" in status["researchers"]
    assert "web_search" in status["capability_map"]
    assert "person_lookup" in status["capability_map"]


def test_submit_task():
    pool = ResearchPool()
    pool.register(MockResearcher())

    task_id = pool.submit(ResearchTask(
        task_type="web_search",
        query="test query",
    ))
    assert task_id
    assert pool.get_status()["queue_size"] == 1


def test_submit_unknown_type():
    pool = ResearchPool()
    pool.register(MockResearcher())

    try:
        pool.submit(ResearchTask(task_type="unknown", query="test"))
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_pool_processes_tasks():
    pool = ResearchPool()
    researcher = MockResearcher()
    pool.register(researcher)

    pool.submit(ResearchTask(task_type="web_search", query="test"))
    pool.start(workers=1)
    time.sleep(2)
    pool.stop()

    assert pool.get_status()["completed"] == 1
    assert len(researcher.calls) == 1


def test_priority_ordering():
    pool = ResearchPool()
    pool.register(MockResearcher())

    pool.submit(ResearchTask(task_type="web_search", query="low", priority=0))
    pool.submit(ResearchTask(task_type="web_search", query="high", priority=10))
    pool.submit(ResearchTask(task_type="web_search", query="med", priority=5))

    # Queue should be ordered by priority descending
    with pool._lock:
        queries = [t.query for t in pool._queue]
    assert queries == ["high", "med", "low"]


def test_trigger_prefix():
    pool = ResearchPool()
    pool.register(MockResearcher())

    trigger = ResearchTrigger(pool)
    trigger.add_prefix("!lookup", "person_lookup")
    task_ids = trigger.check_message("!lookup: Timothy Tolle", scope="toll")

    assert len(task_ids) == 1
    assert pool.get_status()["queue_size"] == 1


def test_trigger_search():
    pool = ResearchPool()
    pool.register(MockResearcher())

    trigger = ResearchTrigger(pool)
    trigger.add_prefix("!search", "web_search")
    task_ids = trigger.check_message("!search: Maryland 1700", scope="toll")

    assert len(task_ids) == 1


def test_trigger_no_match():
    pool = ResearchPool()
    pool.register(MockResearcher())

    trigger = ResearchTrigger(pool)
    trigger.add_prefix("!lookup", "person_lookup")
    task_ids = trigger.check_message(
        "Who were Timothy's parents?", scope="toll"
    )

    assert len(task_ids) == 0


def test_trigger_implicit():
    pool = ResearchPool()
    pool.register(MockResearcher())

    trigger = ResearchTrigger(pool)
    trigger.add_implicit(r"I don't have (?:enough )?information", "web_search")
    task_ids = trigger.check_response(
        response="I don't have enough information about this person.",
        original_query="Tell me about John Tolle",
        scope="toll",
    )

    assert len(task_ids) == 1


def test_trigger_strip_prefix():
    pool = ResearchPool()
    trigger = ResearchTrigger(pool)
    trigger.add_prefix("!lookup", "person_lookup")
    trigger.add_prefix("!search", "web_search")

    assert trigger.strip_prefix("!lookup: Tim Toll") == "Tim Toll"
    assert trigger.strip_prefix("!search: Maryland") == "Maryland"
    assert trigger.strip_prefix("regular question") is None


def test_trigger_has_no_builtin_rules():
    pool = MagicMock(spec=ResearchPool)
    trigger = ResearchTrigger(pool)

    for command in ("!lookup", "!search", "!find", "!history"):
        message = f"{command}: query"
        assert trigger.check_message(message) == []
        assert trigger.strip_prefix(message) is None

    for response in (
        "I don't have enough information.",
        "No records found.",
        "Could not verify the result.",
    ):
        assert trigger.check_response(response, original_query="query") == []

    pool.submit.assert_not_called()


def test_cancel_task():
    pool = ResearchPool()
    pool.register(MockResearcher())

    task_id = pool.submit(ResearchTask(
        task_type="web_search", query="cancel me"
    ))
    assert pool.cancel(task_id)
    assert pool.get_status()["queue_size"] == 0


# ------------------------------------------------------------------
# Engine and CompositeResearcher tests
# ------------------------------------------------------------------


class MockEngineA(BaseEngine):
    name = "engine_a"
    max_threads = 2
    rate_limit = 0.0

    async def execute(self, query, **kwargs):
        return [
            EngineResult(title=f"A: {query}", content="from engine A"),
        ]


class MockEngineB(BaseEngine):
    name = "engine_b"
    max_threads = 3
    rate_limit = 0.0

    async def execute(self, query, **kwargs):
        return [
            EngineResult(title=f"B: {query}", content="from engine B"),
        ]


class MockSlowEngine(BaseEngine):
    name = "slow"
    max_threads = 1
    timeout = 1.0

    async def execute(self, query, **kwargs):
        await asyncio.sleep(5)  # will timeout
        return []


def test_engine_query():
    engine = MockEngineA()
    results = asyncio.run(engine.query("test"))
    assert len(results) == 1
    assert results[0].source == "engine_a"


def test_engine_stats():
    engine = MockEngineA()
    asyncio.run(engine.query("test"))
    stats = engine.get_stats()
    assert stats["requests"] == 1
    assert stats["errors"] == 0


def test_engine_timeout():
    engine = MockSlowEngine()
    results = asyncio.run(engine.query("test"))
    assert results == []
    assert engine.get_stats()["errors"] == 1


def test_composite_fan_out():
    class TestComposite(CompositeResearcher):
        name = "test_composite"
        capabilities = ["test_search"]

    researcher = TestComposite()
    researcher.add_engine(MockEngineA())
    researcher.add_engine(MockEngineB())

    task = ResearchTask(task_type="test_search", query="hello")
    result = asyncio.run(researcher.research(task))

    assert "engine_a" in result.metadata["engines_used"]
    assert "engine_b" in result.metadata["engines_used"]
    assert result.metadata["total_raw"] >= 2
    assert "A: hello" in result.content
    assert "B: hello" in result.content


def test_composite_dedup():
    class DupEngine(BaseEngine):
        name = "dup"
        max_threads = 1

        async def execute(self, query, **kwargs):
            return [
                EngineResult(
                    title="Same", content="same", url="http://example.com"
                ),
            ]

    class TestComposite(CompositeResearcher):
        name = "dedup_test"
        capabilities = ["test"]

    researcher = TestComposite()
    researcher.add_engine(DupEngine())

    # Use two queries — both produce the same URL
    researcher.build_queries = lambda task: ["q1", "q2"]

    task = ResearchTask(task_type="test", query="test")
    result = asyncio.run(researcher.research(task))

    # Should be deduped to 1
    assert result.metadata["after_dedup"] == 1


def test_composite_max_concurrent():
    class TestComposite(CompositeResearcher):
        name = "concurrent_test"
        capabilities = ["test"]

    researcher = TestComposite()
    researcher.add_engine(MockEngineA())  # 2 threads
    researcher.add_engine(MockEngineB())  # 3 threads

    assert researcher.max_concurrent == 5


def test_composite_with_filter():
    class TestComposite(CompositeResearcher):
        name = "filter_test"
        capabilities = ["test"]

    researcher = TestComposite()
    researcher.add_engine(MockEngineA())
    researcher.add_engine(MockEngineB())

    # Filter that only keeps engine_a results
    researcher.set_filter(
        lambda results, task: [r for r in results if r.source == "engine_a"]
    )

    task = ResearchTask(task_type="test", query="hello")
    result = asyncio.run(researcher.research(task))

    assert "A: hello" in result.content
    assert "B: hello" not in result.content


# ------------------------------------------------------------------
# HttpEngine tests
# ------------------------------------------------------------------


def _make_http_engine(**kwargs):
    return HttpEngine(
        name="test_http",
        base_url="http://localhost:9999",
        **kwargs,
    )


def _mock_response(json_data, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    return resp


def test_http_engine_list_results():
    """POST returns a list-wrapped results array."""
    engine = _make_http_engine()
    fake_resp = _mock_response({
        "results": [
            {"title": "Hit 1", "content": "body one", "url": "http://a.com", "score": 0.9},
            {"title": "Hit 2", "content": "body two", "score": 0.7},
        ]
    })
    with patch.object(engine._session, "post", return_value=fake_resp) as mock_post:
        results = asyncio.run(engine.query("find something"))

    mock_post.assert_called_once()
    call_kwargs = mock_post.call_args
    payload = call_kwargs[1]["json"] if "json" in call_kwargs[1] else call_kwargs[0][1]
    assert payload["query"] == "find something"

    assert len(results) == 2
    assert results[0].title == "Hit 1"
    assert results[0].content == "body one"
    assert results[0].url == "http://a.com"
    assert results[0].score == 0.9
    assert results[1].title == "Hit 2"
    assert results[1].score == 0.7


def test_http_engine_single_object_response():
    """POST returns results as a bare dict (not a list) — wrapped into one result."""
    engine = _make_http_engine()
    # The service returns {"results": {...}} instead of {"results": [{...}]}
    fake_resp = _mock_response({"results": {"title": "Solo", "content": "only one"}})
    with patch.object(engine._session, "post", return_value=fake_resp):
        results = asyncio.run(engine.query("solo"))

    assert len(results) == 1
    assert results[0].title == "Solo"
    assert results[0].content == "only one"


def test_http_engine_kwargs_forwarded_as_options():
    """Extra kwargs are sent as 'options' in the POST body."""
    engine = _make_http_engine()
    fake_resp = _mock_response({"results": []})
    with patch.object(engine._session, "post", return_value=fake_resp) as mock_post:
        asyncio.run(engine.query("q", limit=5, mode="fast"))

    payload = mock_post.call_args[1]["json"]
    assert payload.get("options") == {"limit": 5, "mode": "fast"}


def test_http_engine_http_error_returns_empty():
    """HTTP errors (non-2xx) are caught and return an empty list."""
    import requests

    engine = _make_http_engine()
    resp = MagicMock()
    resp.raise_for_status.side_effect = requests.HTTPError("503")
    with patch.object(engine._session, "post", return_value=resp):
        results = asyncio.run(engine.query("bad request"))

    assert results == []


def test_http_engine_network_error_returns_empty():
    """Network errors (connection refused, timeout) return an empty list."""
    import requests

    engine = _make_http_engine()
    with patch.object(engine._session, "post", side_effect=requests.ConnectionError("refused")):
        results = asyncio.run(engine.query("conn error"))

    assert results == []


def test_http_engine_is_healthy_true():
    engine = _make_http_engine()
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    with patch.object(engine._session, "get", return_value=fake_resp):
        assert engine.is_healthy() is True


def test_http_engine_is_healthy_false_on_error():
    import requests

    engine = _make_http_engine()
    with patch.object(engine._session, "get", side_effect=requests.ConnectionError()):
        assert engine.is_healthy() is False


def test_http_engine_stop_closes_session():
    """stop() shuts down thread pool and closes the HTTP session."""
    engine = _make_http_engine()
    engine.start()
    with patch.object(engine._session, "close") as mock_close:
        engine.stop()
    mock_close.assert_called_once()
