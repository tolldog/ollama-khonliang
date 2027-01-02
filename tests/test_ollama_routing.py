import socket

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from khonliang.client import OllamaClient
from khonliang.errors import LLMUnavailableError
from khonliang.pool import ModelPool


async def test_roles_sharing_a_model_send_distinct_routing_headers():
    requests = []

    async def generate(request):
        payload = await request.json()
        requests.append((
            request.headers["X-Khonliang-Role"], request.headers["X-Khonliang-Caller"],
            payload["model"],
        ))
        return web.json_response({"response": payload["prompt"], "done": True})

    app = web.Application()
    app.router.add_post("/api/generate", generate)
    async with TestServer(app) as server:
        pool = ModelPool(
            {"extractor": "shared", "assessor": "shared"},
            base_url=str(server.make_url("/")),
            caller="researcher-primary",
        )
        try:
            assert await pool.get_client("extractor").generate("extract") == "extract"
            assessor = pool.get_client("assessor")
            chunks = [chunk async for chunk in assessor.stream_generate("assess")]
            assert chunks == ["assess"]
        finally:
            await pool.close_all()

    assert requests == [
        ("extractor", "researcher-primary", "shared"),
        ("assessor", "researcher-primary", "shared"),
    ]


async def test_connection_refused_replays_the_request_on_fallback(caplog):
    requests = []

    async def embed(request):
        requests.append((request.headers["X-Khonliang-Role"], await request.json()))
        return web.json_response({"embeddings": [[0.5]]})

    app = web.Application()
    app.router.add_post("/api/embed", embed)
    with socket.socket() as unlistened:
        unlistened.bind(("127.0.0.1", 0))
        async with TestServer(app) as fallback:
            client = OllamaClient(
                model="test-embedder",
                base_url=f"http://127.0.0.1:{unlistened.getsockname()[1]}",
                fallback_base_url=str(fallback.make_url("/")),
                headers={"X-Khonliang-Role": "embedder"},
            )
            try:
                assert await client.embed("example") == [[0.5]]
            finally:
                await client.close()

    assert requests == [("embedder", {"model": "test-embedder", "input": "example"})]
    assert "retrying once" in caplog.text


async def test_tls_failure_does_not_replay_prompt_on_fallback():
    """A TLS handshake failure (here: https to a plain-HTTP server) is a
    ClientConnectorError subclass but must not send the prompt to the
    fallback URL."""
    hits = []

    async def anything(request):
        hits.append(request.url.port)
        return web.json_response({"embeddings": [[0.5]]})

    app = web.Application()
    app.router.add_post("/api/embed", anything)
    async with TestServer(app) as plain, TestServer(app) as fallback:
        client = OllamaClient(
            model="test-embedder",
            base_url=f"https://127.0.0.1:{plain.port}",
            fallback_base_url=str(fallback.make_url("/")),
        )
        try:
            with pytest.raises(Exception):
                await client.embed("secret prompt")
        finally:
            await client.close()

    assert hits == []


async def test_http_500_does_not_try_fallback():
    requests = []

    async def unavailable(request):
        requests.append("primary")
        return web.Response(status=500)

    async def tags(request):
        requests.append("fallback")
        return web.json_response({"models": [{"name": "available"}]})

    primary_app = web.Application()
    primary_app.router.add_get("/api/tags", unavailable)
    fallback_app = web.Application()
    fallback_app.router.add_get("/api/tags", tags)
    async with TestServer(primary_app) as primary, TestServer(fallback_app) as fallback:
        client = OllamaClient(
            base_url=str(primary.make_url("/")), fallback_base_url=str(fallback.make_url("/"))
        )
        try:
            with pytest.raises(LLMUnavailableError):
                await client.list_models()
        finally:
            await client.close()

    assert requests == ["primary"]


async def test_model_num_ctx_is_sent_for_that_model_on_every_generate_path():
    """A per-model context must ride on every request for the model (plain,
    JSON-mode, streamed) or Ollama reloads it whenever two calls disagree;
    other models keep the server default and an explicit option wins."""
    options = []

    async def generate(request):
        payload = await request.json()
        options.append((payload["model"], payload.get("format"), payload["options"].get("num_ctx")))
        return web.json_response({"response": '{"ok": true}', "done": True})

    app = web.Application()
    app.router.add_post("/api/generate", generate)
    async with TestServer(app) as server:
        pool = ModelPool(
            {"summarizer": "big", "extractor": "small"},
            base_url=str(server.make_url("/")),
            model_num_ctx={"big": 8192},
        )
        try:
            big = pool.get_client("summarizer")
            assert big.num_ctx_for("big") == 8192
            assert big.num_ctx_for("small") is None
            await big.generate("plain")
            await big.generate_json("json")
            [_ async for _ in big.stream_generate("stream")]
            await big.generate("override", extra_options={"num_ctx": 2048})
            await big.generate_json("other model", model="small")
            await pool.get_client("extractor").generate("small")
        finally:
            await pool.close_all()

    assert options == [
        ("big", None, 8192),
        ("big", "json", 8192),
        ("big", None, 8192),
        ("big", None, 2048),
        ("small", "json", None),
        ("small", None, None),
    ]


async def test_dispatch_hints_scope_concurrent_calls_on_one_client():
    import asyncio

    from khonliang.dispatch_hints import dispatch_hints

    seen = {}

    async def generate(request):
        payload = await request.json()
        h = request.headers
        seen[payload["prompt"]] = (
            h.get("X-Khonliang-Role"), h.get("X-Khonliang-Queue"),
            h.get("X-Khonliang-Job"), h.get("X-Khonliang-Est-S"),
        )
        await asyncio.sleep(0.01)
        return web.json_response({"response": "", "done": True})

    app = web.Application()
    app.router.add_post("/api/generate", generate)
    async with TestServer(app) as server:
        pool = ModelPool({"summarizer": "m"}, base_url=str(server.make_url("/")))
        client = pool.get_client("summarizer")

        async def batch_item():
            with dispatch_hints(queue="batch", logical_job_id="b1"):
                with dispatch_hints(est_s=20):
                    await client.generate("batch")

        try:
            await asyncio.gather(batch_item(), client.generate("fresh"))
            await client.generate("after")
        finally:
            await pool.close_all()

    assert seen == {
        "batch": ("summarizer", "batch", "b1", "20"),
        "fresh": ("summarizer", None, None, None),
        "after": ("summarizer", None, None, None),
    }


def test_dispatch_hints_reject_nonpositive_estimate():
    from khonliang.dispatch_hints import dispatch_hints

    with pytest.raises(ValueError):
        with dispatch_hints(est_s=0):
            pass
