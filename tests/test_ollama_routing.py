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
