"""HTTP-level tests for the FastAPI endpoints.

Run against ``build_test_app`` (see conftest.py): same /api routes and response
models as backend/app.py, but with an injected mock RAGSystem and no static-file
mount, so nothing touches ChromaDB, the embedding model, ../frontend or the network.
"""

import pytest

from tests.conftest import COURSE_LINK, COURSE_TITLE, INDEX_HTML, build_test_app


# --------------------------------------------------------------------------- #
# POST /api/query
# --------------------------------------------------------------------------- #
class TestQueryEndpoint:
    def test_new_query_creates_session_and_returns_answer_with_sources(
        self, client, mock_rag_system
    ):
        r = client.post("/api/query", json={"query": "What is MCP?"})

        assert r.status_code == 200
        assert r.json() == {
            "answer": "MCP lets AI apps connect to tools.",
            "sources": [
                {"text": f"{COURSE_TITLE} - Lesson 1", "link": f"{COURSE_LINK}/lesson1"}
            ],
            "session_id": "session_1",
        }
        mock_rag_system.query.assert_called_once_with("What is MCP?", "session_1")

    def test_existing_session_id_is_reused(self, client, mock_rag_system):
        r = client.post(
            "/api/query", json={"query": "follow-up", "session_id": "session_42"}
        )

        assert r.status_code == 200
        assert r.json()["session_id"] == "session_42"
        mock_rag_system.query.assert_called_once_with("follow-up", "session_42")
        assert (
            mock_rag_system.session_manager.session_counter == 0
        )  # no new session minted

    def test_each_sessionless_query_gets_a_fresh_session(self, client):
        ids = [
            client.post("/api/query", json={"query": "q"}).json()["session_id"]
            for _ in range(2)
        ]
        assert ids == ["session_1", "session_2"]

    def test_source_without_link_serializes_link_as_null(self, client, mock_rag_system):
        mock_rag_system.query.return_value = ("a", [{"text": "Some Course"}])

        r = client.post("/api/query", json={"query": "q"})

        assert r.json()["sources"] == [{"text": "Some Course", "link": None}]

    def test_no_sources_is_an_empty_list(self, client, mock_rag_system):
        mock_rag_system.query.return_value = ("Hello!", [])

        assert client.post("/api/query", json={"query": "hi"}).json()["sources"] == []

    def test_rag_failure_returns_500_with_error_detail(self, client, mock_rag_system):
        mock_rag_system.query.side_effect = RuntimeError("model not found")

        r = client.post("/api/query", json={"query": "q"})

        assert r.status_code == 500
        assert r.json() == {"detail": "model not found"}

    def test_malformed_sources_from_rag_become_500(self, client, mock_rag_system):
        # A plain-string source (the stale List[str] hint on RAGSystem.query) fails
        # Source validation inside the handler's try, so the client gets a 500.
        mock_rag_system.query.return_value = ("a", ["just a string"])

        assert client.post("/api/query", json={"query": "q"}).status_code == 500

    @pytest.mark.parametrize(
        "body", [{}, {"session_id": "session_1"}, {"query": None}, {"query": 123}]
    )
    def test_invalid_body_is_422_and_never_reaches_rag(
        self, client, mock_rag_system, body
    ):
        r = client.post("/api/query", json=body)

        assert r.status_code == 422
        mock_rag_system.query.assert_not_called()

    def test_non_json_body_is_422(self, client):
        r = client.post(
            "/api/query",
            content="not json",
            headers={"Content-Type": "application/json"},
        )
        assert r.status_code == 422

    def test_get_is_not_allowed(self, client):
        assert client.get("/api/query").status_code == 405


# --------------------------------------------------------------------------- #
# GET /api/courses
# --------------------------------------------------------------------------- #
class TestCoursesEndpoint:
    def test_returns_course_stats(self, client):
        r = client.get("/api/courses")

        assert r.status_code == 200
        assert r.json() == {"total_courses": 1, "course_titles": [COURSE_TITLE]}

    def test_empty_catalog(self, client, mock_rag_system):
        mock_rag_system.get_course_analytics.return_value = {
            "total_courses": 0,
            "course_titles": [],
        }

        assert client.get("/api/courses").json() == {
            "total_courses": 0,
            "course_titles": [],
        }

    def test_analytics_failure_returns_500(self, client, mock_rag_system):
        mock_rag_system.get_course_analytics.side_effect = RuntimeError(
            "chroma unavailable"
        )

        r = client.get("/api/courses")

        assert r.status_code == 500
        assert r.json()["detail"] == "chroma unavailable"

    def test_missing_analytics_key_returns_500(self, client, mock_rag_system):
        mock_rag_system.get_course_analytics.return_value = {"total_courses": 3}

        assert client.get("/api/courses").status_code == 500


# --------------------------------------------------------------------------- #
# DELETE /api/session/{session_id}
# --------------------------------------------------------------------------- #
class TestDeleteSessionEndpoint:
    def test_deletes_history_so_session_starts_fresh(self, client, mock_rag_system):
        sm = mock_rag_system.session_manager
        sid = sm.create_session()
        sm.add_exchange(sid, "q", "a")

        r = client.delete(f"/api/session/{sid}")

        assert r.status_code == 200
        assert r.json() == {"status": "ok"}
        assert sm.get_conversation_history(sid) is None

    def test_unknown_session_is_idempotent(self, client):
        for _ in range(2):
            r = client.delete("/api/session/does_not_exist")
            assert r.status_code == 200
            assert r.json() == {"status": "ok"}


# --------------------------------------------------------------------------- #
# GET / (frontend)
# --------------------------------------------------------------------------- #
class TestRoot:
    def test_root_serves_html(self, client):
        r = client.get("/")

        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/html")
        assert r.text == INDEX_HTML

    def test_unknown_api_route_is_404(self, client):
        assert client.get("/api/nope").status_code == 404

    def test_cors_preflight_allows_any_origin(self, client):
        r = client.options(
            "/api/query",
            headers={
                "Origin": "http://example.com",
                "Access-Control-Request-Method": "POST",
            },
        )

        assert r.status_code == 200
        assert r.headers["access-control-allow-origin"] in ("*", "http://example.com")


# --------------------------------------------------------------------------- #
# Drift guard: the test app must expose the same API as backend/app.py
# --------------------------------------------------------------------------- #
def _api_routes(app):
    return {
        (route.path, frozenset(route.methods))
        for route in app.routes
        if getattr(route, "path", "").startswith("/api/")
    }


def _strip_descriptions(node):
    """Drop OpenAPI `description`s (docstrings) so only structure is compared."""
    if isinstance(node, dict):
        return {
            k: _strip_descriptions(v) for k, v in node.items() if k != "description"
        }
    if isinstance(node, list):
        return [_strip_descriptions(v) for v in node]
    return node


def _schemas(app):
    return _strip_descriptions(app.openapi()["components"]["schemas"])


def _response_schema(app, path, method):
    return _strip_descriptions(app.openapi()["paths"][path][method]["responses"]["200"])


def test_test_app_api_matches_real_app(real_app, mock_rag_system):
    app, _ = real_app
    test_app = build_test_app(mock_rag_system)

    assert _api_routes(test_app) == _api_routes(app)
    # Same request/response models (names, fields, types, required-ness).
    assert _schemas(test_app) == _schemas(app)
    for path, method in [("/api/query", "post"), ("/api/courses", "get")]:
        assert _response_schema(test_app, path, method) == _response_schema(
            app, path, method
        )


def test_real_app_serves_frontend_at_root(real_app):
    from fastapi.testclient import TestClient

    app, _ = real_app
    r = TestClient(app).get("/")  # no `with`: skip lifespan so ../docs isn't ingested

    assert r.status_code == 200
    assert "<html" in r.text.lower()
