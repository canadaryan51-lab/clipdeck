import os
import sys
import types

os.environ.setdefault("POSTIZ_URL", "http://postiz.test")
os.environ.setdefault("POSTIZ_API_KEY", "secret")

import main
from fastapi.testclient import TestClient


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("http error")


class FakeClient:
    requests = []

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, headers=None, files=None, json=None):
        FakeClient.requests.append(
            {"url": url, "headers": headers or {}, "files": files, "json": json}
        )
        if url.endswith("/upload"):
            return _Resp({"id": "media-1", "path": "/uploads/clip.mp4"})
        return _Resp({"id": "post-1"})


def test_publish_upload_and_posts_shape(monkeypatch, tmp_path):
    FakeClient.requests = []

    media_file = tmp_path / "clip.mp4"
    media_file.write_bytes(b"video")
    monkeypatch.setattr(main, "_resolve_clip", lambda clip, vid: str(media_file))

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.AsyncClient = FakeClient
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    client = TestClient(main.app)
    resp = client.post(
        "/api/publish",
        json={
            "videoId": "v1",
            "posts": [
                {
                    "clip": "x",
                    "platforms": ["p1", "p2"],
                    "caption": "hi",
                    "at": "2026-12-20T10:00:00",
                }
            ],
        },
    )

    assert resp.status_code == 200
    assert resp.json() == {"scheduled": 1}

    assert len(FakeClient.requests) == 2
    upload, post = FakeClient.requests

    assert upload["url"] == "http://postiz.test/public/v1/upload"
    assert upload["headers"]["Authorization"] == "Bearer secret"
    assert "file" in (upload["files"] or {})

    assert post["url"] == "http://postiz.test/public/v1/posts"
    body = post["json"]
    assert body["type"] == "schedule"
    assert len(body["posts"]) == 2
    ids = {entry["integration"]["id"] for entry in body["posts"]}
    assert ids == {"p1", "p2"}
    for entry in body["posts"]:
        img = entry["value"][0]["image"][0]
        assert img == {"id": "media-1", "path": "/uploads/clip.mp4"}
        assert entry["value"][0]["content"] == "hi"
