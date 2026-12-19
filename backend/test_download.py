import types

import main
from fastapi.testclient import TestClient


def test_download(monkeypatch):
    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=True):
            return {"id": "abc123", "title": "Test Video", "duration": 10}

    fake_mod = types.ModuleType("yt_dlp")
    fake_mod.YoutubeDL = FakeYDL
    monkeypatch.setattr(main, "yt_dlp", fake_mod)
    main.YT_DLP_AVAILABLE = True

    client = TestClient(main.app)
    resp = client.post(
        "/api/download",
        json={"url": "http://example.com/v", "quality": "720", "format": "mp4"},
    )

    assert resp.status_code == 200
    assert resp.json() == {"id": "abc123", "title": "Test Video", "duration": 10}
