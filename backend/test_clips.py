import main
from fastapi.testclient import TestClient


def test_clips(monkeypatch, tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")

    monkeypatch.setattr(main, "_find_media", lambda vid: audio)

    canned = [
        {"start": 0.0, "end": 5.0, "title": "Clip", "text": "text", "score": 0.5}
    ]
    monkeypatch.setattr(main, "_find_clips", lambda *a, **k: canned)

    client = TestClient(main.app)
    resp = client.post(
        "/api/clips", json={"id": "x", "min": 1, "max": 10, "count": 2}
    )

    assert resp.status_code == 200
    assert resp.json() == {"clips": canned}
