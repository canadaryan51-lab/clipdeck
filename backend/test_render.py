import main
from fastapi.testclient import TestClient


def test_render(monkeypatch, tmp_path):
    media = tmp_path / "video.mp4"
    media.write_bytes(b"video")

    monkeypatch.setattr(main, "_find_media", lambda vid: media)

    canned = [
        {"index": 0, "clip": {"start": 0, "end": 5}, "path": str(tmp_path / "out.mp4"), "id": "x_0"}
    ]
    monkeypatch.setattr(main, "_render", lambda *a, **k: canned)

    client = TestClient(main.app)
    resp = client.post(
        "/api/render",
        json={"id": "x", "clips": [{"start": 0, "end": 5}], "crop916": True},
    )

    assert resp.status_code == 200
    assert resp.json() == {"rendered": canned}
