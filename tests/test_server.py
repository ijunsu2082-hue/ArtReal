import copy
import io
import json
import logging
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from artreal import detector as detector_module
from artreal import server
from artreal.report import NOT_GROUNDS, build_report

THRESHOLDS = {"ai_at": 0.9, "human_at": 0.1, "max_spread": 0.5, "calibrated": False, "note": "x"}
NO_CREDENTIALS = {
    "status": "none", "declares_ai": False, "declares_capture": False,
    "issuer": None, "generator": None, "signed_at": None,
    "source_types": [], "actions": [], "detail": "Credentials detail.",
}
NO_PROVENANCE = {
    "content_credentials": NO_CREDENTIALS, "ai_markers": [], "metadata": [],
    "has_metadata": False, "summary": "Nothing found.",
}
FILE = {"name": "a.png", "width": 1000, "height": 800}
MARKER = {"source": "PNG text", "field": "parameters", "value": "x", "tool": "Some Tool"}


def detection(verdict="inconclusive", score=0.5, spread=0.04):
    return {
        "score": score, "spread": spread, "verdict": verdict, "thresholds": THRESHOLDS,
        "views": [
            {"id": "original", "label": "Original", "score": score},
            {"id": "jpeg", "label": "Recompressed as JPEG", "score": score},
        ],
        "regions": {"rows": 3, "cols": 3, "scores": [score] * 9},
        "inference_ms": 1,
    }


AI = detection("likely_ai", 0.97)
HUMAN = detection("likely_human", 0.02)
UNCLEAR = detection()
UNSTABLE = detection("inconclusive", 0.95, 0.8)


def provenance(ai_markers=(), metadata=(), **credentials):
    result = copy.deepcopy(NO_PROVENANCE)
    result["content_credentials"].update(credentials)
    result["ai_markers"] = list(ai_markers)
    result["metadata"] = list(metadata)
    result["has_metadata"] = bool(metadata)
    return result


def titles(report):
    return [f["title"] for f in report["findings"]]


class FakeDetector:
    result = AI
    active = 0
    peak = 0
    lock = threading.Lock()

    def analyze(self, img):
        assert img.mode == "RGB"
        with self.lock:
            FakeDetector.active += 1
            FakeDetector.peak = max(self.peak, self.active)
        time.sleep(0.02)
        with self.lock:
            FakeDetector.active -= 1
        return self.result


def png(size=(500, 460)):
    buf = io.BytesIO()
    Image.new("RGB", size, "teal").save(buf, "PNG")
    return buf.getvalue()


def send(client, data, name="a.png"):
    return client.post("/api/analyze", files={"file": (name, data, "text/plain")})


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "Detector", FakeDetector)
    monkeypatch.setattr(server, "read_provenance", lambda data, mime, img: NO_PROVENANCE)
    with TestClient(server.app, raise_server_exceptions=False) as c:
        yield c


@pytest.mark.parametrize("detected", [AI, HUMAN, UNCLEAR, UNSTABLE])
@pytest.mark.parametrize("evidence", [
    provenance(),
    provenance([MARKER]),
    provenance(metadata=[{"group": "Camera", "field": "Model", "value": "X"}]),
    provenance(status="untrusted", declares_ai=True),
    provenance(status="untrusted", declares_capture=True),
    provenance(status="invalid", declares_ai=True),
    provenance(status="unreadable"),
    provenance(status="valid"),
    provenance(status="valid", declares_capture=True),
])
def test_only_valid_ai_credentials_change_the_verdict(detected, evidence):
    report = build_report(FILE, detected, evidence)
    assert (report["verdict"], report["basis"]) == (detected["verdict"], "model")


@pytest.mark.parametrize("detected", [AI, HUMAN, UNCLEAR, UNSTABLE])
def test_valid_ai_credentials_decide(detected):
    report = build_report(FILE, detected, provenance(status="valid", declares_ai=True, issuer="Org"))
    assert (report["verdict"], report["basis"]) == ("likely_ai", "provenance")
    assert report["detector"]["verdict"] == detected["verdict"]
    assert NOT_GROUNDS in report["limitations"][0]


def test_wording():
    evidence = [
        provenance(status=s, declares_ai=a, declares_capture=c, issuer="Org")
        for s in ("none", "valid", "untrusted", "invalid", "unreadable")
        for a in (False, True) for c in (False, True)
    ] + [provenance([MARKER])]
    for detected in (AI, HUMAN, UNCLEAR, UNSTABLE):
        for item in evidence:
            report = build_report(FILE, detected, item)
            spoken = [f["title"] + " " + f["detail"] for f in report["findings"]]
            text = json.dumps([report["headline"], spoken, report["limitations"]]).lower()
            assert not any(word in text for word in ("proof", "prove", "probab", "%", "percent"))
            assert (NOT_GROUNDS.lower() in text) == (report["verdict"] == "likely_ai")


def test_findings_use_contract_values():
    for detected in (AI, HUMAN, UNCLEAR, UNSTABLE):
        for f in build_report(FILE, detected, provenance([MARKER]))["findings"]:
            assert set(f) == {"kind", "tone", "title", "detail"}
            assert f["kind"] in {"model", "robustness", "provenance", "metadata", "quality"}
            assert f["tone"] in {"ai", "human", "neutral", "caution"}


def test_missing_metadata_is_neutral():
    found = build_report(FILE, AI, provenance())["findings"]
    assert [f["tone"] for f in found if f["kind"] == "metadata"] == ["neutral"]


def test_ai_marker_is_a_caution():
    found = build_report(FILE, HUMAN, provenance([MARKER]))["findings"]
    metadata = [f for f in found if f["kind"] == "metadata"]
    assert [f["tone"] for f in metadata] == ["caution"]
    assert "Some Tool" in metadata[0]["detail"]


def test_capture_credentials_against_ai_score():
    report = build_report(FILE, AI, provenance(status="valid", declares_capture=True))
    assert "The evidence points in different directions" in titles(report)
    assert "camera capture" in report["headline"]


def test_robustness_findings():
    split = {**AI, "views": [{"score": 0.97}, {"score": 0.6}]}
    assert "The versions agreed" in titles(build_report(FILE, AI, provenance()))
    assert "The versions disagreed" in titles(build_report(FILE, UNSTABLE, provenance()))
    assert "Some versions gave a different reading" in titles(build_report(FILE, split, provenance()))


@pytest.mark.parametrize("size,expected", [
    ((439, 800), ["This image is small"]),
    ((440, 800), []),
    ((1200, 440), ["This image is very long or wide"]),
])
def test_quality_findings(size, expected):
    file = {"name": "a", "width": size[0], "height": size[1]}
    found = build_report(file, AI, provenance())["findings"]
    assert [f["title"] for f in found if f["kind"] == "quality"] == expected


def test_analyze_shape(client):
    response = send(client, png(), "C:\\art\\my\u202e work.png")
    body = response.json()
    assert response.status_code == 200
    assert set(body) == {
        "verdict", "basis", "headline", "file", "detector", "provenance", "findings", "limitations",
    }
    assert body["file"] == {
        "name": "my work.png", "format": "PNG", "mime": "image/png", "width": 500, "height": 460,
        "bytes": len(png()), "megapixels": 0.23,
    }
    assert set(body["detector"]["thresholds"]) == {"ai_at", "human_at", "max_spread", "calibrated"}
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("data,status,code", [
    (b"", 400, "empty_file"),
    (b"just some text", 415, "unsupported_format"),
    (png()[:200], 422, "corrupt_image"),
    (png((63, 500)), 422, "too_small"),
    (b"\0" * (server.MAX_BYTES + 1), 413, "too_large"),
    (b"\0" * (server.MAX_BODY + 1), 413, "too_large"),
])
def test_errors(client, data, status, code):
    response = send(client, data)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["message"]


def test_requests_without_a_file(client):
    replies = [
        client.post("/api/analyze"),
        client.post("/api/analyze", json={"file": "x"}),
        client.post("/api/analyze", data={"file": "text"}),
        client.post("/api/analyze", files={"other": ("a.png", png())}),
        client.post("/api/analyze", content=b"junk", headers={"Content-Type": "multipart/form-data"}),
        client.post("/api/analyze", content=b"junk", headers={"Content-Type": "multipart/form-data; boundary=x"}),
    ]
    assert [(r.status_code, r.json()["error"]["code"]) for r in replies] == [(400, "empty_file")] * 6


def test_large_upload_stays_in_memory(client, monkeypatch):
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", lambda self: pytest.fail("written to disk"))
    assert send(client, png() + b"\0" * 20_000_000).status_code == 200


def test_busy(client):
    server.app.state.pending = server.MAX_PENDING
    response = send(client, png())
    assert (response.status_code, response.json()["error"]["code"]) == (429, "busy")
    server.app.state.pending = 0
    assert send(client, png()).status_code == 200


def test_burst_runs_one_at_a_time_and_recovers(client):
    FakeDetector.peak = 0
    with ThreadPoolExecutor(20) as pool:
        codes = list(pool.map(lambda _: send(client, png()).status_code, range(20)))
    assert set(codes) <= {200, 429} and 200 in codes
    assert FakeDetector.peak == 1
    assert server.app.state.pending == 0


def test_internal_error_hides_details(client, monkeypatch, caplog):
    def fail(data, mime, img):
        raise ValueError("secret-name.png")

    monkeypatch.setattr(server, "read_provenance", fail)
    with caplog.at_level(logging.DEBUG):
        response = send(client, png(), "secret-name.png")
    assert (response.status_code, response.json()["error"]["code"]) == (500, "internal")
    assert "secret-name" not in response.text + caplog.text
    assert "ValueError" in caplog.text
    assert server.app.state.pending == 0


def test_security_headers_everywhere(client):
    for response in (client.get("/api/health"), client.get("/missing"), send(client, b"")):
        policy = response.headers["content-security-policy"]
        assert "default-src 'self'" in policy and "img-src 'self' blob: data:" in policy
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"
        assert "x-frame-options" not in response.headers


def test_small_endpoints(client, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "EXAMPLES", tmp_path)
    monkeypatch.setattr(server, "EVALUATION", tmp_path / "results.json")
    assert client.get("/api/health").json() == {"status": "ok", "model_loaded": True}
    assert client.get("/api/examples").json() == []
    missing = client.get("/api/evaluation")
    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "not_available")
    (tmp_path / "examples.json").write_text('[{"file": "a.jpg"}]')
    (tmp_path / "results.json").write_text('{"n": 1}')
    assert client.get("/api/examples").json() == [{"file": "a.jpg"}]
    assert client.get("/api/evaluation").json() == {"n": 1}


def test_unknown_routes_use_the_error_shape(client):
    assert client.get("/missing").json()["error"]["code"] == "not_found"
    assert client.get("/static/../artreal/server.py").status_code == 404
    assert client.get("/static/%2e%2e/requirements.txt").status_code == 404
    assert client.get("/api/analyze").json()["error"]["code"] == "method_not_allowed"


@pytest.mark.model
@pytest.mark.skipif(not detector_module.MODEL_PATH.is_file(), reason="model file missing")
def test_real_model():
    with TestClient(server.app) as c:
        response = send(c, png())
    body = response.json()
    assert response.status_code == 200
    assert 0 <= body["detector"]["score"] <= 1
    assert len(body["detector"]["views"]) == 5
    assert len(body["detector"]["regions"]["scores"]) == 9
    assert body["provenance"]["content_credentials"]["status"] == "none"
    assert body["verdict"] == body["detector"]["verdict"]
