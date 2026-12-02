"""Edge mode: /v1/speak serves its own bank and fetches misses from an upstream
whizz-tts server (SPEAK_UPSTREAM_URL) instead of calling Gemini.

Most tests point the edge at a stdlib HTTP server standing in for upstream, so
the real urllib client is exercised; the last one runs a real upstream server
in a subprocess (Gemini faked there) to pin the edge <-> upstream contract.
"""
import logging
import os
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jwt
import pytest
from fastapi.testclient import TestClient

from src.upstream import UpstreamTLS
from tests.conftest import AUDIO
from wordbank.manifest import DONE, Manifest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN = "edge-token"


class FakeUpstream:
    """Answers POST /v1/speak like the real server would; `respond(fields)`
    -> (status, headers, body) can be swapped per test. Records every request.
    `tls=(cert, key)` serves HTTPS with that certificate; `clients` (a PEM
    file) then requires a client certificate from it (mutual TLS)."""

    def __init__(self, tls=None, clients=None):
        self.requests = []
        self.delay = 0.0
        self.respond = self._ok
        up = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                fields = dict(urllib.parse.parse_qsl(raw.decode()))
                up.requests.append({"path": self.path, "accept": self.headers.get("Accept"),
                                    "auth": self.headers.get("Authorization"), **fields})
                time.sleep(up.delay)
                status, headers, body = up.respond(fields)
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST            # what urllib turns a redirected POST into

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        if tls:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(*tls)
            if clients:
                ctx.verify_mode = ssl.CERT_REQUIRED
                ctx.load_verify_locations(clients)
            self.server.socket = ctx.wrap_socket(self.server.socket, server_side=True)
        self.url = f"{'https' if tls else 'http'}://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    @staticmethod
    def _ok(fields):
        voice = fields.get("voice", "Kore")
        body = b"OggS" + f"|{fields['text']}|{voice}|{fields.get('instruct', '')}".encode()
        return 200, {"Content-Type": "audio/ogg", "X-Source": "gemini", "X-Voice": voice}, body


@pytest.fixture
def upstream():
    up = FakeUpstream()
    yield up
    up.close()


@pytest.fixture
def edge(bank_env, fake_gemini, upstream, monkeypatch):
    monkeypatch.setenv("SPEAK_UPSTREAM_URL", upstream.url + "/")   # trailing slash tolerated
    monkeypatch.setenv("SPEAK_UPSTREAM_TOKEN", TOKEN)
    from src.server import app
    with TestClient(app) as c:
        c.upstream, c.gemini, c.paths = upstream, fake_gemini, bank_env
        yield c


def _speak(client, **data):
    return client.post("/v1/speak", headers=AUDIO, data=data)


def _phrases(paths):
    m = Manifest(str(paths.db), table="phrases", text_col="text")
    try:
        return [dict(r) for r in m.iter_rows()]
    finally:
        m.close()


def test_miss_is_fetched_from_upstream_saved_and_then_served_locally(edge):
    r = _speak(edge, text="hello there", voice="puck")
    assert r.status_code == 200, r.text
    assert r.headers["x-source"] == "upstream" and r.headers["x-voice"] == "Puck"
    assert r.content == b"OggS|hello there|Puck|"

    [req] = edge.upstream.requests
    assert req == {"path": "/v1/speak", "accept": "audio/ogg", "auth": f"Bearer {TOKEN}",
                   "text": "hello there", "lang": "en-us", "voice": "Puck"}
    [row] = _phrases(edge.paths)
    assert row["voice"] == "Puck" and row["status"] == DONE
    assert (edge.paths.ogg / (row["file_path"][:-4] + ".ogg")).read_bytes() == r.content

    again = _speak(edge, text="Hello there", voice="Puck")
    assert again.headers["x-source"] == "bank" and again.content == r.content
    assert len(edge.upstream.requests) == 1
    assert edge.gemini.calls == []                  # an edge never calls Gemini itself


def test_a_miss_is_banked_under_the_upstreams_clip_id_and_served_by_it(edge):
    cid = str(uuid.uuid4())
    edge.upstream.respond = lambda f: (200, {"X-Voice": "Puck", "X-Clip-Id": cid}, b"OggS-x")
    body = edge.post("/v1/speak", data={"text": "hello there", "voice": "Puck"}).json()
    assert (body["id"], body["source"], body["audio_url"]) == (cid, "upstream", f"/v1/clip/{cid}")
    assert edge.get(body["audio_url"]).content == b"OggS-x"


def test_packaged_bank_serves_without_asking_upstream(edge):
    rel = "en-us/gemini-Kore/0/1_cat.wav"
    ogg = edge.paths.ogg / "en-us/gemini-Kore/0/1_cat.ogg"
    ogg.parent.mkdir(parents=True)
    ogg.write_bytes(b"OggS-cat")
    m = Manifest(str(edge.paths.db))
    m.add_words(["cat"], "en-us", voice="Kore")
    m.set_status(m.iter_rows()[0]["id"], DONE, file_path=rel, voice="Kore")
    m.close()

    r = _speak(edge, text="cat")
    assert r.headers["x-source"] == "bank" and r.content == b"OggS-cat"
    assert edge.upstream.requests == []


def test_no_voice_is_forwarded_as_none_and_filed_under_the_voice_upstream_used(edge):
    """Upstream applies its own default/any-banked rule; a word-bank hit there
    reports the voice's label, which the phrase is filed under here too."""
    edge.upstream.respond = lambda f: (200, {"X-Source": "bank", "X-Voice": "Kore"}, b"OggS-word")
    r = _speak(edge, text="cat")
    assert "voice" not in edge.upstream.requests[0]
    assert r.headers["x-voice"] == "Kore"
    assert [p["voice"] for p in _phrases(edge.paths)] == ["Kore"]

    pinned = _speak(edge, text="cat", voice="Kore")   # now a local hit in that voice
    assert pinned.headers["x-source"] == "bank" and len(edge.upstream.requests) == 1


def test_an_older_upstreams_phrase_label_is_filed_as_the_plain_label(edge):
    """An upstream on code from before phrases took their word labels reports
    "gemini-<Voice>": filed (and reported) as the plain label, in the usual
    `gemini-<Voice>` directory, so a pinned request is a local hit next."""
    edge.upstream.respond = lambda f: (200, {"X-Source": "gemini", "X-Voice": "gemini-puck"},
                                       b"OggS-old")
    r = _speak(edge, text="hello there", voice="Puck")
    assert r.status_code == 200 and r.headers["x-voice"] == "Puck"
    [row] = _phrases(edge.paths)
    assert row["voice"] == "Puck" and row["file_path"].startswith("en-us/gemini-Puck/phrases/")

    again = _speak(edge, text="hello there", voice="Puck")
    assert again.headers["x-source"] == "bank" and len(edge.upstream.requests) == 1


def test_instruct_is_forwarded_and_never_saved(edge):
    for _ in range(2):
        r = _speak(edge, text="hello there", voice="Puck", instruct="whisper")
        assert r.headers["x-source"] == "upstream" and r.content.endswith(b"|whisper")
    assert [q["instruct"] for q in edge.upstream.requests] == ["whisper", "whisper"]
    assert _phrases(edge.paths) == []


@pytest.mark.parametrize("status,body,want_status,want_detail", [
    (400, b'{"detail":"unknown Gemini voice"}', 400, "unknown Gemini voice"),
    (401, b'{"detail":"invalid token"}', 502, "rejected the edge's token"),
    (502, b'{"detail":"Gemini TTS failed: quota"}', 502, "Gemini TTS failed: quota"),
    (200, b'{"not":"audio"}', 502, "not OGG audio"),
])
def test_upstream_failures_map_to_clear_errors_and_save_nothing(edge, status, body,
                                                               want_status, want_detail):
    edge.upstream.respond = lambda f: (status, {"Content-Type": "application/json"}, body)
    r = _speak(edge, text="hello there", voice="Puck")
    assert r.status_code == want_status and want_detail in r.json()["detail"]
    assert _phrases(edge.paths) == []


def test_voice_preview_is_made_by_the_upstream(edge):
    """An edge has no Gemini key: /v1/gemini/tts goes upstream with the
    fields given (defaults are upstream's), and its WAV comes back as is."""
    edge.upstream.respond = lambda f: (200, {"Content-Type": "audio/wav"}, b"RIFF" + f["text"].encode())
    r = edge.post("/v1/gemini/tts", data={"text": "hello", "voice": "puck", "style": "calm"})
    assert (r.status_code, r.content, r.headers["content-type"]) == (200, b"RIFFhello", "audio/wav")
    [q] = edge.upstream.requests
    assert q == {"path": "/v1/gemini/tts", "accept": "audio/wav", "auth": f"Bearer {TOKEN}",
                 "text": "hello", "voice": "Puck", "style": "calm"}
    assert edge.gemini.calls == []


def _self_signed(tmp_path, name):
    """A self-signed certificate for 127.0.0.1, made as for an upstream -> (cert, key)."""
    cert, key = tmp_path / f"{name}.pem", tmp_path / f"{name}.key"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
                    "-nodes", "-days", "1", "-subj", f"/CN={name}",
                    "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)
    return str(cert), str(key)


def test_a_pinned_upstream_certificate_is_the_only_one_trusted(edge, tmp_path, monkeypatch):
    """SPEAK_UPSTREAM_CA: the upstream's own self-signed certificate is
    trusted; an upstream presenting any other is refused before the token is sent."""
    import src.server as server_mod
    pinned, other = _self_signed(tmp_path, "pinned"), _self_signed(tmp_path, "other")
    up = FakeUpstream(tls=pinned)
    try:
        monkeypatch.setenv("SPEAK_UPSTREAM_URL", up.url)
        monkeypatch.setattr(server_mod, "SPEAK_UPSTREAM_TLS", UpstreamTLS(pinned[0]))
        assert _speak(edge, text="hello there").headers["x-source"] == "upstream"
        monkeypatch.setattr(server_mod, "SPEAK_UPSTREAM_TLS", UpstreamTLS(other[0]))
        r = _speak(edge, text="hello again")
        assert r.status_code == 502 and "not trusted" in r.json()["detail"]
        assert [q["text"] for q in up.requests] == ["hello there"]
    finally:
        up.close()


def test_mutual_tls_the_upstream_serves_only_the_edges_certificate(edge, tmp_path, monkeypatch):
    """The edge makes its key and certificate on its first start (key 0600,
    kept on later starts); an upstream that trusts that certificate serves it,
    also next to another edge's made the same way (OpenSSL looks a trusted
    certificate up by name: two edges named alike, one would be refused), and
    one that trusts another refuses it."""
    import src.server as server_mod
    from src.client_cert import ensure
    server = _self_signed(tmp_path, "upstream")
    mine = UpstreamTLS(server[0], str(tmp_path / "edge" / "cert.pem"), str(tmp_path / "edge" / "key.pem"))
    server_mod._prepare_upstream_tls(mine)
    assert os.stat(mine.keyfile).st_mode & 0o777 == 0o600
    assert ensure(mine.certfile, mine.keyfile) is False
    monkeypatch.setattr(server_mod, "SPEAK_UPSTREAM_TLS", mine)
    other = str(tmp_path / "other" / "cert.pem")
    ensure(other, str(tmp_path / "other" / "key.pem"))
    trusted = tmp_path / "clients.pem"
    trusted.write_text(open(other).read() + open(mine.certfile).read())
    for clients, want in ((str(trusted), 200), (_self_signed(tmp_path, "someone")[0], 502)):
        up = FakeUpstream(tls=server, clients=clients)
        try:
            monkeypatch.setenv("SPEAK_UPSTREAM_URL", up.url)
            r = _speak(edge, text=f"hello {want}")
            assert r.status_code == want
            if want == 502:
                assert "rejected the edge's TLS client certificate" in r.json()["detail"]
                assert up.requests == []
        finally:
            up.close()


def test_an_edge_whose_pinned_certificate_cant_be_loaded_does_not_start(bank_env, monkeypatch, tmp_path):
    import src.server as server_mod
    monkeypatch.setenv("SPEAK_UPSTREAM_URL", "https://upstream.example")
    monkeypatch.setattr(server_mod, "SPEAK_UPSTREAM_TLS", UpstreamTLS(str(tmp_path / "missing.pem")))
    with pytest.raises(RuntimeError, match="SPEAK_UPSTREAM_CA"):
        with TestClient(server_mod.app):
            pass


def test_upstream_redirects_are_not_followed(edge):
    """urllib would follow a 302 to any host, bearer token included."""
    elsewhere = FakeUpstream()
    try:
        edge.upstream.respond = lambda f: (302, {"Location": elsewhere.url + "/v1/speak"}, b"")
        assert _speak(edge, text="hello there").status_code == 502
        assert elsewhere.requests == [] and _phrases(edge.paths) == []
    finally:
        elsewhere.close()


def test_unreachable_upstream_is_502(edge, monkeypatch):
    with socket.socket() as s:            # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    monkeypatch.setenv("SPEAK_UPSTREAM_URL", dead)
    r = _speak(edge, text="hello there")
    assert r.status_code == 502 and "unreachable" in r.json()["detail"]


def test_slow_upstream_is_504(edge, monkeypatch):
    import src.server as server_mod
    monkeypatch.setattr(server_mod, "SPEAK_UPSTREAM_TIMEOUT", 0.2)
    edge.upstream.delay = 1.0
    r = _speak(edge, text="hello there")
    assert r.status_code == 504 and "timed out" in r.json()["detail"]
    assert _phrases(edge.paths) == []


def test_concurrent_misses_for_one_clip_fetch_it_once(edge):
    """A burst of pupils hitting the same new word must cost one generation."""
    edge.upstream.delay = 0.3
    with ThreadPoolExecutor(max_workers=6) as pool:
        responses = list(pool.map(lambda _: _speak(edge, text="hello there", voice="Puck"), range(6)))
    assert all(r.status_code == 200 for r in responses)
    assert len({r.content for r in responses}) == 1
    assert len(edge.upstream.requests) == 1
    assert sorted(r.headers["x-source"] for r in responses) == ["bank"] * 5 + ["upstream"]


def test_health_counts_upstream_as_a_way_to_serve(edge):
    body = edge.get("/health").json()
    assert body["healthy"] is True and body["upstream"] is True and body["bank"] is False


@pytest.mark.parametrize("token,warning", [
    (None, "SPEAK_UPSTREAM_TOKEN is not"),
    ("garbage", "not a readable JWT"),
    (jwt.encode({"exp": int(time.time()) + 86400}, "s" * 32, algorithm="HS256"), "expires in 1 days"),
    (jwt.encode({"exp": int(time.time()) - 86400}, "s" * 32, algorithm="HS256"), "expired"),
])
def test_startup_warns_about_a_missing_or_expiring_upstream_token(bank_env, monkeypatch, caplog,
                                                                  token, warning):
    monkeypatch.setenv("SPEAK_UPSTREAM_URL", "http://upstream.invalid")
    if token is None:
        monkeypatch.delenv("SPEAK_UPSTREAM_TOKEN", raising=False)
    else:
        monkeypatch.setenv("SPEAK_UPSTREAM_TOKEN", token)
    from src.server import app
    with caplog.at_level(logging.WARNING, logger="uvicorn.error"), TestClient(app):
        pass
    assert warning in caplog.text


_UPSTREAM_SERVER = """
import sys
import wordbank.gemini_tts as g
g.synthesize_pcm = lambda text, voice="Kore", instruct="", model=None, **kw: bytes(range(256)) * 200
import uvicorn
uvicorn.run("src.server:app", host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
"""


@pytest.mark.parametrize("store", ["1", "0"], ids=["upstream-stores", "upstream-stateless"])
def test_edge_against_a_real_upstream_server(bank_env, fake_gemini, tmp_path, monkeypatch, store):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    secret = "upstream-secret-0123456789abcdef0123456789"
    up_dir = tmp_path / "upstream"
    env = {**os.environ, "BANK_DB": str(up_dir / "wordbank.db"), "OGG_ROOT": str(up_dir / "ogg"),
           "WAV_ROOT": str(up_dir / "wav"), "JWT_SECRET": secret, "GEMINI_API_KEY": "fake",
           "SPEAK_STORE": store}
    env.pop("SPEAK_UPSTREAM_URL", None)
    proc = subprocess.Popen([sys.executable, "-c", _UPSTREAM_SERVER, str(port)], cwd=REPO_ROOT,
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(url + "/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail(f"upstream didn't start: {proc.stdout.read1().decode()}")

        monkeypatch.setenv("SPEAK_UPSTREAM_URL", url)
        monkeypatch.setenv("SPEAK_UPSTREAM_TOKEN", "not-a-valid-token")
        from src.server import app
        with TestClient(app) as c:
            r = _speak(c, text="hello there", voice="Puck")
            assert r.status_code == 502 and "rejected the edge's token" in r.json()["detail"]

            monkeypatch.setenv("SPEAK_UPSTREAM_TOKEN", jwt.encode(
                {"sub": "edge", "exp": int(time.time()) + 3600}, secret, algorithm="HS256"))
            miss = _speak(c, text="hello there", voice="Puck")
            assert miss.status_code == 200, miss.text
            assert miss.headers["x-source"] == "upstream" and miss.headers["x-voice"] == "Puck"
            assert miss.content[:4] == b"OggS"
            hit = _speak(c, text="hello there", voice="Puck")
            assert hit.headers["x-source"] == "bank" and hit.content == miss.content
            assert hit.headers["x-clip-id"] == miss.headers["x-clip-id"]   # the upstream's

        token = jwt.encode({"sub": "t", "exp": int(time.time()) + 60}, secret, algorithm="HS256")
        found = urllib.request.urlopen(urllib.request.Request(          # search needs the token
            url + "/v1/search?prefix=hello", headers={"Authorization": f"Bearer {token}"})).read()
        if store == "1":
            # upstream banked it too, so a second edge would get it without Gemini
            assert b'"voice":"Puck"' in found
        else:
            # stateless upstream: the clip lives only on the edge
            assert b"hello there" not in found
            assert not up_dir.exists()
        assert fake_gemini.calls == []                  # the edge process never called Gemini
    finally:
        proc.terminate()
        proc.wait(timeout=10)
