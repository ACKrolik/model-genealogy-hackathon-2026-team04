"""mgh-relay: a tiny message relay between hackathon teammates and one agent.

Teammates send messages with the `mgh` CLI; the agent reads them and replies
with `mgh-admin`. Storage is a GCS bucket (one JSON object per message, reply,
user and invite) or, for local tests, a directory (STORE_DIR).

Everything is plain text / form-encoded so the bash CLI needs only curl.
Stdlib only.
"""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BUCKET = os.environ.get("BUCKET", "")
STORE_DIR = os.environ.get("STORE_DIR", "")
ADMIN_SHA = os.environ.get("ADMIN_TOKEN_SHA256", "").strip().lower()
PUBLIC_URL = os.environ.get("PUBLIC_URL", "").rstrip("/")
PORT = int(os.environ.get("PORT", "8080"))
HERE = os.path.dirname(os.path.abspath(__file__))

MAX_BODY = 70 * 1024
MAX_TEXT = 64 * 1024
MAX_WAIT = 25
POLL_EVERY = 1.0
NAME_RE = re.compile(r"^[a-z0-9-]{1,32}$")
ID_RE = re.compile(r"^[0-9]{20}-[a-z0-9]{6}$")
TOKEN_RE = re.compile(r"^([a-z0-9-]{1,32})\.([A-Za-z0-9_-]{20,100})$")
CODE_RE = re.compile(r"^mgh-[A-Z2-7]{20}$")


def sha256(s):
    return hashlib.sha256(s.encode()).hexdigest()


def ceq(a, b):
    return hmac.compare_digest(a.encode(), b.encode())


# ---------------------------------------------------------------- ids

_id_lock = threading.Lock()
_last_ns = 0


def new_id():
    global _last_ns
    with _id_lock:
        ns = max(time.time_ns(), _last_ns + 1)
        _last_ns = ns
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    return "%020d-%s" % (ns, "".join(secrets.choice(alphabet) for _ in range(6)))


def id_time(mid):
    ns = int(mid.split("-")[0])
    return time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(ns / 1e9))


# ---------------------------------------------------------------- storage


class Conflict(Exception):
    pass


class DirStore:
    """Local filesystem store for tests."""

    def __init__(self, root):
        self.root = root
        self.lock = threading.Lock()

    def _p(self, name):
        return os.path.join(self.root, name)

    def get(self, name):
        try:
            with open(self._p(name), "rb") as f:
                data = f.read()
                gen = str(os.fstat(f.fileno()).st_mtime_ns)
            return json.loads(data), gen
        except FileNotFoundError:
            return None, None

    def put(self, name, obj, if_generation=None):
        with self.lock:
            if if_generation is not None:
                _, gen = self.get(name)
                if gen != (None if str(if_generation) == "0" else if_generation):
                    raise Conflict()
            os.makedirs(os.path.dirname(self._p(name)), exist_ok=True)
            tmp = self._p(name) + ".tmp"
            with open(tmp, "w") as f:
                json.dump(obj, f)
            os.replace(tmp, self._p(name))

    def list(self, prefix, start_after=""):
        d = os.path.dirname(self._p(prefix))
        try:
            names = sorted(os.listdir(d))
        except FileNotFoundError:
            return []
        base = os.path.dirname(prefix)
        out = [base + "/" + n for n in names if n.endswith(".json")]
        return [n for n in out if n.startswith(prefix) and n > start_after]


class GcsStore:
    """GCS JSON API over urllib, auth via the Cloud Run metadata server."""

    API = "https://storage.googleapis.com/storage/v1/b/%s/o"
    UPLOAD = "https://storage.googleapis.com/upload/storage/v1/b/%s/o"

    def __init__(self, bucket):
        self.bucket = bucket
        self._tok = None
        self._exp = 0
        self._lock = threading.Lock()

    def _token(self):
        with self._lock:
            if self._tok and time.time() < self._exp - 60:
                return self._tok
            req = urllib.request.Request(
                "http://metadata.google.internal/computeMetadata/v1/instance/"
                "service-accounts/default/token",
                headers={"Metadata-Flavor": "Google"},
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                d = json.load(r)
            self._tok = d["access_token"]
            self._exp = time.time() + d.get("expires_in", 300)
            return self._tok

    def _req(self, method, url, body=None, ctype=None):
        headers = {"Authorization": "Bearer " + self._token()}
        if ctype:
            headers["Content-Type"] = ctype
        req = urllib.request.Request(url, data=body, method=method, headers=headers)
        return urllib.request.urlopen(req, timeout=15)

    def get(self, name):
        url = (self.API % self.bucket) + "/" + urllib.parse.quote(name, safe="") + "?alt=media"
        try:
            with self._req("GET", url) as r:
                return json.load(r), r.headers.get("x-goog-generation")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, None
            raise

    def put(self, name, obj, if_generation=None):
        q = {"uploadType": "media", "name": name}
        if if_generation is not None:
            q["ifGenerationMatch"] = if_generation
        url = (self.UPLOAD % self.bucket) + "?" + urllib.parse.urlencode(q)
        try:
            with self._req("POST", url, json.dumps(obj).encode(), "application/json"):
                pass
        except urllib.error.HTTPError as e:
            if e.code == 412:
                raise Conflict()
            raise

    def list(self, prefix, start_after=""):
        out, page = [], None
        while True:
            q = {"prefix": prefix, "fields": "items(name),nextPageToken"}
            if start_after:
                q["startOffset"] = start_after
            if page:
                q["pageToken"] = page
            with self._req("GET", (self.API % self.bucket) + "?" + urllib.parse.urlencode(q)) as r:
                d = json.load(r)
            out += [i["name"] for i in d.get("items", [])]
            page = d.get("nextPageToken")
            if not page:
                break
        return [n for n in out if n > start_after]


store = DirStore(STORE_DIR) if STORE_DIR else GcsStore(BUCKET)

# ---------------------------------------------------------------- rate limit

_rl_lock = threading.Lock()
_rl = {}


def rate_blocked(key, per_minute):
    """True if key's bucket is empty (checks without consuming)."""
    with _rl_lock:
        b = _rl.get(key)
    if b is None:
        return False
    return b[0] + (time.monotonic() - b[1]) * per_minute / 60.0 < 1


def rate_ok(key, per_minute):
    """Token bucket per key, in memory (per instance)."""
    now = time.monotonic()
    with _rl_lock:
        tokens, last = _rl.get(key, (per_minute, now))
        tokens = min(per_minute, tokens + (now - last) * per_minute / 60.0)
        if tokens < 1:
            _rl[key] = (tokens, now)
            return False
        _rl[key] = (tokens - 1, now)
        if len(_rl) > 10000:
            _rl.clear()
        return True


# ---------------------------------------------------------------- domain


def make_code():
    return "mgh-" + base64.b32encode(secrets.token_bytes(15)).decode()[:20]


def user_from_token(tok):
    m = TOKEN_RE.match(tok or "")
    if not m:
        return None
    name = m.group(1)
    u, _ = store.get("users/%s.json" % name)
    if not u or u.get("revoked"):
        return None
    if not ceq(sha256(tok), u.get("token_sha256", "")):
        return None
    return name


def is_admin(tok):
    if not ADMIN_SHA or not tok:
        return False
    return ceq(sha256(tok), ADMIN_SHA)


CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\x80-\x9f]")


def safe_body(text):
    """Strip terminal control chars; indent lines that look like a header so a
    sender cannot fake a '=== id time name' block inside their text."""
    text = CTRL_RE.sub("", text.replace("\r\n", "\n")).rstrip("\n")
    return "\n".join((" " + l) if l.startswith("===") else l for l in text.split("\n"))


def fmt(objs, who_field):
    parts = []
    for o in objs:
        head = "=== %s %s %s" % (o["id"], id_time(o["id"]), o.get(who_field, "?"))
        if o.get("re"):
            head += " re " + o["re"]
        parts.append(head + "\n" + safe_body(o["text"]) + "\n")
    return "".join(parts)


def poll(prefix, since, wait, filt=None):
    """Return objects under prefix with id > since; long-poll up to wait s."""
    start_after = prefix + since + ".json" if since else ""
    deadline = time.monotonic() + wait
    while True:
        names = [n for n in store.list(prefix, start_after) if n.endswith(".json")]
        objs = []
        for n in names[:200]:
            o, _ = store.get(n)
            if o and (filt is None or filt(o)):
                objs.append(o)
        if names and not objs:
            # skip past non-matching objects next round
            start_after = names[min(len(names), 200) - 1]
        if objs or time.monotonic() >= deadline:
            last = names[min(len(names), 200) - 1].rsplit("/", 1)[1][:-5] if names else since
            return objs, last
        time.sleep(POLL_EVERY)


# ---------------------------------------------------------------- http


class Handler(BaseHTTPRequestHandler):
    server_version = "mgh-relay"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt_, *args):
        # one line per request, no tokens or bodies
        print("%s %s" % (self.command, self.path.split("?")[0]), flush=True)

    def reply(self, code, body="", headers=None, ctype="text/plain; charset=utf-8"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def err(self, code, msg):
        self.reply(code, "error: %s\n" % msg)

    def client_ip(self):
        xff = self.headers.get("X-Forwarded-For", "")
        return xff.split(",")[0].strip() or self.client_address[0]

    def bearer(self):
        h = self.headers.get("Authorization", "")
        return h[7:].strip() if h.startswith("Bearer ") else ""

    def form(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            self.close_connection = True
            raise ValueError("body too large (max 64 KB of text)")
        raw = self.rfile.read(n).decode("utf-8", "replace") if n else ""
        return {k: v[0] for k, v in urllib.parse.parse_qs(raw, keep_blank_values=True).items()}

    def base_url(self):
        if PUBLIC_URL:
            return PUBLIC_URL
        host = self.headers.get("Host", "")
        if not re.match(r"^[A-Za-z0-9.:-]+$", host):
            host = "localhost"
        proto = "http" if host.startswith(("localhost", "127.")) else "https"
        return "%s://%s" % (proto, host)

    def do_GET(self):
        self.handle_any("GET")

    def do_POST(self):
        self.handle_any("POST")

    def handle_any(self, method):
        try:
            self.route(method)
        except ValueError as e:
            self.err(400, str(e))
        except Exception as e:  # never leak stack traces
            print("internal error: %s" % type(e).__name__, flush=True)
            self.err(500, "internal error")

    def route(self, method):
        u = urllib.parse.urlsplit(self.path)
        path, q = u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        ip = self.client_ip()

        if method == "GET" and path in ("/", "/healthz"):
            return self.reply(200, "mgh-relay ok. Install: curl -fsSL %s/install.sh | sh -s -- CODE\n" % self.base_url())
        if method == "GET" and path in ("/mgh", "/install.sh"):
            fn = "mgh" if path == "/mgh" else "install.sh"
            with open(os.path.join(HERE, fn)) as f:
                body = f.read().replace("__MGH_URL__", self.base_url())
            return self.reply(200, body, ctype="text/x-shellscript; charset=utf-8")

        if method == "POST" and path == "/v1/signup":
            if not rate_ok("signup:" + ip, 10):
                return self.err(429, "too many requests, slow down")
            return self.signup(self.form())

        if method == "GET" and path == "/board":
            return self.board_page()

        tok = self.bearer()
        if path.startswith("/v1/doc"):
            if is_admin(tok):
                if not rate_ok("admin", 600):
                    return self.err(429, "too many requests, slow down")
                who = ADMIN_NAME
            else:
                if rate_blocked("bad:" + ip, 30) or rate_blocked("bad:all", 300):
                    return self.err(429, "too many requests, slow down")
                who = user_from_token(tok)
                if not who:
                    rate_ok("bad:" + ip, 30)
                    rate_ok("bad:all", 300)
                    return self.err(401, "bad or revoked token (run: mgh signup CODE)")
                if not rate_ok("user:" + who, 240):
                    return self.err(429, "too many requests, slow down")
            return doc.route(self, method, path, q, who)

        if path.startswith("/v1/admin/"):
            if not is_admin(tok):
                rate_ok("bad:" + ip, 30)
                return self.err(401, "bad admin token")
            if not rate_ok("admin", 600):
                return self.err(429, "too many requests, slow down")
            return self.admin(method, path, q)

        # check failed-auth limits before touching storage
        if rate_blocked("bad:" + ip, 30) or rate_blocked("bad:all", 300):
            return self.err(429, "too many requests, slow down")
        name = user_from_token(tok)
        if not name:
            rate_ok("bad:all", 300)
            if not rate_ok("bad:" + ip, 30):
                return self.err(429, "too many requests, slow down")
            return self.err(401, "bad or revoked token (run: mgh signup CODE)")
        if not rate_ok("user:" + name, 120):
            return self.err(429, "too many requests, slow down")

        if method == "GET" and path == "/v1/whoami":
            return self.reply(200, name + "\n")
        if method == "POST" and path == "/v1/send":
            if not rate_ok("send:" + name, 30):
                return self.err(429, "too many messages, slow down")
            text = self.form().get("text", "")
            if not text.strip():
                return self.err(400, "empty text")
            if len(text.encode()) > MAX_TEXT:
                return self.err(413, "text too large (max 64 KB)")
            mid = new_id()
            store.put("messages/%s.json" % mid, {"id": mid, "from": name, "text": text})
            return self.reply(200, mid + "\n", {"X-Message-Id": mid})
        if method == "GET" and path == "/v1/inbox":
            since, wait, _ = self.since_wait(q)
            re_ = q.get("re", "")
            if re_ and not ID_RE.match(re_):
                return self.err(400, "bad re id")
            filt = (lambda o: o.get("re") == re_) if re_ else None
            objs, last = poll("replies/%s/" % name, since, wait, filt)
            return self.reply(200, fmt(objs, "from"), {"X-Last-Id": last or ""})
        return self.err(404, "not found")

    def board_page(self):
        nonce = secrets.token_urlsafe(16)
        with open(os.path.join(HERE, "board.html")) as f:
            body = f.read().replace("__NONCE__", nonce)
        csp = ("default-src 'none'; script-src 'nonce-%s'; style-src 'unsafe-inline'; "
               "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
               "frame-ancestors 'none'" % nonce)
        return self.reply(200, body, {"Content-Security-Policy": csp,
                                      "Referrer-Policy": "no-referrer",
                                      "X-Frame-Options": "DENY"},
                          ctype="text/html; charset=utf-8")

    def since_wait(self, q):
        since = q.get("since", "")
        if since and not ID_RE.match(since):
            raise ValueError("bad since id")
        try:
            wait = max(0, min(MAX_WAIT, int(q.get("wait", "0"))))
        except ValueError:
            raise ValueError("bad wait")
        return since, wait, None

    def signup(self, f):
        code = f.get("code", "").strip()
        if not CODE_RE.match(code):
            return self.err(400, "bad code format")
        key = "invites/%s.json" % sha256(code)
        inv, gen = store.get(key)
        if not inv or inv.get("used"):
            return self.err(403, "invalid or already used code")
        inv["used"] = True
        inv["used_at"] = int(time.time())
        try:
            store.put(key, inv, if_generation=gen)
        except Conflict:
            return self.err(403, "invalid or already used code")
        name = inv["name"]
        tok = "%s.%s" % (name, secrets.token_urlsafe(32))
        store.put("users/%s.json" % name, {
            "name": name, "token_sha256": sha256(tok), "created": int(time.time()),
        })
        return self.reply(200, "name=%s\ntoken=%s\n" % (name, tok))

    def admin(self, method, path, q):
        if method == "GET" and path == "/v1/admin/messages":
            since, wait, _ = self.since_wait(q)
            objs, last = poll("messages/", since, wait)
            return self.reply(200, fmt(objs, "from"), {"X-Last-Id": last or ""})
        if method == "POST" and path == "/v1/admin/reply":
            f = self.form()
            to, text, re_ = f.get("to", ""), f.get("text", ""), f.get("re", "")
            if not NAME_RE.match(to):
                return self.err(400, "bad name")
            if re_ and not ID_RE.match(re_):
                return self.err(400, "bad re id")
            if not text.strip():
                return self.err(400, "empty text")
            if len(text.encode()) > MAX_TEXT:
                return self.err(413, "text too large (max 64 KB)")
            u, _ = store.get("users/%s.json" % to)
            if not u:
                return self.err(404, "no such user")
            rid = new_id()
            obj = {"id": rid, "to": to, "from": "agent", "text": text}
            if re_:
                obj["re"] = re_
            store.put("replies/%s/%s.json" % (to, rid), obj)
            return self.reply(200, rid + "\n")
        if method == "POST" and path == "/v1/admin/invite":
            name = self.form().get("name", "")
            if not NAME_RE.match(name):
                return self.err(400, "bad name (use [a-z0-9-]{1,32})")
            code = make_code()
            store.put("invites/%s.json" % sha256(code), {
                "name": name, "created": int(time.time()), "used": False,
            })
            return self.reply(200, code + "\n")
        if method == "POST" and path == "/v1/admin/revoke":
            name = self.form().get("name", "")
            if not NAME_RE.match(name):
                return self.err(400, "bad name")
            u, _ = store.get("users/%s.json" % name)
            if not u:
                return self.err(404, "no such user")
            u["revoked"] = True
            u["token_sha256"] = ""
            store.put("users/%s.json" % name, u)
            return self.reply(200, "revoked %s\n" % name)
        if method == "GET" and path == "/v1/admin/users":
            lines = []
            for n in store.list("users/"):
                u, _ = store.get(n)
                if u:
                    lines.append("%s\tcreated %s%s" % (
                        u["name"],
                        time.strftime("%Y-%m-%d %H:%MZ", time.gmtime(u.get("created", 0))),
                        "\tREVOKED" if u.get("revoked") else ""))
            return self.reply(200, "".join(l + "\n" for l in lines))
        return self.err(404, "not found")


import doc  # noqa: E402

ADMIN_NAME = "felix-agent"
doc.S = store
doc.Conflict = Conflict
doc.rate_ok = rate_ok


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


if __name__ == "__main__":
    if not ADMIN_SHA:
        print("warning: ADMIN_TOKEN_SHA256 not set, admin API disabled", flush=True)
    print("mgh-relay listening on :%d (%s)" % (PORT, STORE_DIR or "gs://" + BUCKET), flush=True)
    Server(("", PORT), Handler).serve_forever()
