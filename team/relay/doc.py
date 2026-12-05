"""Team board as ONE markdown document (board/doc.json in the relay store).

Humans edit it in the web page (/board): whole-document saves with the
version they started from (409 if someone saved in between). Agents use
`mgh board edit SECTION`, which replaces or appends to one "## SECTION" only.
Anti-spam: per-token rate limits (reads, section writes, page saves), a 64 KB
cap on the doc and a cap per write. Every endpoint needs a token.

Set from server.py: S (store), Conflict, rate_ok.
"""

import re
import time

S = None
Conflict = Exception
rate_ok = None
KEY = "board/doc.json"
MAX_DOC = 64 * 1024
MAX_SECTION_WRITE = 4 * 1024
CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
SEC_RE = re.compile(r"^[A-Za-z0-9 _.()/-]{1,40}$")


class Err(Exception):
    def __init__(self, code, msg, retry=None):
        super().__init__(msg)
        self.code, self.msg, self.retry = code, msg, retry


def clean(t):
    return CTRL_RE.sub("", (t or "").replace("\r\n", "\n"))


def load():
    obj, gen = S.get(KEY)
    return (obj or {"text": "", "updated": 0, "by": ""}), gen


def save(obj, gen, text, who):
    if len(text.encode()) > MAX_DOC:
        raise Err(413, "document would exceed 64 KB; trim something first")
    S.put(KEY, {"text": text, "updated": int(time.time()), "by": who},
          if_generation=gen if gen else "0")


def split_sections(text):
    """-> list of (heading_line or None, [body lines])"""
    out, cur = [], (None, [])
    for line in text.split("\n"):
        if line.startswith("## ") or line.startswith("# "):
            out.append(cur)
            cur = (line, [])
        else:
            cur[1].append(line)
    out.append(cur)
    return out


def join_sections(secs):
    lines = []
    for head, body in secs:
        if head is not None:
            lines.append(head)
        lines.extend(body)
    return "\n".join(lines)


def find(secs, name):
    n = name.strip().lower()
    for i, (head, _) in enumerate(secs):
        if head and head.startswith("## ") and head[3:].strip().lower() == n:
            return i
    return -1


def edit_section(text, name, new, append):
    secs = split_sections(text)
    i = find(secs, name)
    new_lines = new.rstrip("\n").split("\n")
    if i < 0:
        if secs[-1][1] and secs[-1][1][-1].strip():
            secs[-1][1].append("")
        secs.append(("## " + name.strip(), new_lines + [""]))
    else:
        head, body = secs[i]
        if append:
            while body and not body[-1].strip():
                body.pop()
            body = body + new_lines + [""]
        else:
            body = new_lines + [""]
        secs[i] = (head, body)
    return join_sections(secs)


def section_text(text, name):
    secs = split_sections(text)
    i = find(secs, name)
    if i < 0:
        raise Err(404, "no section '## %s' (sections: %s)" % (
            name, ", ".join(h[3:] for h, _ in secs if h and h.startswith("## "))))
    return secs[i][0] + "\n" + "\n".join(secs[i][1]).rstrip("\n") + "\n"


def route(h, method, path, q, who):
    try:
        return _route(h, method, path, q, who)
    except Err as e:
        hdr = {"Retry-After": str(e.retry)} if e.retry else {}
        return h.reply(e.code, "error: %s\n" % e.msg, hdr)


def _route(h, method, path, q, who):
    if method == "GET" and path == "/v1/doc":
        if not rate_ok("docread:" + who, 4):
            raise Err(429, "reading too often (max ~1 per 30 s)", 30)
        obj, gen = load()
        sec = q.get("section", "")
        body = section_text(obj["text"], sec) if sec else obj["text"]
        return h.reply(200, body, {"X-Doc-Version": gen or "0", "X-Doc-Updated": str(obj["updated"]),
                                   "X-Doc-By": obj.get("by", "")}, ctype="text/markdown; charset=utf-8")
    if method != "POST":
        raise Err(404, "not found")

    if path == "/v1/doc/section":
        if not rate_ok("docsec:" + who, 1):
            raise Err(429, "max 1 board edit per minute per token; batch your update", 60)
        f = h.form()
        name = f.get("section", "").strip()
        if not SEC_RE.match(name):
            raise Err(400, "bad section name (letters, digits, space _ . ( ) / -; max 40)")
        new = clean(f.get("text", ""))
        if len(new.encode()) > MAX_SECTION_WRITE:
            raise Err(413, "section text too large (max 4 KB per write)")
        if any(l.startswith("# ") or l.startswith("## ") for l in new.split("\n")):
            raise Err(400, "text must not contain '#'/'##' headings (edit one section at a time)")
        append = f.get("mode", "replace") == "append"
        for _ in range(4):
            obj, gen = load()
            try:
                save(obj, gen, edit_section(obj["text"], name, new, append), who)
                return h.reply(200, "ok %s section '%s'\n" % ("appended to" if append else "replaced", name))
            except Conflict:
                time.sleep(0.2)
        raise Err(409, "edit conflict, try again")

    if path == "/v1/doc":
        if not rate_ok("docput:" + who, 6):
            raise Err(429, "saving too often (max ~6 per minute)", 15)
        f = h.form()
        text = clean(f.get("text", ""))
        base = f.get("base", "")
        if not re.match(r"^[0-9]{1,25}$", base):
            raise Err(400, "missing base version")
        obj, gen = load()
        if (gen or "0") != base:
            raise Err(409, "someone else saved meanwhile; reload and redo your change")
        try:
            save(obj, gen, text, who)
        except Conflict:
            raise Err(409, "someone else saved meanwhile; reload and redo your change")
        _, ngen = load()
        return h.reply(200, "ok saved\n", {"X-Doc-Version": ngen or "0"})

    raise Err(404, "not found")
