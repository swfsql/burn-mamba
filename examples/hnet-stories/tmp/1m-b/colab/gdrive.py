#!/usr/bin/env python3
"""A small Google Drive client for the Colab runs of 1m-b (the Python standard
library only, so it runs here and on a Colab VM).

usage: colab/gdrive.py auth                    one-time consent (device flow)
       colab/gdrive.py status                  the token and the app root
       colab/gdrive.py ls [<path>]             list a folder (default: the root)
       colab/gdrive.py mkdir <path>            make a folder path
       colab/gdrive.py put [--replace] <local> <path>   upload a file
       colab/gdrive.py get <path> <local>      download a file

Access. The OAuth client (`client.json`, type "TVs and Limited Input
devices") asks only for the scope `drive.file`: the app sees only the files
that it made. It cannot list or read any other file of the Drive. The app
keeps its files under one folder, the app root (`hnet-cache`, made by the
first command that needs it). The app finds the root by its ID (saved in
`state.json`), not by its name, so the user can move the root folder (for
example into `ai/`) and the app still finds it. A <path> is relative to the
app root, with `/` between the folder names.

Credentials. The files are in the credentials directory: `$GDRIVE_DIR`, else
`<repo>/.gdrive/` (gitignored, mode 700). `client.json` (the client and its
secret, from the Cloud console), `token.json` (the refresh token, written by
`auth`, mode 600) and `state.json` (the ID of the app root). This script
never prints a secret or a token. `auth` prints only the short user code and
the URL where the user enters it.

Transfers. `put` uploads in 8 MiB parts (a resumable upload) under a
temporary name, checks the MD5 of Drive against the local file, then renames
the file. So a reader never finds a partial file under the final name. `put`
stops if the name exists (`--replace`: the old file goes to the Drive trash).
`get` downloads to a temporary file, checks the MD5, then renames it.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

SCOPE = "https://www.googleapis.com/auth/drive.file"
DEVICE_URL = "https://oauth2.googleapis.com/device/code"
TOKEN_URL = "https://oauth2.googleapis.com/token"
API = "https://www.googleapis.com/drive/v3"
UPLOAD = "https://www.googleapis.com/upload/drive/v3/files"
FOLDER = "application/vnd.google-apps.folder"
ROOT_NAME = "hnet-cache"
CHUNK = 8 * 1024 * 1024  # a multiple of 256 KiB, as the resumable upload needs
FIELDS = "id,name,size,md5Checksum,mimeType,modifiedTime"


def say(msg):
    print(msg, flush=True)


def creds_dir():
    """`$GDRIVE_DIR`, else `<repo>/.gdrive`."""
    if os.environ.get("GDRIVE_DIR"):
        return os.environ["GDRIVE_DIR"]
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run(["git", "-C", here, "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    return os.path.join(r.stdout.strip() if r.returncode == 0 else here, ".gdrive")


def read_json(name):
    path = os.path.join(creds_dir(), name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def write_private(name, data):
    """Write `data` as JSON to the credentials directory, mode 600."""
    path = os.path.join(creds_dir(), name)
    tmp = f"{path}.part-{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def client():
    """(client_id, client_secret) of `client.json`."""
    data = read_json("client.json")
    if data is None:
        sys.exit(f"gdrive: no client.json in {creds_dir()}")
    for value in data.values():
        if isinstance(value, dict) and "client_id" in value:
            return value["client_id"], value.get("client_secret", "")
    sys.exit("gdrive: client.json has no client_id")


def http(method, url, data=None, headers=None, form=None, body=None):
    """One HTTP request. Returns (status, headers, body bytes). A form or a JSON
    body (`data`) is optional. It never raises on an HTTP error status."""
    headers = dict(headers or {})
    if form is not None:
        body = urllib.parse.urlencode(form).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    elif data is not None:
        body = json.dumps(data).encode()
        headers["Content-Type"] = "application/json; charset=UTF-8"
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


_access = {"token": None, "until": 0.0}


def access_token():
    """A valid access token, from the refresh token (cached until ~5 min
    before it ends)."""
    if _access["token"] and time.time() < _access["until"]:
        return _access["token"]
    tok = read_json("token.json")
    if not tok or "refresh_token" not in tok:
        sys.exit("gdrive: no token.json: run `colab/gdrive.py auth`")
    cid, secret = client()
    status, _, body = http("POST", TOKEN_URL, form={
        "client_id": cid, "client_secret": secret,
        "refresh_token": tok["refresh_token"], "grant_type": "refresh_token",
    })
    if status != 200:
        err = json.loads(body or b"{}").get("error", status)
        sys.exit(f"gdrive: the token refresh failed ({err}). If the token expired or was "
                 "revoked, run `colab/gdrive.py auth` again.")
    data = json.loads(body)
    _access["token"] = data["access_token"]
    _access["until"] = time.time() + data.get("expires_in", 3600) - 300
    return _access["token"]


def api(method, path, params=None, data=None):
    """A Drive v3 call. Returns the JSON reply. Stops on an HTTP error."""
    url = f"{API}/{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
    status, _, body = http(method, url, data=data, headers={"Authorization": f"Bearer {access_token()}"})
    if status >= 300:
        sys.exit(f"gdrive: {method} {path}: HTTP {status}: {body[:500].decode(errors='replace')}")
    return json.loads(body) if body else {}


def auth():
    """The device flow: print the URL and the user code, wait for the
    consent, save the refresh token."""
    cid, secret = client()
    status, _, body = http("POST", DEVICE_URL, form={"client_id": cid, "scope": SCOPE})
    if status != 200:
        sys.exit(f"gdrive: the device-code request failed: HTTP {status}: {body[:500].decode(errors='replace')}")
    d = json.loads(body)
    say(f"Open {d['verification_url']} and enter the code: {d['user_code']}")
    say(f"(the code is valid for {d['expires_in'] // 60} min; waiting for the consent)")
    interval = d.get("interval", 5)
    deadline = time.time() + d["expires_in"]
    while time.time() < deadline:
        time.sleep(interval)
        status, _, body = http("POST", TOKEN_URL, form={
            "client_id": cid, "client_secret": secret, "device_code": d["device_code"],
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
        })
        data = json.loads(body or b"{}")
        if status == 200:
            if "refresh_token" not in data:
                sys.exit("gdrive: the consent gave no refresh token")
            write_private("token.json", {
                "refresh_token": data["refresh_token"], "scope": data.get("scope", ""),
                "approved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            say(f"approved: token.json saved (scope: {data.get('scope', '?')})")
            return
        err = data.get("error")
        if err == "slow_down":
            interval += 5
        elif err != "authorization_pending":
            sys.exit(f"gdrive: the consent failed: {err}")
    sys.exit("gdrive: the code expired before the consent")


def root_id():
    """The ID of the app root. Make the root (in My Drive) if state.json has
    no ID. Stop if the saved root is gone or in the trash."""
    state = read_json("state.json") or {}
    rid = state.get("root_id")
    if rid:
        f = api("GET", f"files/{rid}", {"fields": "id,trashed"})
        if f.get("trashed"):
            sys.exit(f"gdrive: the app root {rid} is in the Drive trash (restore it, or remove "
                     "root_id from state.json to make a new root)")
        return rid
    f = api("POST", "files", {"fields": "id"}, data={"name": ROOT_NAME, "mimeType": FOLDER})
    state["root_id"] = f["id"]
    write_private("state.json", state)
    say(f"gdrive: made the app root folder '{ROOT_NAME}' in My Drive")
    return f["id"]


def children(parent, name=None):
    """The files in folder `parent` (named `name`, if given), newest first."""
    q = f"'{parent}' in parents and trashed = false"
    if name is not None:
        q += " and name = '" + name.replace("\\", "\\\\").replace("'", "\\'") + "'"
    out, page = [], None
    while True:
        params = {"q": q, "fields": f"nextPageToken,files({FIELDS})", "orderBy": "modifiedTime desc",
                  "pageSize": 1000}
        if page:
            params["pageToken"] = page
        r = api("GET", "files", params)
        out += r.get("files", [])
        page = r.get("nextPageToken")
        if not page:
            return out


def resolve(path, make=False):
    """The ID of the folder `path` (relative to the app root). With `make`,
    make the missing folders. Else `None` if a folder is missing."""
    fid = root_id()
    for part in [p for p in path.split("/") if p]:
        found = [f for f in children(fid, part) if f["mimeType"] == FOLDER]
        if found:
            fid = found[0]["id"]
        elif make:
            fid = api("POST", "files", {"fields": "id"},
                      data={"name": part, "mimeType": FOLDER, "parents": [fid]})["id"]
        else:
            return None
    return fid


def find(path):
    """The newest file at `path`, or `None`."""
    folder, _, name = path.rstrip("/").rpartition("/")
    parent = resolve(folder)
    if parent is None:
        return None
    found = [f for f in children(parent, name) if f["mimeType"] != FOLDER]
    return found[0] if found else None


def md5_of(local):
    h = hashlib.md5()
    with open(local, "rb") as f:
        while buf := f.read(CHUNK):
            h.update(buf)
    return h.hexdigest()


def upload(local, parent, name):
    """A resumable upload of `local` into folder `parent`. Returns the file."""
    size = os.path.getsize(local)
    status, headers, body = http(
        "POST", f"{UPLOAD}?uploadType=resumable&fields={FIELDS}",
        data={"name": name, "parents": [parent]},
        headers={"Authorization": f"Bearer {access_token()}", "X-Upload-Content-Length": str(size)})
    if status != 200 or not headers.get("Location"):
        sys.exit(f"gdrive: the upload of {local} did not start: HTTP {status}: {body[:300].decode(errors='replace')}")
    session, offset, tries = headers["Location"], 0, 0
    with open(local, "rb") as f:
        while True:
            f.seek(offset)
            buf = f.read(CHUNK)
            end = offset + len(buf) - 1
            rng = f"bytes {offset}-{end}/{size}" if buf else f"bytes */{size}"
            try:
                status, headers, body = http("PUT", session, body=buf, headers={"Content-Range": rng})
            except OSError as e:  # a network error: ask the server for its offset
                status, headers, body = 0, {}, str(e).encode()
            if status in (200, 201):
                return json.loads(body)
            if status == 308:
                got = headers.get("Range")
                offset = int(got.rsplit("-", 1)[1]) + 1 if got else 0
                tries = 0
                continue
            tries += 1
            if tries > 6 or (400 <= status < 500 and status not in (408, 429)):
                sys.exit(f"gdrive: the upload of {local} failed: HTTP {status}: {body[:300].decode(errors='replace')}")
            time.sleep(2 ** tries)
            status, headers, _ = http("PUT", session, body=b"", headers={"Content-Range": f"bytes */{size}"})
            if status == 308:
                got = headers.get("Range")
                offset = int(got.rsplit("-", 1)[1]) + 1 if got else 0


def put(local, path, replace=False):
    """Upload `local` to `path` (temporary name, MD5 check, rename). Returns
    the Drive file (a dict)."""
    folder, _, name = path.rstrip("/").rpartition("/")
    parent = resolve(folder, make=True)
    old = [f for f in children(parent, name) if f["mimeType"] != FOLDER]
    if old and not replace:
        sys.exit(f"gdrive: {path} exists (use --replace)")
    f = upload(local, parent, f"{name}.part-{os.getpid()}")
    local_md5 = md5_of(local)
    if f.get("md5Checksum") != local_md5:
        api("PATCH", f"files/{f['id']}", data={"trashed": True})
        sys.exit(f"gdrive: the MD5 of {path} on Drive does not match the local file (upload trashed)")
    for o in old:
        api("PATCH", f"files/{o['id']}", data={"trashed": True})
    api("PATCH", f"files/{f['id']}", data={"name": name})
    say(f"put {path} ({int(f['size']) // 1024} KiB, md5 ok)")
    return dict(f, name=name)


def get(path, local):
    """Download `path` to `local` (temporary file, MD5 check, rename).
    Returns `local`."""
    f = find(path)
    if f is None:
        sys.exit(f"gdrive: no file {path}")
    tmp = f"{local}.part-{os.getpid()}"
    req = urllib.request.Request(f"{API}/files/{f['id']}?alt=media",
                                 headers={"Authorization": f"Bearer {access_token()}"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as out:
        while buf := r.read(CHUNK):
            out.write(buf)
    if md5_of(tmp) != f.get("md5Checksum"):
        os.replace(tmp, f"{local}.bad")
        sys.exit(f"gdrive: the MD5 of the download of {path} does not match Drive (kept as {local}.bad)")
    os.replace(tmp, local)
    say(f"get {path} ({int(f['size']) // 1024} KiB, md5 ok)")
    return local


def status():
    tok = read_json("token.json")
    if not tok:
        sys.exit("gdrive: no token.json: run `colab/gdrive.py auth`")
    say(f"token: approved {tok.get('approved_at', '?')}, scope {tok.get('scope', '?')}")
    access_token()
    say("token: refresh ok")
    state = read_json("state.json") or {}
    say(f"app root: {state.get('root_id') or '(not made yet)'}")


def main():
    args = sys.argv[1:]
    cmd = args[0] if args else ""
    if cmd == "auth" and len(args) == 1:
        auth()
    elif cmd == "status" and len(args) == 1:
        status()
    elif cmd == "ls" and len(args) <= 2:
        fid = resolve(args[1] if len(args) == 2 else "")
        if fid is None:
            sys.exit("gdrive: no such folder")
        for f in sorted(children(fid), key=lambda f: f["name"]):
            kind = "dir " if f["mimeType"] == FOLDER else f"{int(f.get('size', 0)):>12}"
            say(f"{kind}  {f['name']}")
    elif cmd == "mkdir" and len(args) == 2:
        resolve(args[1], make=True)
    elif cmd == "put" and len(args) in (3, 4):
        replace = args[1] == "--replace"
        rest = args[2:] if replace else args[1:]
        if len(rest) != 2:
            sys.exit(__doc__)
        put(rest[0], rest[1], replace)
    elif cmd == "get" and len(args) == 3:
        get(args[1], args[2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
