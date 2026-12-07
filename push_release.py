import base64
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
OWNER, NAME = "2652208076", "pointbridge"
API = f"https://api.github.com/repos/{OWNER}/{NAME}"


def token():
    txt = Path(os.environ["TEMP"]) / "cred.txt"
    for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "password=" in line:
            return line.split("password=")[1].strip()
    raise SystemExit("no token")


TOK = token()


def call(method, url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {TOK}")
    req.add_header("Accept", "application/vnd.github+json")
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:400])
        raise


GIT = r"C:\Users\zhangliang\AppData\Local\Programs\PortableGit-2.56.1\cmd\git.exe"
diff = subprocess.run([GIT, "diff", "--name-only", "5ec232e"], cwd=REPO,
                      capture_output=True, text=True, check=True).stdout.split()
untracked = subprocess.run([GIT, "ls-files", "--others", "--exclude-standard"], cwd=REPO,
                           capture_output=True, text=True, check=True).stdout.split()
files = sorted(set(diff) | set(untracked))
print("files:", files)

ref = call("GET", f"{API}/git/ref/heads/main")
parent = ref["object"]["sha"]
base_tree = call("GET", f"{API}/git/commits/{parent}")["tree"]["sha"]
print("remote head", parent[:8])

tree = []
for f in files:
    raw = (REPO / f).read_bytes()
    if f.endswith((".py", ".md", ".toml", ".txt", ".yml", ".yaml", ".json", ".cfg")):
        raw = raw.replace(b"\r\n", b"\n")
    blob = call("POST", f"{API}/git/blobs",
                {"content": base64.b64encode(raw).decode(), "encoding": "base64"})
    tree.append({"path": f, "mode": "100644", "type": "blob", "sha": blob["sha"]})
    print(" blob", f, len(raw))

new_tree = call("POST", f"{API}/git/trees", {"base_tree": base_tree, "tree": tree})
msg = "v0.15.0: import an external Bundler reconstruction - per-frame K, spatial partners, real reprojection error"
commit = call("POST", f"{API}/git/commits",
              {"message": msg, "tree": new_tree["sha"], "parents": [parent]})
call("PATCH", f"{API}/git/refs/heads/main", {"sha": commit["sha"], "force": False})
call("POST", f"{API}/git/refs", {"ref": "refs/tags/v0.15.0", "sha": commit["sha"]})
print("PUSHED", commit["sha"])
