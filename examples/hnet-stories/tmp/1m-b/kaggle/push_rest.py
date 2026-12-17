#!/usr/bin/env python3
"""Push a kernel folder through Kaggle's REST endpoint (the fallback of kpush.sh).

usage: kaggle/kg.sh --exec python3 kaggle/push_rest.py <kernel-dir> [timeout-seconds]

`kaggle kernels push` (CLI 2.2.5) calls `…/v1/kernels.KernelsApiService/SaveKernel`.
When that endpoint answers a bare 404, the REST endpoint
`POST https://www.kaggle.com/api/v1/kernels/push` takes the same camelCase body.
This script builds that body from `kernel-metadata.json` and its `code_file`.

The body keys are those that kagglesdk sends for `kernels push` (captured
from the CLI request). A metadata key with no confirmed body key stops the
push when its value is set, so the script never sends a guessed field name.

The token comes from KAGGLE_API_TOKEN (kg.sh sets it). The script never prints
it. A push that Kaggle accepts prints one line with `successfully pushed`.
"""
import json
import os
import sys
import urllib.error
import urllib.request

URL = "https://www.kaggle.com/api/v1/kernels/push"

# metadata key -> body key (confirmed against the kagglesdk request body)
KEYS = {
    "id": "slug",
    "title": "newTitle",
    "language": "language",
    "kernel_type": "kernelType",
    "dataset_sources": "datasetDataSources",
    "is_private": "isPrivate",
    "enable_gpu": "enableGpu",
    "enable_internet": "enableInternet",
    "enable_tpu": "enableTpu",
}
# metadata keys that the body leaves out when they are empty
EMPTY_ONLY = {"competition_sources", "kernel_sources", "model_sources", "keywords"}


def body_of(kdir, timeout):
    meta = json.load(open(os.path.join(kdir, "kernel-metadata.json")))
    body = {}
    for key, value in meta.items():
        if key in KEYS:
            body[KEYS[key]] = value
        elif key == "code_file":
            body["text"] = open(os.path.join(kdir, value)).read()
        elif key in EMPTY_ONLY and not value:
            pass
        else:
            sys.exit(f"push_rest.py: metadata key {key!r} has no confirmed body key: not pushed")
    if "text" not in body or "slug" not in body:
        sys.exit("push_rest.py: the metadata needs id and code_file")
    if timeout is not None:
        body["sessionTimeoutSeconds"] = int(timeout)
    return body


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    token = os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        sys.exit("push_rest.py: KAGGLE_API_TOKEN is not set (run it through kaggle/kg.sh --exec)")
    body = body_of(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            status, text = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode(errors="replace")
    if status != 200:
        sys.exit(f"push_rest.py: HTTP {status} from {URL}: {text[:2000]}")
    resp = json.loads(text)
    invalid = {k: v for k, v in resp.items() if k.startswith("invalid") and v}
    if resp.get("hasError") or resp.get("error") or invalid or resp.get("versionNumber") is None:
        sys.exit(f"push_rest.py: push refused: {text[:2000]}")
    print(
        f"Kernel version {resp['versionNumber']} successfully pushed "
        f"(REST fallback {URL}). Please check progress at {resp.get('url', '?')}"
    )


if __name__ == "__main__":
    main()
