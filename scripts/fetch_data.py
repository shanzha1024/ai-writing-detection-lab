"""Download public HC3 Chinese subsets and pin provenance; no authentication required."""
from __future__ import annotations
import hashlib
import argparse
import json
import pathlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATASET = "Hello-SimpleAI/HC3-Chinese"
DOMAINS = ("finance", "open_qa")
PINNED_REVISION = "09a687b8dc164b89e7df95abf15df3b216bc31c2"
PINNED_GIT_BLOBS = {"finance": "fb393276adfcd59c37b2ac523e1acbb1243c576b",
                    "open_qa": "8ea48b1b3c97b19c31bb53e6fd2b59dcd836f229"}


def get(url: str) -> bytes:
    # Windows PowerShell honors the OS proxy configuration used by this machine.
    if os.name == "nt":
        shell = shutil.which("pwsh")
        bundled = pathlib.Path(sys.executable).parents[1] / "native/powershell/pwsh.exe"
        if shell or bundled.exists():
            with tempfile.TemporaryDirectory(prefix="hc3-fetch-") as temporary:
                target = pathlib.Path(temporary) / "response.bin"
                subprocess.run([shell or str(bundled), "-NoProfile", "-File",
                    str(ROOT / "scripts/download.ps1"), url, str(target)],
                    check=True, timeout=120, stdout=subprocess.DEVNULL)
                return target.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": "course-ai-detection-lab/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="https://huggingface.co", help="Optional public mirror; hashes still checked")
    args = parser.parse_args()
    cache = ROOT / ".cache" / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    manifest_file = ROOT / "data" / "source_manifest.json"
    manifest_file.parent.mkdir(exist_ok=True)
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        revision = manifest["dataset_revision"]
    else:
        revision = PINNED_REVISION
        manifest = {"dataset": DATASET, "dataset_revision": revision, "files": []}
    records = []
    for domain in DOMAINS:
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{domain}.jsonl"
        download_url = f"{args.endpoint.rstrip('/')}/datasets/{DATASET}/raw/{revision}/{domain}.jsonl"
        target = cache / f"{domain}.jsonl"
        previous = next((r for r in manifest["files"] if r["domain"] == domain), None)
        payload = target.read_bytes() if target.exists() else get(download_url)
        digest = hashlib.sha256(payload).hexdigest()
        git_blob = hashlib.sha1(b"blob " + str(len(payload)).encode() + bytes([0]) + payload).hexdigest()
        if revision == PINNED_REVISION and git_blob != PINNED_GIT_BLOBS[domain]:
            raise ValueError(f"Content does not match upstream Git object for {domain}")
        if previous and digest != previous["sha256"]:
            raise ValueError(f"Hash mismatch for {domain}; do not silently replace pinned data")
        target.write_bytes(payload)
        record = {"domain": domain, "url": url, "download_url": download_url, "git_blob_sha1": git_blob, "sha256": digest,
                  "bytes": len(payload), "rows": sum(bool(x.strip()) for x in payload.splitlines())}
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    manifest.update(files=records, downloaded_at=datetime.now(timezone.utc).isoformat(),
        licensing_note="HC3 follows stricter upstream licenses where applicable. finance source: CC BY 4.0; open_qa source listed as MIT. See DATA_NOTICE.md. Raw texts are not included in the release ZIP.")
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # Keep read-only source snapshots locally for verification, not in the release archive.
    sources = {
        "hc3": "https://raw.githubusercontent.com/Hello-SimpleAI/chatgpt-comparison-detection/main/README.md",
        "detectgpt": "https://raw.githubusercontent.com/eric-mitchell/detect-gpt/main/README.md",
        "fast_detectgpt": "https://raw.githubusercontent.com/baoguangsheng/fast-detect-gpt/main/README.md",
        "binoculars": "https://raw.githubusercontent.com/ahans30/Binoculars/main/README.md",
        "raid": "https://raw.githubusercontent.com/liamdugan/raid/main/README.md",
    }
    provenance = []
    destination = ROOT / ".cache" / "references"
    destination.mkdir(exist_ok=True)
    for name, url in sources.items():
        try:
            content = get(url)
            (destination / f"{name}.md").write_bytes(content)
            provenance.append({"id": name, "url": url, "sha256": hashlib.sha256(content).hexdigest(), "retrieved": datetime.now(timezone.utc).isoformat()})
        except Exception as exc:
            provenance.append({"id": name, "url": url, "retrieval_error": str(exc)})
    (ROOT / "data" / "reference_manifest.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
