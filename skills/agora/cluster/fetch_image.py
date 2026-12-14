#!/usr/bin/env python3
"""Download one tag of the public Halo image into an OCI layout directory, without Docker or skopeo.

usage: fetch_image.py <tag> <layout-dir>     for example: fetch_image.py hopper-1.3.0 $SCRATCH/.../oci-hopper-1.3.0
The layers stream to disk, so it runs on a login node. `apptainer build x.sif oci://<layout-dir>:<tag>` reads it.
"""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REGISTRY = "https://public.ecr.aws"
REPOSITORY = "whitecircle/halo"
MANIFEST_TYPES = (
    "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"
)
OCI_TYPE = {
    "application/vnd.docker.container.image.v1+json": "application/vnd.oci.image.config.v1+json",
    "application/vnd.docker.image.rootfs.diff.tar.gzip": "application/vnd.oci.image.layer.v1.tar+gzip",
    "application/vnd.docker.image.rootfs.diff.tar": "application/vnd.oci.image.layer.v1.tar",
}


def curl(*args: str) -> bytes:
    return subprocess.run(["curl", "-fsSL", "--retry", "5", *args], check=True, capture_output=True).stdout


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as blob:
        while chunk := blob.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    tag, layout = sys.argv[1], Path(sys.argv[2])
    blobs = layout / "blobs" / "sha256"
    blobs.mkdir(parents=True, exist_ok=True)
    token = json.loads(curl(f"{REGISTRY}/token/?scope=repository:{REPOSITORY}:pull"))["token"]
    auth = ["-H", f"Authorization: Bearer {token}"]
    url = f"{REGISTRY}/v2/{REPOSITORY}"
    manifest = json.loads(curl(*auth, "-H", f"Accept: {MANIFEST_TYPES}", f"{url}/manifests/{tag}"))
    if "manifests" in manifest:
        amd64 = next(
            m["digest"] for m in manifest["manifests"] if m.get("platform", {}).get("architecture") == "amd64"
        )
        manifest = json.loads(curl(*auth, "-H", f"Accept: {MANIFEST_TYPES}", f"{url}/manifests/{amd64}"))

    def fetch(entry: dict) -> str:
        name = entry["digest"].removeprefix("sha256:")
        target = blobs / name
        if not (target.exists() and target.stat().st_size == entry["size"]):
            partial = target.with_suffix(".partial")
            subprocess.run(
                ["curl", "-fsSL", "--retry", "5", *auth, "-o", str(partial), f"{url}/blobs/{entry['digest']}"],
                check=True,
            )
            partial.rename(target)
        if sha256_of(target) != name:
            target.unlink()
            raise SystemExit(f"checksum mismatch on {name}; run again")
        return name

    entries = [manifest["config"], *manifest["layers"]]
    # A digest can repeat (the empty layer does): fetch each once, or two threads race on one file.
    unique = list({entry["digest"]: entry for entry in entries}.values())
    with ThreadPoolExecutor(max_workers=6) as pool:
        done = list(pool.map(fetch, unique))
    for entry in entries:
        entry["mediaType"] = OCI_TYPE.get(entry["mediaType"], entry["mediaType"])
    manifest["mediaType"] = "application/vnd.oci.image.manifest.v1+json"
    body = json.dumps(manifest, separators=(",", ":")).encode()
    digest = hashlib.sha256(body).hexdigest()
    (blobs / digest).write_bytes(body)
    (layout / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
    index = {
        "schemaVersion": 2,
        "manifests": [
            {
                "mediaType": manifest["mediaType"],
                "digest": f"sha256:{digest}",
                "size": len(body),
                "annotations": {"org.opencontainers.image.ref.name": tag},
                "platform": {"architecture": "amd64", "os": "linux"},
            }
        ],
    }
    (layout / "index.json").write_text(json.dumps(index))
    total = sum(e["size"] for e in unique) / 2**30
    sys.stdout.write(f"FETCH_DONE {len(done)} blobs, {total:.1f} GiB, every checksum matches, in {layout}\n")


if __name__ == "__main__":
    main()
