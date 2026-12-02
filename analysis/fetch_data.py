"""Fetch the official archive and verify both archive and CSV checksums."""
import argparse
import hashlib
import json
import logging
import shutil
import ssl
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import certifi


def digest_file(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.cache.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    timeout = config["http_timeout_seconds"]
    tls = ssl.create_default_context(cafile=certifi.where())
    with urlopen(config["checksum_url"], timeout=timeout, context=tls) as response:
        expected_md5 = response.read().decode().split()[0]
    if len(expected_md5) != 32:
        raise ValueError("The official archive checksum is malformed.")
    archive = args.cache / "ml-32m.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.partial")
        with urlopen(config["archive_url"], timeout=timeout, context=tls) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, config["chunk_bytes"])
        if digest_file(partial, "md5") != expected_md5:
            raise ValueError("Downloaded archive differs from the official MD5.")
        partial.replace(archive)
    actual_md5 = digest_file(archive, "md5")
    if actual_md5 != expected_md5:
        raise ValueError("Cached archive differs from the official MD5.")
    logging.info("Official archive verified: %s bytes", archive.stat().st_size)
    checks = {}
    with ZipFile(archive) as zipped:
        for name, expected in config["file_md5"].items():
            destination = args.cache / "ml-32m" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                with zipped.open("ml-32m/" + name) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output, config["chunk_bytes"])
            actual = digest_file(destination, "md5")
            if actual != expected:
                raise ValueError(f"Official file checksum mismatch: {name}")
            checks[name] = {"md5": actual, "bytes": destination.stat().st_size}
            logging.info("Verified %s", name)
    with urlopen(config["readme_url"], timeout=timeout, context=tls) as response:
        (args.cache / "official_readme.html").write_bytes(response.read())
    provenance = {"source": config, "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                  "archive_md5": actual_md5, "archive_sha256": digest_file(archive, "sha256"),
                  "archive_bytes": archive.stat().st_size, "files": checks}
    (args.results / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
