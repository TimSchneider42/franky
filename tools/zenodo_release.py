#!/usr/bin/env python3
"""Archive a release on Zenodo as a new version of franky's record.

Environment: ZENODO_TOKEN and ZENODO_RECORD_ID (any version or concept id of the record).
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
from pathlib import Path

import requests

REPO_URL = "https://github.com/TimSchneider42/franky"


class Zenodo:
    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.session = requests.Session()
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def request(self, method: str, url: str, **kwargs):
        if not url.startswith("http"):
            url = f"{self.url}/api/{url}"
        response = self.session.request(method, url, timeout=300, **kwargs)
        if not response.ok:
            raise RuntimeError(
                f"{method} {url} failed ({response.status_code}): {response.text}"
            )
        return response.json() if response.content else None


def archive_release(
    zenodo: Zenodo,
    record_id: str,
    tag: str,
    archive: Path,
    publication_date: str | None = None,
    metadata_overrides: dict | None = None,
) -> str:
    """Publish ``archive`` as version ``tag`` of the record and return its DOI."""
    latest = zenodo.request("GET", f"records/{record_id}/versions/latest")
    if latest["metadata"].get("version") == tag:
        raise SystemExit(f"{tag} is already archived as record {latest['id']}")
    response = zenodo.request(
        "POST", f"deposit/depositions/{latest['id']}/actions/newversion"
    )
    draft = zenodo.request("GET", response["links"]["latest_draft"])
    metadata = draft["metadata"]

    try:
        # A new version starts with a copy of the previous version's files
        for file in draft.get("files", []):
            zenodo.request("DELETE", f"{draft['links']['self']}/files/{file['id']}")

        with archive.open("rb") as f:
            zenodo.request(
                "POST",
                f"{draft['links']['self']}/files",
                data={"name": f"franky-{tag}.zip"},
                files={"file": f},
            )

        metadata.pop("doi", None)
        metadata["version"] = tag
        metadata["publication_date"] = (
            publication_date or datetime.date.today().isoformat()
        )
        metadata["related_identifiers"] = [
            r
            for r in metadata.get("related_identifiers", [])
            if not r["identifier"].startswith(f"{REPO_URL}/tree/")
        ] + [
            {
                "identifier": f"{REPO_URL}/tree/{tag}",
                "relation": "isSupplementTo",
                "resource_type": "software",
                "scheme": "url",
            }
        ]
        metadata.update(metadata_overrides or {})
        zenodo.request("PUT", draft["links"]["self"], json={"metadata": metadata})

        published = zenodo.request("POST", draft["links"]["publish"])
    except Exception:
        # An unpublished draft would block the next new version
        zenodo.request("DELETE", draft["links"]["self"])
        raise
    return published["doi"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, help="release tag, e.g. v2.1.0")
    parser.add_argument("--archive", required=True, type=Path, help="source archive")
    args = parser.parse_args()

    if not re.fullmatch(r"v\d+\.\d+\.\d+", args.tag):
        raise SystemExit(f"Not a release tag: {args.tag}")
    record_id = os.environ.get("ZENODO_RECORD_ID", "").strip()
    if not record_id:
        raise SystemExit("ZENODO_RECORD_ID is not set")

    zenodo = Zenodo("https://zenodo.org", os.environ["ZENODO_TOKEN"])
    doi = archive_release(zenodo, record_id, args.tag, args.archive)
    print(f"Published {args.tag}: https://doi.org/{doi}")


if __name__ == "__main__":
    main()
