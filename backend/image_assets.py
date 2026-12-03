"""Original images live on disk, with a recovery journal for index mutations.

The existing application uses one backend process. Its store lock serializes these
transactions. An interrupted ingestion rolls back on restart; deletion completes.
Only generated filenames inside this managed directory are ever removed.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Callable

from image_understanding import IMAGE_EXTENSIONS

_ASSET_NAME = re.compile(r"[0-9a-f]{16}\.(png|jpg|webp)\Z")
_SOURCE_ID = re.compile(r"[0-9a-f]{16}\Z")


class ImageAssets:
    def __init__(self, directory: Path):
        self.directory = directory

    def path(self, name: str) -> Path:
        if not isinstance(name, str) or not _ASSET_NAME.fullmatch(name):
            raise ValueError("Invalid stored image reference.")
        return self.directory / name

    def _journal(self, source_id: str) -> Path:
        if not _SOURCE_ID.fullmatch(source_id):
            raise ValueError("Invalid image source ID.")
        return self.directory / f"{source_id}.journal.json"

    def _write(self, path: Path, data: bytes):
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.directory / f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _backup(collection: Any, source_id: str) -> dict:
        record = collection.get(where={"source_id": source_id}, include=["documents", "metadatas", "embeddings"])
        embeddings = record.get("embeddings")
        return {"ids": list(record["ids"]), "documents": list(record["documents"]),
                "metadatas": list(record["metadatas"]),
                "embeddings": [list(map(float, vector)) for vector in embeddings] if embeddings is not None else []}

    @staticmethod
    def _restore(collection: Any, source_id: str, previous: dict):
        collection.delete(where={"source_id": source_id})
        if previous["ids"]:
            collection.add(**previous)

    def commit(self, collection: Any, source_id: str, data: bytes, mime_type: str, ingest: Callable):
        name = f"{source_id}.{IMAGE_EXTENSIONS[mime_type]}"
        asset = self.path(name)
        journal = self._journal(source_id)
        previous = self._backup(collection, source_id)
        transaction = {"operation": "ingest", "source_id": source_id, "asset": name,
                       "had_asset": asset.exists(), "previous": previous}
        self._write(journal, json.dumps(transaction).encode("utf-8"))
        try:
            self._write(asset, data)
            result = ingest()
            journal.unlink()  # Commit point: disk and index now agree.
            return result
        except Exception:
            # Keep the journal if storage remains unavailable; startup retries it.
            self._restore(collection, source_id, previous)
            if not transaction["had_asset"]:
                asset.unlink(missing_ok=True)
            journal.unlink()
            raise

    def remove(self, collection: Any, source_id: str, name: str):
        asset = self.path(name)
        journal = self._journal(source_id)
        previous = self._backup(collection, source_id)
        transaction = {"operation": "delete", "source_id": source_id, "asset": name, "previous": previous}
        self._write(journal, json.dumps(transaction).encode("utf-8"))
        try:
            collection.delete(where={"source_id": source_id})
            asset.unlink(missing_ok=True)
        except Exception:
            self._restore(collection, source_id, previous)
            journal.unlink()
            raise
        journal.unlink()

    def recover(self, collection: Any):
        if not self.directory.exists():
            return
        for journal in self.directory.glob("*.journal.json"):
            transaction = json.loads(journal.read_text(encoding="utf-8"))
            source_id = transaction["source_id"]
            if journal != self._journal(source_id) or not transaction["asset"].startswith(source_id + "."):
                raise ValueError("Invalid image recovery journal.")
            asset = self.path(transaction["asset"])
            if transaction["operation"] == "delete":
                collection.delete(where={"source_id": source_id})
                asset.unlink(missing_ok=True)
            elif transaction["operation"] == "ingest":
                self._restore(collection, source_id, transaction["previous"])
                if not transaction["had_asset"]:
                    asset.unlink(missing_ok=True)
            else:
                raise ValueError("Unknown image recovery operation.")
            journal.unlink()

    def cleanup(self, referenced: set[str]):
        if not self.directory.exists():
            return
        for asset in self.directory.iterdir():
            if ((_ASSET_NAME.fullmatch(asset.name) and asset.name not in referenced)
                    or re.fullmatch(r"\.[0-9a-f]{16}\.(?:png|jpg|webp|journal\.json)\.[0-9a-f]{32}\.tmp", asset.name)):
                asset.unlink(missing_ok=True)
