import json
import logging
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import redis

from app.config import settings

logger = logging.getLogger(__name__)


class SemanticCache:
    """
    Two-layer cache:
      - In-memory index: holds all embeddings for fast cosine similarity search.
      - Redis: runtime store for all cache entries (query + embedding + response).

    On startup  → load JSON dump → populate Redis + in-memory index.
    On shutdown → serialize in-memory index to JSON dump.
    """

    def __init__(self) -> None:
        self._redis = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            decode_responses=True,
            socket_connect_timeout=5,
        )
        # key -> {"query": str, "embedding": list[float], "response": str}
        self._index: dict[str, dict] = {}
        self._dump_path = Path(settings.cache_dump_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, query_embedding: list[float]) -> Optional[str]:
        """Return cached response if a semantically similar query exists."""
        if not self._index:
            return None

        query_vec = np.array(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            return None

        best_key: Optional[str] = None
        best_score = -1.0

        for key, entry in self._index.items():
            cached_vec = np.array(entry["embedding"], dtype=np.float32)
            cached_norm = np.linalg.norm(cached_vec)
            if cached_norm == 0:
                continue
            score = float(np.dot(query_vec, cached_vec) / (query_norm * cached_norm))
            if score > best_score:
                best_score = score
                best_key = key

        if best_score >= settings.similarity_threshold:
            logger.info("Cache HIT  (score=%.4f, key=%s)", best_score, best_key)
            return self._index[best_key]["response"]

        logger.info("Cache MISS (best_score=%.4f)", best_score)
        return None

    def set(self, query: str, embedding: list[float], response: str) -> None:
        """Store a new query-response pair in Redis and the in-memory index."""
        key = str(uuid.uuid4())
        entry = {"query": query, "embedding": embedding, "response": response}

        self._redis.hset(
            f"cache:{key}",
            mapping={
                "query": query,
                "embedding": json.dumps(embedding),
                "response": response,
            },
        )
        self._index[key] = entry
        logger.info("Cached new entry (key=%s)", key)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load_from_disk(self) -> None:
        """Load the JSON dump into Redis and the in-memory index at startup."""
        if not self._dump_path.exists():
            logger.info("No cache dump found at '%s', starting fresh.", self._dump_path)
            return

        try:
            raw = self._dump_path.read_text(encoding="utf-8")
            data: dict[str, dict] = json.loads(raw)
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Failed to read cache dump: %s", exc)
            return

        loaded = 0
        for key, entry in data.items():
            try:
                self._redis.hset(
                    f"cache:{key}",
                    mapping={
                        "query": entry["query"],
                        "embedding": json.dumps(entry["embedding"]),
                        "response": entry["response"],
                    },
                )
                self._index[key] = entry
                loaded += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping corrupt cache entry '%s': %s", key, exc)

        logger.info("Loaded %d entries from '%s'.", loaded, self._dump_path)

    def save_to_disk(self) -> None:
        """Atomically write the in-memory index to a JSON dump file on shutdown."""
        if not self._index:
            logger.info("Cache is empty, nothing to save.")
            return

        tmp_path = self._dump_path.with_suffix(".tmp")
        try:
            tmp_path.write_text(
                json.dumps(self._index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self._dump_path)  # atomic on POSIX
            logger.info("Saved %d cache entries to '%s'.", len(self._index), self._dump_path)
        except OSError as exc:
            logger.error("Failed to save cache dump: %s", exc)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Stats & cleanup
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        return {
            "total_entries": len(self._index),
            "similarity_threshold": settings.similarity_threshold,
            "dump_path": str(self._dump_path.resolve()),
            "redis_connected": self._ping_redis(),
        }

    def close(self) -> None:
        self._redis.close()

    def _ping_redis(self) -> bool:
        try:
            return self._redis.ping()
        except Exception:  # noqa: BLE001
            return False
