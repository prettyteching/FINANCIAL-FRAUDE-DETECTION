"""
Redis cache layer.
Caches prediction results by transaction fingerprint.
When you go to school: change REDIS_URL to your Redis Cloud URL.
"""
import hashlib
import json
import os
from typing import Optional

import redis

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
CACHE_TTL = 3600  # 1 hour

_client: Optional[redis.Redis] = None


def get_client() -> Optional[redis.Redis]:
    global _client
    if _client is None:
        try:
            _client = redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=2)
            _client.ping()
        except Exception:
            _client = None
    return _client


def ping() -> str:
    client = get_client()
    if client is None:
        return "unavailable"
    try:
        client.ping()
        return "ok"
    except Exception:
        return "unavailable"


def _make_key(transaction: dict) -> str:
    """Create a unique cache key from transaction fields."""
    raw = json.dumps(transaction, sort_keys=True)
    return "fraud:" + hashlib.md5(raw.encode()).hexdigest()


def get_cached(transaction: dict) -> Optional[dict]:
    """Return cached prediction or None if not found."""
    client = get_client()
    if client is None:
        return None
    try:
        value = client.get(_make_key(transaction))
        if value:
            return json.loads(value)
    except Exception:
        pass
    return None


def set_cached(transaction: dict, result: dict) -> None:
    """Store prediction in cache with TTL."""
    client = get_client()
    if client is None:
        return
    try:
        client.setex(_make_key(transaction), CACHE_TTL, json.dumps(result))
    except Exception:
        pass
