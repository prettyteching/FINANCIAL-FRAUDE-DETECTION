"""
MongoDB store layer.
Logs every prediction for audit trail and analytics.
When you go to school: change MONGO_URI to your MongoDB Atlas URI.
"""
import os
from datetime import datetime
from typing import Optional

from pymongo import MongoClient
from pymongo.errors import PyMongoError

MONGO_URI = os.getenv("MONGO_URI", "mongodb://admin:admin@localhost:27017")
DB_NAME   = "fraud_detection"

_client: Optional[MongoClient] = None


def get_client() -> Optional[MongoClient]:
    global _client
    if _client is None:
        try:
            _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
            _client.server_info()
        except Exception:
            _client = None
    return _client


def ping() -> str:
    client = get_client()
    if client is None:
        return "unavailable"
    try:
        client.server_info()
        return "ok"
    except Exception:
        return "unavailable"


def log_prediction(transaction: dict, result: dict) -> None:
    """Save transaction + prediction result to MongoDB."""
    client = get_client()
    if client is None:
        return
    try:
        doc = {
            "timestamp":   datetime.utcnow(),
            "transaction": transaction,
            "prediction":  result,
            "is_fraud":    result.get("is_fraud", False),
            "risk_level":  result.get("risk_level", "UNKNOWN"),
        }
        client[DB_NAME]["predictions"].insert_one(doc)
    except PyMongoError:
        pass


def get_recent_predictions(limit: int = 100) -> list:
    """Fetch recent predictions for the dashboard."""
    client = get_client()
    if client is None:
        return []
    try:
        docs = (
            client[DB_NAME]["predictions"]
            .find({}, {"_id": 0})
            .sort("timestamp", -1)
            .limit(limit)
        )
        results = list(docs)
        # Convert datetime to string so FastAPI can serialize it
        for doc in results:
            if "timestamp" in doc and hasattr(doc["timestamp"], "isoformat"):
                doc["timestamp"] = doc["timestamp"].isoformat()
        return results
    except PyMongoError:
        return []
