import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)

from predictor import FraudPredictor
from schemas import (
    BatchRequest,
    BatchResponse,
    HealthResponse,
    PredictionResponse,
    Transaction,
)
import cache
import store

# ── Prometheus metrics ─────────────────────────────────────────────────────
REQUEST_COUNT   = Counter("fraud_requests_total",   "Total prediction requests", ["endpoint"])
FRAUD_COUNT     = Counter("fraud_detected_total",   "Total transactions flagged as fraud")
CACHE_HITS      = Counter("cache_hits_total",       "Total Redis cache hits")
LATENCY_HIST    = Histogram("prediction_latency_ms","End-to-end prediction latency in ms",
                            buckets=[1, 5, 10, 25, 50, 100, 250, 500, 1000])
CONFIDENCE_HIST = Histogram("fraud_probability",    "XGBoost fraud probability distribution",
                            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

# ── Lifespan ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor = FraudPredictor()
    predictor.load()
    app.state.predictor = predictor
    yield


# ── Dependency ─────────────────────────────────────────────────────────────
def get_predictor(request: Request) -> FraudPredictor:
    predictor: FraudPredictor = request.app.state.predictor
    if not predictor._loaded:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return predictor


# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Fraud Detection API v2",
    description=(
        "Real-time financial fraud detection — XGBoost (70%) + Isolation Forest (30%). "
        "Redis caching · MongoDB audit trail · Kafka streaming · MLflow tracking."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health(request: Request):
    predictor: FraudPredictor = request.app.state.predictor
    return HealthResponse(
        status       = "ok" if predictor._loaded else "degraded",
        models_loaded= predictor._loaded,
        threshold    = predictor.threshold,
        redis        = cache.ping(),
        mongodb      = store.ping(),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(
    tx: Transaction,
    predictor: FraudPredictor = Depends(get_predictor),
):
    REQUEST_COUNT.labels(endpoint="predict").inc()
    t0 = time.perf_counter()

    tx_dict = tx.model_dump()

    # ── Check Redis cache first ────────────────────────────────────────────
    cached = cache.get_cached(tx_dict)
    if cached:
        CACHE_HITS.inc()
        cached["cached"] = True
        return PredictionResponse(**cached)

    # ── Run model ──────────────────────────────────────────────────────────
    result = predictor.predict([tx_dict])[0]
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    result["cached"]     = False

    # ── Store in Redis + MongoDB ───────────────────────────────────────────
    cache.set_cached(tx_dict, result)
    store.log_prediction(tx_dict, result)

    LATENCY_HIST.observe(result["latency_ms"])
    CONFIDENCE_HIST.observe(result["fraud_probability"])
    if result["is_fraud"]:
        FRAUD_COUNT.inc()

    return PredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prediction"])
def predict_batch(
    body: BatchRequest,
    predictor: FraudPredictor = Depends(get_predictor),
):
    REQUEST_COUNT.labels(endpoint="predict_batch").inc()
    t0 = time.perf_counter()

    txs     = [tx.model_dump() for tx in body.transactions]
    results = predictor.predict(txs)

    elapsed_ms  = round((time.perf_counter() - t0) * 1000, 3)
    fraud_count = sum(1 for r in results if r["is_fraud"])

    for tx_dict, r in zip(txs, results):
        r["cached"] = False
        store.log_prediction(tx_dict, r)
        CONFIDENCE_HIST.observe(r["fraud_probability"])

    if fraud_count:
        FRAUD_COUNT.inc(fraud_count)
    LATENCY_HIST.observe(elapsed_ms)

    return BatchResponse(
        predictions=[PredictionResponse(**r) for r in results],
        total=len(results),
        fraud_count=fraud_count,
        latency_ms=elapsed_ms,
    )


@app.get("/predictions/recent", tags=["Analytics"])
def recent_predictions(limit: int = 50):
    """Fetch recent predictions from MongoDB."""
    return store.get_recent_predictions(limit)


@app.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
