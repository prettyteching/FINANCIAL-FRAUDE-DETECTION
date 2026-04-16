from enum import Enum
from typing import List
from pydantic import BaseModel, Field


class TransactionType(str, Enum):
    CASH_IN  = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT    = "DEBIT"
    PAYMENT  = "PAYMENT"
    TRANSFER = "TRANSFER"


class RiskLevel(str, Enum):
    LOW      = "LOW"
    MEDIUM   = "MEDIUM"
    HIGH     = "HIGH"
    CRITICAL = "CRITICAL"


class Transaction(BaseModel):
    step:           int   = Field(..., ge=1,  description="Simulation step (1 step = 1 hour)")
    type:           TransactionType
    amount:         float = Field(..., gt=0,  description="Transaction amount")
    oldbalanceOrig: float = Field(..., ge=0,  description="Sender balance before")
    newbalanceOrig: float = Field(..., ge=0,  description="Sender balance after")
    oldbalanceDest: float = Field(..., ge=0,  description="Receiver balance before")
    newbalanceDest: float = Field(..., ge=0,  description="Receiver balance after")

    model_config = {
        "json_schema_extra": {
            "example": {
                "step": 1,
                "type": "TRANSFER",
                "amount": 181.0,
                "oldbalanceOrig": 181.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            }
        }
    }


class PredictionResponse(BaseModel):
    is_fraud:          bool
    fraud_probability: float = Field(..., ge=0, le=1)
    xgb_score:         float = Field(..., ge=0, le=1)
    if_score:          float = Field(..., ge=0, le=1)
    ensemble_score:    float = Field(..., ge=0, le=1)
    risk_level:        RiskLevel
    latency_ms:        float
    cached:            bool = False


class BatchRequest(BaseModel):
    transactions: List[Transaction] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions:  List[PredictionResponse]
    total:        int
    fraud_count:  int
    latency_ms:   float


class HealthResponse(BaseModel):
    status:        str
    models_loaded: bool
    threshold:     float
    redis:         str
    mongodb:       str
    version:       str = "2.0.0"
