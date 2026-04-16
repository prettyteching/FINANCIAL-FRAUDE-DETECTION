import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'api'))

import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.fixture(scope="session")
def client():
    """Load real models once for the full test session."""
    with TestClient(app) as c:
        yield c


NORMAL_TX = {
    "step": 1, "type": "PAYMENT", "amount": 9839.64,
    "oldbalanceOrig": 170136.0, "newbalanceOrig": 160296.36,
    "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
}

FRAUD_TX = {
    "step": 1, "type": "TRANSFER", "amount": 181.0,
    "oldbalanceOrig": 181.0, "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
}

CASH_OUT_FRAUD_TX = {
    "step": 2, "type": "CASH_OUT", "amount": 500_000.0,
    "oldbalanceOrig": 500_000.0, "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
}
