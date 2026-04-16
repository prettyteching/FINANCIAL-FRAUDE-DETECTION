"""
Load testing with Locust.
Run: locust -f locustfile.py --host http://localhost:8000
Then open http://localhost:8089
"""
import random
from locust import HttpUser, between, task

_NORMAL = [
    {"step": 1,  "type": "PAYMENT",  "amount": 9839.64,  "oldbalanceOrig": 170136.0, "newbalanceOrig": 160296.36, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 5,  "type": "CASH_IN",  "amount": 50000.0,  "oldbalanceOrig": 0.0,      "newbalanceOrig": 50000.0,  "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 10, "type": "DEBIT",    "amount": 1234.56,  "oldbalanceOrig": 20000.0,  "newbalanceOrig": 18765.44, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 20, "type": "PAYMENT",  "amount": 3500.0,   "oldbalanceOrig": 50000.0,  "newbalanceOrig": 46500.0,  "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
]

_FRAUD = [
    {"step": 1, "type": "TRANSFER", "amount": 181.0,      "oldbalanceOrig": 181.0,    "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 2, "type": "CASH_OUT", "amount": 500_000.0,  "oldbalanceOrig": 500000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
]


class FraudAPIUser(HttpUser):
    wait_time = between(0.05, 0.3)

    @task(7)
    def predict_normal(self):
        self.client.post("/predict", json=random.choice(_NORMAL), name="/predict [normal]")

    @task(2)
    def predict_fraud(self):
        self.client.post("/predict", json=random.choice(_FRAUD), name="/predict [fraud]")

    @task(1)
    def predict_batch(self):
        txs = random.choices(_NORMAL + _FRAUD, k=random.randint(5, 20))
        self.client.post("/predict/batch", json={"transactions": txs}, name="/predict/batch")

    @task(1)
    def health_check(self):
        self.client.get("/health", name="/health")
