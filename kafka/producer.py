"""
Kafka Producer — simulates a live stream of transactions.
Reads from the PaySim CSV and sends transactions to the 'transactions' topic
one by one with a small delay, simulating real-time financial activity.

When you go to school: change KAFKA_BOOTSTRAP_SERVERS to your managed Kafka URL.
"""
import csv
import json
import os
import random
import time

from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC                   = "transactions"
DATA_PATH               = "/data/PS_20174392719_1491204439457_log.csv"
DELAY_SECONDS           = 0.5  # send one transaction every 0.5 seconds


def wait_for_kafka(retries: int = 10, delay: int = 5) -> KafkaProducer:
    for attempt in range(retries):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            )
            print(f"Connected to Kafka at {KAFKA_BOOTSTRAP_SERVERS}")
            return producer
        except NoBrokersAvailable:
            print(f"Kafka not ready, retrying in {delay}s... ({attempt+1}/{retries})")
            time.sleep(delay)
    raise RuntimeError("Could not connect to Kafka after retries")


def main():
    producer = wait_for_kafka()

    if not os.path.exists(DATA_PATH):
        print(f"Data file not found: {DATA_PATH}")
        print("Sending synthetic transactions instead...")
        send_synthetic(producer)
        return

    print(f"Streaming transactions from {DATA_PATH} to topic '{TOPIC}'...")
    with open(DATA_PATH, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            transaction = {
                "step":           int(row["step"]),
                "type":           row["type"],
                "amount":         float(row["amount"]),
                "oldbalanceOrig": float(row["oldbalanceOrg"]),
                "newbalanceOrig": float(row["newbalanceOrig"]),
                "oldbalanceDest": float(row["oldbalanceDest"]),
                "newbalanceDest": float(row["newbalanceDest"]),
                "isFraud":        int(row["isFraud"]),
            }
            producer.send(TOPIC, value=transaction)
            print(f"Sent: type={transaction['type']} amount={transaction['amount']:.2f} fraud={transaction['isFraud']}")
            time.sleep(DELAY_SECONDS)


def send_synthetic(producer: KafkaProducer):
    """Send synthetic transactions when CSV is not mounted."""
    templates = [
        {"step": 1,  "type": "PAYMENT",  "amount": 9839.64, "oldbalanceOrig": 170136.0, "newbalanceOrig": 160296.36, "oldbalanceDest": 0.0, "newbalanceDest": 0.0,   "isFraud": 0},
        {"step": 1,  "type": "TRANSFER", "amount": 181.0,   "oldbalanceOrig": 181.0,    "newbalanceOrig": 0.0,       "oldbalanceDest": 0.0, "newbalanceDest": 0.0,   "isFraud": 1},
        {"step": 2,  "type": "CASH_OUT", "amount": 500000.0,"oldbalanceOrig": 500000.0, "newbalanceOrig": 0.0,       "oldbalanceDest": 0.0, "newbalanceDest": 0.0,   "isFraud": 1},
        {"step": 5,  "type": "CASH_IN",  "amount": 50000.0, "oldbalanceOrig": 0.0,      "newbalanceOrig": 50000.0,   "oldbalanceDest": 0.0, "newbalanceDest": 0.0,   "isFraud": 0},
        {"step": 10, "type": "DEBIT",    "amount": 1234.56, "oldbalanceOrig": 20000.0,  "newbalanceOrig": 18765.44,  "oldbalanceDest": 0.0, "newbalanceDest": 0.0,   "isFraud": 0},
    ]
    print("Sending synthetic transactions in a loop...")
    while True:
        tx = random.choice(templates).copy()
        producer.send(TOPIC, value=tx)
        print(f"Sent: type={tx['type']} amount={tx['amount']:.2f} fraud={tx['isFraud']}")
        time.sleep(DELAY_SECONDS)


if __name__ == "__main__":
    main()
