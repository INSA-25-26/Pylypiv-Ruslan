"""
Simple test client that periodically sends prediction requests
to a running endpoint. Useful for generating traffic for
Prometheus / Grafana dashboards.

Usage:
    python -m credit_predictor.test_client
    python -m credit_predictor.test_client --url http://VM_IP:8000/api/v2/rpc

Press CTRL+C to quit.
"""
import argparse
import time
import random

import requests

# Valid categorical values from the UCI Bank Marketing dataset.
JOBS = [
    "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
    "retired", "self-employed", "services", "student", "technician",
    "unemployed", "unknown",
]
MARITAL = ["divorced", "married", "single", "unknown"]
EDUCATION = [
    "basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
    "professional.course", "university.degree", "unknown",
]
HOUSING = ["no", "yes", "unknown"]
LOAN = ["no", "yes", "unknown"]
CONTACT = ["cellular", "telephone"]
MONTH = ["jan", "feb", "mar", "apr", "may", "jun",
         "jul", "aug", "sep", "oct", "nov", "dec"]
DAY_OF_WEEK = ["mon", "tue", "wed", "thu", "fri"]
POUTCOME = ["failure", "nonexistent", "success"]


def random_record(rng: random.Random) -> dict:
    return {
        "age": rng.randint(18, 90),
        "job": rng.choice(JOBS),
        "marital": rng.choice(MARITAL),
        "education": rng.choice(EDUCATION),
        "housing": rng.choice(HOUSING),
        "loan": rng.choice(LOAN),
        "contact": rng.choice(CONTACT),
        "month": rng.choice(MONTH),
        "day_of_week": rng.choice(DAY_OF_WEEK),
        "campaign": rng.randint(1, 30),
        "pdays": rng.choice([999, rng.randint(0, 30)]),
        "previous": rng.randint(0, 5),
        "poutcome": rng.choice(POUTCOME),
        "emp_var_rate": round(rng.uniform(-3.5, 1.5), 1),
        "cons_price_idx": round(rng.uniform(92.0, 95.0), 3),
        "cons_conf_idx": round(rng.uniform(-50.0, -25.0), 1),
        "euribor3m": round(rng.uniform(0.6, 5.1), 3),
        "nr_employed": round(rng.uniform(4960.0, 5230.0), 1),
    }


def run(url: str, batch_size: int, interval: float, seed: int = 1234):
    rng = random.Random(seed)
    rid = 0
    print(f"Sending requests to {url} (batch={batch_size}, interval={interval}s)")
    print("Press CTRL+C to quit")
    while True:
        batch = [random_record(rng) for _ in range(batch_size)]
        request = {
            "jsonrpc": "2.0",
            "method": "pipeline/predict",
            "params": {"data": batch},
            "id": rid,
        }
        try:
            response = requests.post(url, json=request, timeout=10)
            print(f"{rid}: status code {response.status_code}")
        except requests.RequestException as e:
            print(f"{rid}: request failed: {e}")
        rid += 1
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description="Credit predictor test client")
    parser.add_argument(
        "--url", default="http://localhost:8000/api/v2/rpc",
        help="Endpoint URL",
    )
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    try:
        run(args.url, args.batch_size, args.interval, args.seed)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
