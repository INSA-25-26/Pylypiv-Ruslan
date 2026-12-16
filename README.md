# Credit Predictor: an ML service on Google Cloud

A small machine-learning service that predicts whether a bank client will sign up for a term deposit.
The model runs behind a REST API in Docker, is deployed to a virtual machine on Google Cloud, and is
monitored with Prometheus, Grafana and Loki.

MLOps course project, Technical University of Košice (2026).

## What it does

- Takes data about a bank client (age, job, loan, contact month, economic indicators…).
- Returns a prediction: `1` = will sign up, `0` = will not, plus the probability of each answer.
- Counts every request, measures how long it takes and writes structured logs, so you can watch
  the service on a dashboard.

The model is trained on the public [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing).

## How it works

```
 Terraform ──► creates a VM on Google Cloud (Compute Engine) + firewall rules
 Ansible   ──► installs Docker on the VM and starts the whole stack

 On the VM (Docker Compose):

   client ──► FastAPI service (:8000) ──► /metrics ──► Prometheus (:9090) ──┐
                     │                                                     ├─► Grafana (:3000)
                     └── JSON logs ──► Promtail ──► Loki (:3100) ──────────┘

 GitHub Actions ──► runs the tests and builds the Docker image on every push
```

## Tech stack

| Part | Tools |
|---|---|
| Model | scikit-learn pipeline: cleaning, one-hot encoding, scaling, feature selection, MLP classifier |
| API | FastAPI, Pydantic (JSON-RPC style endpoint) |
| Packaging | Docker, Docker Compose |
| Cloud | Google Cloud Compute Engine (e2-micro VM, Ubuntu 22.04), firewall rules |
| Infrastructure as code | Terraform (creates the VM), Ansible (installs Docker, deploys the stack) |
| Monitoring | Prometheus (metrics), Grafana (dashboard), Loki + Promtail (logs) |
| CI/CD | GitHub Actions: tests with pytest, Docker image pushed to GitHub Container Registry |

## Project structure

```
part_1/                  data exploration and model comparison (Jupyter notebook)
part_2/                  first version of the service: training pipeline, API and tests
project_bank/            final version, with deployment and monitoring
├── src/credit_predictor/
│   ├── train_pipeline.py   trains the model and saves it
│   ├── endpoint.py         FastAPI app (prediction endpoint + /metrics)
│   ├── metrics.py          Prometheus metrics
│   ├── config.py           settings and JSON logging
│   └── test_client.py      sends random requests to fill the dashboard
├── tests/                  unit, API and regression tests
├── terraform/main.tf       Google Cloud VM and firewall
├── ansible/                Docker install + deploy playbooks
├── conf/                   Prometheus, Promtail and Grafana settings (dashboard included)
├── Dockerfile
└── compose.yml
.github/workflows/        CI: tests and Docker image build
```

In `part_1` four models were compared: logistic regression, k-nearest neighbours, a decision tree
and a small neural network (MLP). The MLP is the one used in the service.

## Run it on your computer

You need Docker with Docker Compose.

```bash
cd project_bank
docker compose up --build
```

Then open:

- API: http://localhost:8000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (login `admin` / `admin`)

## Make a prediction

```bash
curl -X POST http://localhost:8000/api/v2/rpc \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "pipeline/predict",
    "id": 1,
    "params": {
      "data": [{
        "age": 35, "job": "admin.", "marital": "married", "education": "high.school",
        "housing": "yes", "loan": "no", "contact": "cellular", "month": "may",
        "day_of_week": "mon", "campaign": 2, "pdays": 999, "previous": 0,
        "poutcome": "nonexistent", "emp_var_rate": 1.1, "cons_price_idx": 93.994,
        "cons_conf_idx": -36.4, "euribor3m": 4.857, "nr_employed": 5191.0
      }]
    }
  }'
```

The answer contains the predicted label and the probability of each class.

To see the dashboard move, send some random traffic:

```bash
cd project_bank
pip install . requests
python -m credit_predictor.test_client --url http://localhost:8000/api/v2/rpc
```

## Deploy to Google Cloud

You need a Google Cloud project, Terraform, Ansible and an SSH key (`~/.ssh/id_google`).

1. **Create the VM:**
   ```bash
   cd project_bank/terraform
   terraform init
   terraform apply
   terraform output vm_external_ip
   ```
2. **Put the IP address** into `project_bank/ansible/hosts`. Set your private key path in `ansible.cfg`.
3. **Install Docker and start the stack:**
   ```bash
   cd ../ansible
   ansible-playbook install-docker.yml
   ansible-playbook deploy.yml -e image=ghcr.io/insa-25-26/pylypiv-ruslan:latest
   ```
4. Open `http://<VM_IP>:8000` for the API and `http://<VM_IP>:3000` for Grafana.

When you are done, run `terraform destroy` so the VM does not keep running.

## Monitoring

The Grafana dashboard is loaded automatically and shows:

- number of requests and predictions in the last 5 minutes
- error rate
- requests per second (success / error)
- response time (p50, p95, p99)
- how the predicted probabilities are spread
- the service logs from Loki

## Tests and CI

```bash
cd project_bank
pip install ".[dev]"
pytest -q
```

The tests check the data preprocessing, the API answers and that the model still gives the same
predictions as the saved reference. GitHub Actions runs them on every push and pull request,
and builds a new Docker image for every push to `main`.

## Train the model again

The dataset is in `part_1/data/`. Run this from the `project_bank` folder:

```bash
python -m credit_predictor.train_pipeline
```

The trained model is saved to `src/credit_predictor/models/credit_pipeline.joblib`.

## Notes

This is a course project, not a production system. Before real use, change the Grafana password
and allow the monitoring ports (9090, 3000) only from trusted addresses.
