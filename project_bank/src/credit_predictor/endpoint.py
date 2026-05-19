import time
import pandas as pd
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from prometheus_client import make_asgi_app
from collections import defaultdict

from credit_predictor.data_manager import load_pipeline
from credit_predictor.version import __version__
from credit_predictor.config import PIPELINE_VERSION, get_logger
from credit_predictor.data_model import (
    RpcRequest, RpcResponse, RpcError, Result, Prediction, Error,
)
from credit_predictor.metrics import (
    rpc_requests_total,
    rpc_request_duration_seconds,
    predictions_total,
    prediction_distribution,
)

log = get_logger()

# to save sequence of input columns
ORIGINAL_COLUMNS = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", "emp.var.rate", "cons.price.idx",
    "cons.conf.idx", "euribor3m", "nr.employed",
]

app = FastAPI(title="Bank Marketing Predictor")

pipelines = defaultdict(load_pipeline)


def _record_to_row(record) -> dict:
    data = record.model_dump()

    data["emp.var.rate"] = data.pop("emp_var_rate")
    data["cons.price.idx"] = data.pop("cons_price_idx")
    data["cons.conf.idx"] = data.pop("cons_conf_idx")
    data["nr.employed"] = data.pop("nr_employed")
    data["default"] = "no"
    data["duration"] = 0
    return data


def predict(params):
    pipe = pipelines[params.pipeline]
    rows = [_record_to_row(r) for r in params.data]
    X = pd.DataFrame(rows, columns=ORIGINAL_COLUMNS)

    labels = pipe.predict(X)

    if hasattr(pipe, "predict_proba"):
        probas = pipe.predict_proba(X)
        model = pipe[-1]
        probas = [dict(zip(model.classes_, p)) for p in probas]
    else:
        probas = [None] * len(labels)

    predictions = [
        Prediction(label=int(label), proba=proba)
        for label, proba in zip(labels, probas)
    ]

    return Result(pipeline=params.pipeline, predictions=predictions)


@app.get("/")
async def info():
    return {
        "status": "ok",
        "version": __version__,
        "pipeline_version": PIPELINE_VERSION,
    }


async def json_rpc(request: RpcRequest) -> RpcResponse | RpcError:
    try:
        log.info(
            "JSON-RPC call received",
            extra={
                "event": "rpc_call",
                "method": request.method,
                "pipeline": request.params.pipeline,
                "records": len(request.params.data),
            },
        )
        result = await run_in_threadpool(predict, request.params)
        return RpcResponse(
            jsonrpc="2.0",
            result=result,
            id=request.id,
        )
    except Exception as e:
        log.exception(
            "JSON-RPC call failed",
            extra={"event": "rpc_error", "method": request.method},
        )
        return RpcError(
            jsonrpc="2.0",
            error=Error(code=-32000, message=str(e)),
            id=request.id,
        )


@app.post("/api/v2/rpc")
async def json_rpc_with_metrics(request: RpcRequest) -> RpcResponse | RpcError:
    time_start = time.time()
    response = await json_rpc(request)
    duration = time.time() - time_start

    rpc_request_duration_seconds.labels(method=request.method).observe(duration)

    if isinstance(response, RpcResponse):
        result = response.result

        rpc_requests_total.labels(
            method=request.method, status="success"
        ).inc()

        predictions_total.labels(pipeline=result.pipeline).inc(
            len(result.predictions)
        )

        for p in result.predictions:
            if p.proba is not None:
                for label, proba in p.proba.items():
                    prediction_distribution.labels(
                        pipeline=result.pipeline, label=str(label)
                    ).observe(proba)

        log.info(
            "JSON-RPC call completed",
            extra={
                "event": "rpc_done",
                "method": request.method,
                "pipeline": result.pipeline,
                "predictions": len(result.predictions),
                "duration_ms": round(duration * 1000, 2),
                "status": "success",
            },
        )
    else:
        rpc_requests_total.labels(
            method=request.method, status="error"
        ).inc()

        log.warning(
            "JSON-RPC call completed with error",
            extra={
                "event": "rpc_done",
                "method": request.method,
                "duration_ms": round(duration * 1000, 2),
                "status": "error",
            },
        )

    return response


# Expose Prometheus metrics on /metrics
app.mount("/metrics", make_asgi_app())


if __name__ == "__main__":
    log.info(
        "Starting Credit predictor",
        extra={
            "event": "startup",
            "version": __version__,
            "default_pipeline": PIPELINE_VERSION,
        },
    )
    pipelines[PIPELINE_VERSION]  # precache default pipeline

    import uvicorn
    uvicorn.run(
        "credit_predictor.endpoint:app",
        host="0.0.0.0",
        port=8000,
    )
