import pandas as pd
from fastapi import FastAPI, Request
from collections import defaultdict
from credit_predictor.data_manager import load_pipeline
from credit_predictor.version import __version__
from credit_predictor.config import PIPELINE_VERSION
from credit_predictor.data_model import RpcRequest, RpcResponse, RpcError, Result, Prediction, Error

# to save sequence of input columns
ORIGINAL_COLUMNS = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", "emp.var.rate", "cons.price.idx",
    "cons.conf.idx", "euribor3m", "nr.employed",
]
app = FastAPI(title="Bank Marketing Predictor")

pipelines = defaultdict(load_pipeline)

def _record_to_row(record) ->dict:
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

    labels =pipe.predict(X)

    if hasattr(pipe, "predict_proba"):
        probas = pipe.predict_proba(X)
        model = pipe[-1]
        probas =[dict(zip(model.classes_, p)) for p in probas]
    else:
        probas =[None]*len(labels)

    predictions = [
        Prediction(label=int(label), proba=proba)
        for label, proba in zip(labels, probas)
    ]

    return Result(pipeline=params.pipeline, predictions=predictions)

@app.get("/")
async def info():
    return {"status":"ok", "pipeline_version": PIPELINE_VERSION}


@app.post("/api/v2/rpc")
async def json_rpc(request:RpcRequest) -> RpcResponse | RpcError:
    try:
        result = predict(request.params)
        return RpcResponse(
            jsonrpc="2.0",
            result=result,
            id = request.id,
        )
    except Exception as e:
        return RpcError(
            jsonrpc="2.0",
            error= Error(code=32000, message=str(e)),
            id = request.id,
        )

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(
        "credit_predictor.endpoint:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )