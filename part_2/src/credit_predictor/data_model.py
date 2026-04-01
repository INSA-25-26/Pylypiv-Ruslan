from pydantic import BaseModel
from typing import Literal, Dict, List
from credit_predictor.config import PIPELINE_VERSION

# class Record(BaseModel):
#


class Record(BaseModel):
    age : int
    job:str
    marital:str
    education:str
    housing:str
    loan:str
    contact:str
    month:str
    day_of_week:str
    poutcome: str
    campaign:int
    pdays:int
    previous:int
    emp_var_rate:float
    cons_price_idx:float
    cons_conf_idx:float
    euribor3m: float
    nr_employed: float


class Params(BaseModel):
    data: List[Record]
    pipeline: str = PIPELINE_VERSION

class Prediction(BaseModel):
    label:str|int
    proba : Dict[str|int, float] | None = None

class Result(BaseModel):
    predictions : List[Prediction]
    pipeline: str

class Error(BaseModel):
    code:int
    message:str
    data: dict | None=None

class RpcRequest(BaseModel):
    jsonrpc: Literal["2.0"]
    method: Literal["pipeline/predict", "pipeline/predict_proba"]
    params: Params
    id: int | None=None

class RpcResponse(BaseModel):
    jsonrpc: Literal["2.0"]
    result: Result
    id: int| None=None

class RpcError(BaseModel):
    jsonrpc: Literal["2.0"]
    error:Error
    id: int | None=None
