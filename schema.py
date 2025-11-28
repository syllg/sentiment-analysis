from typing import List

from pydantic import BaseModel


class SentimentRequest(BaseModel):
    text: str


class SentimentBatchRequest(BaseModel):
    texts: List[str]


class SentimentResult(BaseModel):
    text: str
    cleaned: str
    scored_clause: str
    label: str
    score: float

