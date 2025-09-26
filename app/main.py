from fastapi import FastAPI
from pydantic import BaseModel
from app.rag.rag import build_retriever

app = FastAPI()
qa = build_retriever()

class QueryIn(BaseModel):
    query: str

@app.post("/query")
def do_query(payload: QueryIn):
    res = qa({"query": payload.query})
    return {"answer": res.get("result"), "sources": [d.metadata for d in res.get("source_documents", [])]}
