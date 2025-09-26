from fastapi import FastAPI
from pydantic import BaseModel

# Initialize FastAPI app
app = FastAPI(title="IntelliCourse API")

# Remove or comment out these lines:
# from app import retriever, qa_chain

# For now, set placeholders so the endpoints work
retriever = None
qa_chain = None

# Request body model
class QueryRequest(BaseModel):
    query: str

# Root endpoint
@app.get("/")
def read_root():
    return {"message": "Hello, IntelliCourse is running!"}

# Example query endpoint
@app.post("/ask")
def ask_question(request: QueryRequest):
    # Placeholder response
    answer = f"Received query: {request.query} (RAG backend not set up yet)"
    return {"answer": answer}
