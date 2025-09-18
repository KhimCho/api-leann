from fastapi import FastAPI
from src.models import DocumentRAG
from src.routers import index, query

rag = DocumentRAG()

app = FastAPI(title="API with LEANN")
app.state.rag = rag
app.include_router(query.router, prefix="/v1", tags=["Query"])
app.include_router(index.router, prefix="/v1", tags=["Indexing"])
# Health check
@app.get("/health")
def health_check():
    return {"status": "ok"}

