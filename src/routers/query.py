import os
import shutil
from fastapi import APIRouter, Request, UploadFile, File
import asyncio
router = APIRouter()

# Tạo 1 instance RAG (có thể dùng singleton hoặc DI)

@router.post("/query")
async def query_rag(
    request: Request,
    index_path: str = "default_index/test_doc_files.leann",
    query: str | None = None,
    ):
    """
    query RAG với 1 câu hỏi.
    """
    rag = request.app.state.rag
    response = await rag.query(index_path, query)
    return response
    

