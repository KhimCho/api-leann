import os
import shutil
from fastapi import APIRouter, Request, UploadFile, File
import asyncio
router = APIRouter()

# Tạo 1 instance RAG (có thể dùng singleton hoặc DI)

@router.post("/index")
async def add_document(
    request: Request,
    doc: UploadFile = File(..., description="Documents for indexing")
    ):
    """
    Thêm 1 document vào RAG index.
    """
    upload_folder = "data"
    os.makedirs(upload_folder, exist_ok=True)
    filename = doc.filename if doc.filename is not None else "uploaded_file"
    temp_path = os.path.join(upload_folder, filename)
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(doc.file, f)
    rag = request.app.state.rag
    asyncio.create_task(rag.run())
    

