from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str = Field(..., description="Unique identifier for the uploaded document.")
    document_name: str = Field(..., description="Name of the uploaded PDF file.")
    message: str = Field(..., description="Status message confirming successful upload.")
