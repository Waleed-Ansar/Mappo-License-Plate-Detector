from pydantic import BaseModel
from typing import Optional
from fastapi import File, UploadFile


class API_Response_Model(BaseModel):
    success: bool = False
    number: Optional[str] = None
    error: Optional[str] = None
