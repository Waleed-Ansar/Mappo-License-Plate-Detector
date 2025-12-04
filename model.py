from pydantic import BaseModel
from typing import Optional


class API_Response_Model(BaseModel):
    success: bool = False
    number: Optional[str] = None
    error: Optional[str] = None

