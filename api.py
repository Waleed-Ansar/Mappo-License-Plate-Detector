from fastapi import APIRouter, UploadFile, File
from model import API_Response_Model
from service import NumberPlateReader
import numpy as np
import cv2


class API():
    def __init__(self):
        self.router = APIRouter()
        self.register_routes()
        self.NPR = NumberPlateReader()
    
    def register_routes(self):
        @self.router.post("/upload", response_model=API_Response_Model)
        async def main(file: UploadFile = File(...)):
            response = API_Response_Model()

            try:
                file_bytes = await file.read()
                npimg = np.frombuffer(file_bytes, dtype=np.uint8)
                image = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
                result = await self.NPR.recognize_plate(image)
                
                if result == None:
                    response.success = False
                    response.number = None
                    response.error = "Invalid or more than one license plate"
                
                elif result:
                    response.success = True
                    response.number = result
                
                return response

            except Exception as e:
                response.success = False
                response.number = None
                response.error = str(e)
                return response

        @self.router.get("/health")
        async def health_check():
            return {"Health": "OK"}
