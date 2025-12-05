from fastapi import APIRouter, UploadFile, File
from model import API_Response_Model
from service import NumberPlateReader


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
                image = await file.read()
                result = await self.NPR.read_number_plate(image)
                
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
