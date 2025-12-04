from fastapi import APIRouter, FastAPI
from api import API
import uvicorn


app = FastAPI()
router = APIRouter()
api = API()

router.include_router(api.router)

app.include_router(router, prefix='/ocr')

@app.get("/health")
async def health_check():
    return {"Health": "OK"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="localhost", port=8000, reload=True)
