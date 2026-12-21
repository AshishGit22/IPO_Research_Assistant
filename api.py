from fastapi import FastAPI

app = FastAPI(title='IPO Research Assistant API')

@app.get("/health")
def health():
    """check that the api is running"""
    return {'status':'ok'}