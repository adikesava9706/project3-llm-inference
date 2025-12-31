from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
import torch

app = FastAPI(title="LLM Inference API")

# Use a small model for demo (CPU-friendly)
generator = pipeline("text-generation", model="gpt2", device=-1)

class TextRequest(BaseModel):
    prompt: str
    max_length: int = 50

class TextResponse(BaseModel):
    generated_text: str
    model: str

@app.get("/")
def read_root():
    return {
        "message": "LLM Inference API",
        "model": "GPT-2",
        "status": "running"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "gpu_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }

@app.post("/generate", response_model=TextResponse)
def generate_text(request: TextRequest):
    try:
        result = generator(
            request.prompt,
            max_length=request.max_length,
            num_return_sequences=1,
            temperature=0.7
        )
        return TextResponse(
            generated_text=result[0]["generated_text"],
            model="GPT-2"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
