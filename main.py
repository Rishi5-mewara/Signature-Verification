import os
import io
import base64
import time
import logging

import torch
import uvicorn
from PIL import Image
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from network import SiameseNetwork


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Signature Verification API",
    description="Signature verification using a Siamese Neural Network trained on MCYT-100",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

model = None


def load_model():
    global model
    try:
        model = SiameseNetwork().to(device)

        if os.path.exists("best_model.pth"):
            model.load_state_dict(torch.load("best_model.pth", map_location=device, weights_only=True))
            logger.info("Loaded best_model.pth")
        elif os.path.exists("model_last.pth"):
            model.load_state_dict(torch.load("model_last.pth", map_location=device, weights_only=True))
            logger.info("Loaded model_last.pth")
        else:
            raise FileNotFoundError("No trained model found. Run: python train.py train")

        model.eval()
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False


def open_image(data) -> Image.Image:
    """
    Accept base64 string or file-like object, return grayscale PIL Image.
    """
    if isinstance(data, str):
        if "base64," in data:
            data = data.split("base64,")[1]
        raw = base64.b64decode(data)
        return Image.open(io.BytesIO(raw)).convert("L")
    elif hasattr(data, "read"):
        return Image.open(data).convert("L")
    raise ValueError("Unsupported image format. Provide base64 string or file.")


def run_inference(img1: Image.Image, img2: Image.Image) -> dict:
    """
    Run the Siamese network on two PIL images.

    Returns a dict with:
        is_genuine       bool
        result           "Genuine" | "Forged"
        similarity_score float  (0 = identical, 1 = very different)
        confidence       float  (0 = uncertain, 1 = certain)
        processing_time_ms float
    """
    t0 = time.time()

    t1 = transform(img1).unsqueeze(0).to(device)
    t2 = transform(img2).unsqueeze(0).to(device)

    with torch.no_grad():
        logit      = model(t1, t2)
        score      = torch.sigmoid(logit).item()
        confidence = abs(score - 0.5) * 2

    is_genuine = score < 0.5
    return {
        "is_genuine":          is_genuine,
        "result":              "Genuine" if is_genuine else "Forged",
        "similarity_score":    round(score, 4),
        "confidence":          round(confidence, 4),
        "threshold":           0.5,
        "processing_time_ms":  round((time.time() - t0) * 1000, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "service":      "Signature Verification API",
        "model_loaded": model is not None,
        "device":       str(device),
        "endpoints": {
            "GET  /health":        "Health check",
            "POST /verify-base64": "Verify from base64 strings",
            "POST /verify-files":  "Verify from uploaded files",
            "POST /batch-verify":  "Verify multiple pairs (max 10)",
            "GET  /docs":          "Interactive API docs",
        },
    }


@app.get("/health")
async def health():
    return {
        "status":       "healthy" if model is not None else "model not loaded",
        "model_loaded": model is not None,
        "device":       str(device),
    }


@app.post("/verify-base64")
async def verify_base64(request: dict):
    """
    Verify two signatures provided as base64 strings.

    Request body:
    {
        "image1": "<base64_string>",
        "image2": "<base64_string>"
    }
    """
    if model is None:
        raise HTTPException(503, "Model not loaded.")

    if "image1" not in request or "image2" not in request:
        raise HTTPException(400, "Provide 'image1' and 'image2' as base64 strings.")

    try:
        img1 = open_image(request["image1"])
        img2 = open_image(request["image2"])
    except Exception as e:
        raise HTTPException(400, f"Image decode error: {e}")

    result = run_inference(img1, img2)
    return {"success": True, "result": result}


@app.post("/verify-files")
async def verify_files(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
):
    """
    Verify two signatures uploaded as files (PNG, JPG, BMP).
    """
    if model is None:
        raise HTTPException(503, "Model not loaded.")

    allowed = {"png", "jpg", "jpeg", "bmp"}

    for f in (image1, image2):
        ext = (f.filename or "").rsplit(".", 1)[-1].lower()
        if ext not in allowed:
            raise HTTPException(400, f"File '{f.filename}': unsupported type '{ext}'.")

    try:
        img1 = Image.open(image1.file).convert("L")
        img2 = Image.open(image2.file).convert("L")
    except Exception as e:
        raise HTTPException(400, f"Error opening images: {e}")

    result = run_inference(img1, img2)
    return {
        "success": True,
        "result":  result,
        "files":   {"image1": image1.filename, "image2": image2.filename},
    }


@app.post("/batch-verify")
async def batch_verify(request: dict):
    """
    Verify multiple pairs in one request (max 10).

    Request body:
    {
        "pairs": [
            {"image1": "<base64>", "image2": "<base64>"},
            ...
        ]
    }
    """
    if model is None:
        raise HTTPException(503, "Model not loaded.")

    pairs = request.get("pairs")
    if not pairs:
        raise HTTPException(400, "Provide 'pairs' list.")
    if len(pairs) > 10:
        raise HTTPException(400, "Maximum 10 pairs per request.")

    results = []
    t_total = time.time()

    for i, pair in enumerate(pairs):
        try:
            img1   = open_image(pair["image1"])
            img2   = open_image(pair["image2"])
            result = run_inference(img1, img2)
            results.append({"pair_index": i, "success": True, "result": result})
        except Exception as e:
            results.append({"pair_index": i, "success": False, "error": str(e)})

    total_ms = round((time.time() - t_total) * 1000, 2)
    return {
        "success":               True,
        "total_pairs":           len(pairs),
        "total_processing_ms":   total_ms,
        "avg_ms_per_pair":       round(total_ms / len(pairs), 2),
        "results":               results,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Lifecycle
# ─────────────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    logger.info("Starting Signature Verification API...")
    ok = load_model()
    if ok:
        logger.info("Model loaded successfully. Ready.")
    else:
        logger.warning("Server started but model is not loaded.")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False, log_level="info")