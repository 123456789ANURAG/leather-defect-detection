"""
Leather Defect Detection â€” FastAPI Backend
==========================================
Serves the trained model via REST API.
Supports:
  POST /predict        â€” image file upload â†’ defect classification
  GET  /health         â€” health check
  GET  /classes        â€” list of supported defect classes

Run:
    uvicorn app:app --reload --port 8000
"""

import os
import io
import json
import base64
import logging
import numpy as np
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, ImageFilter, ImageEnhance

# â”€â”€â”€ LAZY IMPORT TF â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
import tensorflow as tf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("leather-api")

# â”€â”€â”€ CONSTANTS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
IMG_SIZE   = 224
MODEL_PATH = "model/leather_defect_model.h5"
CLASS_JSON = "model/class_names.json"

DEFECT_META = {
    "Healthy": {
        "icon": "âœ…",
        "color": "#22c55e",
        "grade": "A",
        "description": "No visible defects. Premium quality leather suitable for high-end products.",
        "recommendation": "Approve for all product categories including luxury goods.",
    },
    "Scar": {
        "icon": "ðŸ©¹",
        "color": "#f59e0b",
        "grade": "B",
        "description": "Animal-origin scar tissue. Structural integrity intact but affects aesthetics.",
        "recommendation": "Use for mid-grade products or areas with low visibility.",
    },
    "Wrinkle": {
        "icon": "ã€°ï¸",
        "color": "#f97316",
        "grade": "B",
        "description": "Processing-stage surface wrinkles. May affect grain consistency.",
        "recommendation": "Suitable for casual goods and accessories.",
    },
    "Cut": {
        "icon": "âš ï¸",
        "color": "#ef4444",
        "grade": "C",
        "description": "Sharp incision mark. Structural damage detected.",
        "recommendation": "Reject or route to repair. Not suitable for primary surfaces.",
    },
    "Grain_Damage": {
        "icon": "ðŸ”´",
        "color": "#dc2626",
        "grade": "C",
        "description": "Grain layer disruption. Affects surface texture uniformity.",
        "recommendation": "Reject or downgrade. Suitable only for reinforcement materials.",
    },
    "Discoloration": {
        "icon": "ðŸŸ¡",
        "color": "#eab308",
        "grade": "B-",
        "description": "Color variation from norm. Chemical or biological origin.",
        "recommendation": "May be corrected with dyeing. Evaluate case by case.",
    },
}

# Fallback display names (underscored keys â†’ display names)
DISPLAY_NAMES = {
    "Grain_Damage": "Grain Damage",
}

# â”€â”€â”€ APP â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
app = FastAPI(
    title="Leather Defect Detection API",
    description="Deep learning-based automated leather defect recognition & quality grading",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (frontend)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# â”€â”€â”€ MODEL LOADER â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
model     = None
class_map = None  # {0: "Healthy", 1: "Scar", ...}

def load_model_once():
    global model, class_map
    if model is not None:
        return

    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model not found at {MODEL_PATH}. Run train_model.py first!")
        raise RuntimeError("Model not trained yet. Run: python train_model.py")

    logger.info("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    logger.info("Model loaded âœ“")

    if os.path.exists(CLASS_JSON):
        with open(CLASS_JSON) as f:
            raw = json.load(f)
        class_map = {int(k): v for k, v in raw.items()}
    else:
        # fallback ordering
        class_map = {
            0: "Healthy", 1: "Scar", 2: "Wrinkle",
            3: "Cut", 4: "Grain_Damage", 5: "Discoloration",
        }
    logger.info(f"Classes: {class_map}")


# â”€â”€â”€ IMAGE PREPROCESSING â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Preprocess image bytes to model input tensor."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Enhance contrast slightly (mimics tannery illumination correction)
    img = ImageEnhance.Contrast(img).enhance(1.1)
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# â”€â”€â”€ ROUTES â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.on_event("startup")
async def startup():
    try:
        load_model_once()
    except RuntimeError as e:
        logger.warning(str(e))


@app.get("/", response_class=HTMLResponse)
async def root():
    # Serve frontend HTML
    if os.path.exists("static/index.html"):
        try:
            with open("static/index.html", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())
        except UnicodeDecodeError:
            with open("static/index.html", encoding="latin-1") as f:
                return HTMLResponse(content=f.read())
    return HTMLResponse("<h2>Leather Defect API running. Open /docs for API reference.</h2>")


@app.get("/health")
async def health():
    return {
        "status":      "ok",
        "model_loaded": model is not None,
        "classes":     list(class_map.values()) if class_map else [],
    }


@app.get("/classes")
async def get_classes():
    if class_map is None:
        load_model_once()
    result = []
    for idx, raw_name in class_map.items():
        display = DISPLAY_NAMES.get(raw_name, raw_name)
        meta    = DEFECT_META.get(raw_name, {})
        result.append({
            "id":          idx,
            "name":        display,
            "key":         raw_name,
            "grade":       meta.get("grade", "N/A"),
            "color":       meta.get("color", "#888"),
            "icon":        meta.get("icon", "â“"),
            "description": meta.get("description", ""),
        })
    return result


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Classify a leather surface image.
    Returns top-3 predictions with confidence scores and quality grade.
    """
    try:
        load_model_once()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG/PNG/WEBP)")

    image_bytes = await file.read()
    if len(image_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 20MB)")

    try:
        tensor = preprocess_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")

    # Run inference
    probs   = model.predict(tensor, verbose=0)[0]
    top3_idx = np.argsort(probs)[::-1][:3]

    predictions = []
    for idx in top3_idx:
        raw_name = class_map.get(idx, f"class_{idx}")
        display  = DISPLAY_NAMES.get(raw_name, raw_name)
        meta     = DEFECT_META.get(raw_name, {})
        predictions.append({
            "class_id":      int(idx),
            "class_name":    display,
            "confidence":    float(probs[idx]),
            "confidence_pct": f"{probs[idx]*100:.1f}%",
            "grade":         meta.get("grade", "N/A"),
            "color":         meta.get("color", "#888"),
            "icon":          meta.get("icon", "â“"),
            "description":   meta.get("description", ""),
            "recommendation":meta.get("recommendation", ""),
        })

    top     = predictions[0]
    all_preds = [
        {"class_name": DISPLAY_NAMES.get(class_map.get(i, ""), class_map.get(i, "")),
         "confidence": float(probs[i])}
        for i in range(len(probs))
    ]

    # Encode thumbnail for display
    img_thumb = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_thumb.thumbnail((300, 300))
    buf = io.BytesIO()
    img_thumb.save(buf, format="JPEG", quality=80)
    thumbnail_b64 = base64.b64encode(buf.getvalue()).decode()

    return JSONResponse({
        "top_prediction":  top,
        "all_predictions": predictions,
        "confidence_all":  all_preds,
        "quality_grade":   top["grade"],
        "thumbnail":       thumbnail_b64,
        "filename":        file.filename,
    })

