import os
import io
import json
import random
import numpy as np
from PIL import Image
from tensorflow import keras
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Chest X-Ray Pneumonia Classifier API",
    description="API for classifying chest X-Ray images as NORMAL or PNEUMONIA using a deep learning CNN model.",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _cfg_path(env_var, *parts):
    return os.environ.get(env_var) or os.path.join(BASE_DIR, *parts)


MODEL_PATH = _cfg_path("MODEL_PATH", "outputs", "chest_xray_cnn.keras")
META_PATH = _cfg_path("META_PATH", "outputs", "model_meta.json")
DATASET_PATH = _cfg_path("DATASET_PATH", "dataset")
STATIC_DIR = _cfg_path("STATIC_DIR", "static")
IMAGE_SIZE = (128, 128)

DECISION_THRESHOLD = 0.5

XRAY_COLOR_THRESHOLD = 12.0

model = None
if os.path.exists(MODEL_PATH):
    try:
        print(f"Loading Keras model from {MODEL_PATH}...")
        model = keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print(f"WARNING: Model file not found at {MODEL_PATH}")

if os.path.exists(META_PATH):
    try:
        with open(META_PATH) as f:
            meta = json.load(f)
        DECISION_THRESHOLD = round(float(meta.get("threshold", DECISION_THRESHOLD)), 4)
        print(f"Using decision threshold {DECISION_THRESHOLD:.3f} from {META_PATH}")
    except Exception as e:
        print(f"Could not read model meta ({e}); using default threshold {DECISION_THRESHOLD}")


def xray_colorfulness(image: Image.Image) -> float:
    arr = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    spread = (np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0
    return float(spread.mean())

@app.post("/api/predict")
async def predict_image(file: UploadFile = File(...)):
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded on the server.")

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        rgb = image.convert("RGB")

        colorfulness = xray_colorfulness(rgb)
        if colorfulness > XRAY_COLOR_THRESHOLD:
            return {
                "filename": file.filename,
                "prediction": "NOT_XRAY",
                "confidence": 0.0,
                "probability": None,
                "threshold": DECISION_THRESHOLD,
                "reason": "The uploaded image does not look like a chest X-ray "
                          "(it contains color). Please upload a frontal chest "
                          "radiograph.",
                "colorfulness": round(colorfulness, 2),
            }

        resized = rgb.resize(IMAGE_SIZE)

        img_array = np.array(resized, dtype=np.float32)

        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)
        probability = float(prediction[0][0])

        if probability >= DECISION_THRESHOLD:
            label = "PNEUMONIA"
            span = max(1.0 - DECISION_THRESHOLD, 1e-6)
            confidence = 50.0 + 50.0 * (probability - DECISION_THRESHOLD) / span
        else:
            label = "NORMAL"
            span = max(DECISION_THRESHOLD, 1e-6)
            confidence = 50.0 + 50.0 * (DECISION_THRESHOLD - probability) / span

        return {
            "filename": file.filename,
            "prediction": label,
            "confidence": round(confidence, 2),
            "probability": round(probability, 4),
            "threshold": DECISION_THRESHOLD,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/api/samples")
def get_samples():
    test_dir = os.path.join(DATASET_PATH, "test")
    normal_dir = os.path.join(test_dir, "NORMAL")
    pneumonia_dir = os.path.join(test_dir, "PNEUMONIA")

    samples = {"NORMAL": [], "PNEUMONIA": []}

    try:
        if os.path.exists(normal_dir):
            files = [f for f in os.listdir(normal_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            chosen = random.sample(files, min(3, len(files)))
            samples["NORMAL"] = [f"/samples-data/test/NORMAL/{f}" for f in chosen]

        if os.path.exists(pneumonia_dir):
            files = [f for f in os.listdir(pneumonia_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            chosen = random.sample(files, min(3, len(files)))
            samples["PNEUMONIA"] = [f"/samples-data/test/PNEUMONIA/{f}" for f in chosen]
    except Exception as e:
        print(f"Error fetching sample file list: {e}")

    return samples

if os.path.exists(DATASET_PATH):
    app.mount("/samples-data", StaticFiles(directory=DATASET_PATH), name="samples-data")

os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    reload = os.environ.get("RELOAD", "1") == "1"
    uvicorn.run("app:app" if reload else app, host=host, port=port, reload=reload)
