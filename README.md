# Chest X-Ray Analysis

AI-powered chest X-ray pneumonia detection using a deep learning CNN model built with TensorFlow/Keras, served via a FastAPI backend with a built-in frontend.

## Features

- Classifies chest X-rays as **NORMAL** or **PNEUMONIA**
- Rejects non-X-ray images using a colorfulness gate
- Tuned decision threshold loaded from `outputs/model_meta.json`
- Sample gallery from the test dataset for quick testing
- Fully containerised with Docker

## Project Structure

```
x_ray_backend/
├── app.py              # FastAPI application
├── requirements.txt    # Python dependencies
├── Dockerfile
├── outputs/
│   ├── chest_xray_cnn.keras   # Trained model
│   └── model_meta.json        # Decision threshold
├── static/             # Frontend (HTML/CSS/JS)
└── dataset/            # Test images (not tracked in git)
```

## Running Locally

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8000`.

## Running with Docker

```bash
docker build -t chest-xray .
docker run -p 8000:8000 chest-xray
```

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Upload an image and get a prediction |
| GET | `/api/samples` | Returns URLs of test-set sample images |

### Predict response

```json
{
  "filename": "scan.jpg",
  "prediction": "PNEUMONIA",
  "confidence": 87.4,
  "probability": 0.9121,
  "threshold": 0.7234
}
```

## Model

Trained on the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia) dataset. Input size: 128×128 RGB. The decision threshold is optimised post-training and stored in `model_meta.json`.

## Built by Abhishek
