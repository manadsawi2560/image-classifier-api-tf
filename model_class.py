import io
import base64
from typing import List


import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import (
EfficientNetB0,
preprocess_input,
decode_predictions,
)

def load_model():
#โหลด EfficientNetB0 (pretrained ImageNet) และคืนขนาดอินพุตที่ต้องใช้
    model = EfficientNetB0(weights="imagenet")
    input_size = (224, 224)
    return model, input_size

def _pil_from_bytes(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return image

def _pil_from_base64(b64_str: str) -> Image.Image:
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    data = base64.b64decode(b64_str)
    return _pil_from_bytes(data)

def read_image_from_request(req) -> Image.Image:
    # multipart/form-data (key: "file")
    if req.files and "file" in req.files:
        f = req.files["file"]
        return _pil_from_bytes(f.read())

    # JSON base64 (key: "image_base64")
    js = req.get_json(silent=True) or {}
    if isinstance(js, dict) and js.get("image_base64"):
        return _pil_from_base64(js["image_base64"])

    return None


def _prepare_tensor(image: Image.Image, input_size=(224, 224)) -> np.ndarray:
    img = image.resize(input_size)
    arr = np.array(img).astype("float32")
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return arr

def predict_topk(model, image: Image.Image, input_size=(224, 224), topk: int = 5):
    x = _prepare_tensor(image, input_size)
    preds = model.predict(x)
    decoded = decode_predictions(preds, top=topk)[0]
    results = []
    for (_id, label, score) in decoded:
        results.append({
        "label": label,
        "score": float(score),
        "imagenet_id": _id,
        })
    return results