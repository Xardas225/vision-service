from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import io
from .models import ModelLoader
from .schemas import DetectionResponse, DetectedObject

app = FastAPI(title="Food Recognition Service")
model_loader = ModelLoader()

FOOD_CLASSES = {
    47: "apple", 49: "banana", 50: "orange", 51: "broccoli",
    52: "carrot", 53: "hot dog", 54: "pizza", 55: "donut",
    56: "cake",  # и т.д. — можно расширить под свой датасет
}

@app.post("/detect", response_model=DetectionResponse)
async def detect_food(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file")

    results = model_loader.predict(image, conf_threshold=0.5)

    detected = []
    if results.boxes is not None:
        for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
            class_id = int(cls)
            if class_id in FOOD_CLASSES: 
                detected.append(
                    DetectedObject(
                        label=FOOD_CLASSES[class_id],
                        confidence=float(conf),
                        bbox=box.tolist()
                    )
                )

    return DetectionResponse(success=True, objects=detected)

@app.get("/health")
async def health():
    return {"status": "ok"}