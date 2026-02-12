from pydantic import BaseModel
from typing import List

class DetectedObject(BaseModel):
    label: str
    confidence: float
    bbox: List[float]   # [x1, y1, x2, y2]

class DetectionResponse(BaseModel):
    success: bool
    objects: List[DetectedObject]
    message: str = ""