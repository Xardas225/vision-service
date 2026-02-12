from ultralytics import YOLO

class ModelLoader:
    _instance = None
    model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.model = YOLO("yolov8n.pt")
        return cls._instance

    def predict(self, image, conf_threshold=0.5):
        results = self.model(image, conf=conf_threshold)
        return results[0]