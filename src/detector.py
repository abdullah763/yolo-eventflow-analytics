import supervision as sv
from ultralytics import YOLO


class PersonDetector:
    def __init__(self, model_name, confidence=0.35, classes=None):
        self.model = YOLO(model_name)
        self.confidence = confidence
        self.classes = classes or [0]

    def detect(self, frame):
        results = self.model.predict(
            frame,
            conf=self.confidence,
            classes=self.classes,
            verbose=False,
        )[0]
        return sv.Detections.from_ultralytics(results)
