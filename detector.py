import os
from ultralytics import YOLO


class YOLODetector:
    """Wrapper class for the YOLOv8 Object Detector running on CPU."""

    def __init__(self, model_name="yolov8n.pt", conf_threshold=0.5, imgsz=640):
        """Initialize the YOLO model and parameters.

        Args:
            model_name (str): Name of the pre-trained weights file.
            conf_threshold (float): Minimum confidence threshold to keep a
              detection.
            imgsz (int): Target image resolution for model input (default: 640).
        """
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

        # Ensure the model directory exists
        model_dir = "model"
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)

        model_path = os.path.join(model_dir, model_name)

        print(
            f"[INFO] Loading YOLOv8 model '{model_name}' (saving to '{model_path}')..."
        )

        # Loading model (will auto-download to model_path if not present)
        # Note: YOLO() will search locally, download, or resolve path automatically.
        self.model = YOLO(model_path)
        print("[INFO] YOLOv8 model loaded successfully.")

    def detect(self, frame):
        """Perform object detection on a single frame.

        Args:
            frame: OpenCV image frame (BGR format).

        Returns:
            list: List of detections where each detection is a dictionary:
                  {
                      "box": [x1, y1, x2, y2],  # integers
                      "conf": confidence,        # float
                      "class_id": class_id,      # int
                      "label": class_name        # str
                  }
        """
        # Run inference on CPU with specified imgsz and verbosity off
        results = self.model(frame, imgsz=self.imgsz, device="cpu", verbose=False)

        detections = []
        if not results:
            return detections

        # Extract info from the first result (since we pass single frame)
        result = results[0]
        boxes = result.boxes

        for box in boxes:
            confidence = float(box.conf[0])

            # Filter out low-confidence detections
            if confidence < self.conf_threshold:
                continue

            # Bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # Class index and label
            class_id = int(box.cls[0])
            label = self.model.names[class_id]

            detections.append(
                {
                    "box": [x1, y1, x2, y2],
                    "conf": confidence,
                    "class_id": class_id,
                    "label": label,
                }
            )

        return detections
