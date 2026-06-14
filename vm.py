import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import os

class AirCanvasMac:
    def __init__(self):
        # Load model
        model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
        base_options = python.BaseOptions(model_asset_path=model_path)

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7
        )

        self.detector = vision.HandLandmarker.create_from_options(options)

        # Drawing
        self.canvas = None
        self.prev_point = None
        self.color = (255, 0, 0)
        self.brush = 8
        self.eraser = 40
        self.mode = "pen"

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap = cv2.VideoCapture(1)

        print("🎨 Air Canvas running on macOS (Press Q to quit)")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            if self.canvas is None:
                self.canvas = np.zeros((h, w, 3), dtype=np.uint8)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            result = self.detector.detect(mp_image)

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                index_tip = lm[8]
                x, y = int(index_tip.x * w), int(index_tip.y * h)
                point = (x, y)

                cv2.circle(frame, point, 10, (0, 255, 0), -1)

                if self.prev_point is None:
                    self.prev_point = point

                if self.mode == "pen":
                    cv2.line(self.canvas, self.prev_point, point, self.color, self.brush)
                else:
                    cv2.line(self.canvas, self.prev_point, point, (0, 0, 0), self.eraser)

                self.prev_point = point
            else:
                self.prev_point = None

            # Merge canvas
            gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
            _, inv = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY_INV)
            inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
            frame = cv2.bitwise_and(frame, inv)
            frame = cv2.bitwise_or(frame, self.canvas)

            cv2.putText(frame, "D:Pen  E:Eraser  C:Clear  Q:Quit",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            cv2.imshow("Air Canvas (Mac + MediaPipe Tasks)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                self.mode = "pen"
            elif key == ord('e'):
                self.mode = "eraser"
            elif key == ord('c'):
                self.canvas[:] = 0

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = AirCanvasMac()
    app.run()
