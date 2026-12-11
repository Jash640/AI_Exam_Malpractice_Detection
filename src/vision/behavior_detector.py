
import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class BehaviorDetector:

    def __init__(self, model_path="models/mediapipe/face_landmarker.task"):

        base_options = python.BaseOptions(
            model_asset_path=model_path
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False
        )

        self.detector = vision.FaceLandmarker.create_from_options(
            options
        )

        # Approximate 3D reference face points
        self.model_points = np.array([
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -330.0, -65.0),     # Chin
            (-225.0, 170.0, -135.0),  # Left eye corner
            (225.0, 170.0, -135.0),   # Right eye corner
            (-150.0, -150.0, -125.0), # Left mouth corner
            (150.0, -150.0, -125.0)   # Right mouth corner
        ], dtype=np.float64)

        self.landmark_indices = [
            1, 152, 33, 263, 61, 291
        ]

        print("MediaPipe Head Pose Detector Initialized")

    def analyze_frame(self, frame, timestamp_ms):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = self.detector.detect_for_video(
            image,
            timestamp_ms
        )

        if not result.face_landmarks:
            return {
                "face_present": False,
                "yaw": None,
                "pitch": None,
                "roll": None
            }

        height, width = frame.shape[:2]

        landmarks = result.face_landmarks[0]

        image_points = np.array([
            (
                landmarks[index].x * width,
                landmarks[index].y * height
            )
            for index in self.landmark_indices
        ], dtype=np.float64)

        focal_length = width
        center = (width / 2, height / 2)

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion = np.zeros((4, 1), dtype=np.float64)

        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return {
                "face_present": True,
                "yaw": None,
                "pitch": None,
                "roll": None
            }

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        angles = cv2.RQDecomp3x3(rotation_matrix)[0]

        pitch = float(angles[0])
        yaw = float(angles[1])
        roll = float(angles[2])

        return {
            "face_present": True,
            "yaw": round(yaw, 2),
            "pitch": round(pitch, 2),
            "roll": round(roll, 2)
        }

    def close(self):
        self.detector.close()


if __name__ == "__main__":

    detector = BehaviorDetector()

    cap = cv2.VideoCapture(
        "data/videos/exam_video.mp4"
    )

    if not cap.isOpened():
        detector.close()
        raise ValueError("Cannot open examination video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        detector.close()
        raise ValueError("Invalid video FPS")

    frame_index = 0

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            timestamp_ms = int(frame_index * 1000 / fps)

            result = detector.analyze_frame(
                frame,
                timestamp_ms
            )

            print(
                f"Frame {frame_index} | "
                f"Time {timestamp_ms} ms | "
                f"{result}"
            )

            cv2.imshow("Head Pose Analysis", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_index += 1

    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
