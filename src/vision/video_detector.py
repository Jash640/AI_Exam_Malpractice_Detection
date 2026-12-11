import cv2
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

from ultralytics import YOLO
from src.analysis.temporal_analyzer import TemporalAnalyzer


class VideoDetector:

    def __init__(self, model_path="models/best.pt", confidence=0.25):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.analyzer = TemporalAnalyzer(merge_gap=2.0)
        self.last_output_path = None

        print("YOLO11n Video Detector Initialized")
        print("Classes:", self.model.names)

    def detect_video(
        self,
        video_path,
        show_window=False,
        output_path=None
    ):
        video_path = Path(video_path)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0:
            fps = 25.0

        if output_path is None:
            output_dir = Path("outputs/video_predictions")
            output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = output_dir / (
                f"{video_path.stem}_annotated_{timestamp}.mp4"
            )
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create annotated video.")

        self.analyzer = TemporalAnalyzer(merge_gap=2.0)

        print("\nProcessing video...")
        print("FPS:", fps)
        print("Frames:", total_frames)
        print("Output:", output_path)

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                timestamp = cap.get(
                    cv2.CAP_PROP_POS_MSEC
                ) / 1000.0

                results = self.model.predict(
                    frame,
                    conf=self.confidence,
                    verbose=False
                )

                annotated_frame = results[0].plot()

                for box in results[0].boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    behavior = self.model.names[class_id]

                    self.analyzer.add_detection(
                        timestamp,
                        behavior,
                        confidence
                    )

                # Save every annotated frame.
                writer.write(annotated_frame)

                if show_window:
                    cv2.imshow(
                        "Examination Behavior Detection",
                        annotated_frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("Processing stopped by user.")
                        break

        finally:
            cap.release()
            writer.release()

            if show_window:
                cv2.destroyAllWindows()

        self.last_output_path = str(output_path)

        # Convert to browser-friendly H.264 when FFmpeg is available.
        ffmpeg = shutil.which("ffmpeg")

        if ffmpeg:
            h264_path = output_path.with_name(
                output_path.stem + "_h264.mp4"
            )

            try:
                subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-i", str(output_path),
                        "-vcodec", "libx264",
                        "-pix_fmt", "yuv420p",
                        "-acodec", "aac",
                        "-movflags", "+faststart",
                        str(h264_path)
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )

                h264_path.replace(output_path)

            except (subprocess.CalledProcessError, OSError):
                if h264_path.exists():
                    h264_path.unlink()

        incidents = self.analyzer.analyze()

        print("\nFINAL TEMPORAL ANALYSIS")
        for incident in incidents:
            print(incident)

        print("\nAnnotated video saved:", self.last_output_path)

        return incidents


if __name__ == "__main__":
    detector = VideoDetector()

    incidents = detector.detect_video(
        "data/videos/exam_video.mp4",
        show_window=True
    )

    print("Annotated video:", detector.last_output_path)