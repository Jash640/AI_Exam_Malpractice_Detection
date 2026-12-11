
import argparse
import cv2
from pathlib import Path

from src.vision.video_detector import VideoDetector
from src.analysis.risk_assessor import RiskAssessor
from src.analysis.report_writer import ReportWriter


def get_video_duration(video_path):
    """Read video duration in seconds."""
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()

    if fps <= 0:
        raise ValueError("Invalid video FPS.")

    return round(frames / fps, 2)


def main():
    parser = argparse.ArgumentParser(
        description="AI Examination Malpractice Detection System"
    )

    parser.add_argument(
        "--video",
        default="data/videos/exam_video.mp4",
        help="Path to the examination video"
    )

    args = parser.parse_args()
    video_path = Path(args.video)

    if not video_path.exists():
        print(f"ERROR: Video not found: {video_path}")
        return

    print("\n" + "=" * 55)
    print(" AI EXAMINATION MALPRACTICE DETECTION SYSTEM")
    print("=" * 55)

    try:
        # 1. Get video information
        duration = get_video_duration(video_path)

        print(f"\nVideo: {video_path.name}")
        print(f"Duration: {duration} seconds")

        # 2. Detect behaviors and group temporal incidents
        print("\n[1/4] Running YOLO behavior detection...")

        detector = VideoDetector(
            model_path="models/best.pt",
            confidence=0.25
        )

        incidents = detector.detect_video(str(video_path))

        # 3. Calculate risk score
        print("\n[2/4] Calculating risk assessment...")

        assessor = RiskAssessor()
        assessment = assessor.assess(
            incidents,
            video_duration=duration
        )

        print("\nRISK ASSESSMENT")
        print("-" * 40)
        print(f"Risk Score : {assessment['risk_score']} / 100")
        print(f"Risk Level : {assessment['risk_level']}")
        print(f"Incidents  : {assessment['total_incidents']}")

        # 4. Generate reports
        print("\n[3/4] Generating examination reports...")

        writer = ReportWriter()
        report_paths = writer.write_report(
            assessment,
            video_name=video_path.name
        )

        print("\n[4/4] Processing completed successfully.")

        print("\nREPORT FILES")
        print("-" * 40)
        print("JSON:", report_paths["json_report"])
        print("TXT :", report_paths["text_report"])

        print("\nBEHAVIOR BREAKDOWN")
        print("-" * 40)

        if assessment["behavior_breakdown"]:
            for behavior, score in assessment[
                "behavior_breakdown"
            ].items():
                print(f"{behavior}: {score} points")
        else:
            print("No behavior incidents detected.")

        print("\n" + "=" * 55)
        print("EXAMINATION VIDEO ANALYSIS COMPLETED")
        print("=" * 55)

        print("\nNote: Automated detections are screening indicators.")
        print("Human review is required before making any decision.")

    except Exception as error:
        print(f"\nERROR: {error}")
        raise


if __name__ == "__main__":
    main()
