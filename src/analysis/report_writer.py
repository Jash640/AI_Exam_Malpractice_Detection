import json
from pathlib import Path
from datetime import datetime


class ReportWriter:

    def __init__(self, output_dir="outputs/reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_report(self, assessment, video_name="exam_video"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        safe_name = Path(video_name).stem.replace(" ", "_")

        json_path = self.output_dir / (
            f"{safe_name}_report_{timestamp}.json"
        )
        text_path = self.output_dir / (
            f"{safe_name}_report_{timestamp}.txt"
        )

        report = {
            "generated_at": datetime.now().isoformat(
                timespec="seconds"
            ),
            "video_name": video_name,
            **assessment
        }

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)

        self._write_text_report(text_path, report)

        return {
            "json_report": str(json_path),
            "text_report": str(text_path)
        }

    def _write_text_report(self, path, report):
        lines = [
            "=" * 55,
            "       AI EXAMINATION MONITORING REPORT",
            "=" * 55,
            "",
            f"Video: {report['video_name']}",
            f"Generated: {report['generated_at']}",
            f"Risk Score: {report['risk_score']} / 100",
            f"Risk Level: {report['risk_level']}",
            f"Total Incidents: {report['total_incidents']}",
            "",
            "-" * 55,
            "BEHAVIOR BREAKDOWN",
            "-" * 55
        ]

        for behavior, score in report["behavior_breakdown"].items():
            lines.append(f"{behavior}: {score} points")

        lines.extend([
            "",
            "-" * 55,
            "DETECTED INCIDENTS",
            "-" * 55
        ])

        for index, incident in enumerate(report["incidents"], 1):
            lines.extend([
                f"\nIncident {index}",
                f"Behavior: {incident['behavior']}",
                f"Start: {incident['start_time']} seconds",
                f"End: {incident['end_time']} seconds",
                f"Duration: {incident['duration']} seconds",
                f"Detections: {incident['detections']}",
                f"Average Confidence: "
                f"{incident['average_confidence']}"
            ])

        lines.extend([
            "",
            "-" * 55,
            "RECOMMENDATIONS",
            "-" * 55
        ])

        for recommendation in report["recommendations"]:
            lines.append(f"- {recommendation}")

        lines.extend([
            "",
            "-" * 55,
            "IMPORTANT NOTE",
            "-" * 55,
            report["interpretation"],
            "",
            "This report is intended to assist human review.",
            "Automated detections must not be treated as proof",
            "of examination malpractice.",
            "",
            "=" * 55
        ])

        with open(path, "w", encoding="utf-8") as file:
            file.write("\n".join(lines))


if __name__ == "__main__":
    sample_assessment = {
        "risk_score": 35.5,
        "risk_level": "Medium",
        "total_incidents": 1,
        "video_duration": 20,
        "behavior_breakdown": {"mobile_use": 35.5},
        "incidents": [
            {
                "behavior": "mobile_use",
                "start_time": 4.2,
                "end_time": 7.5,
                "duration": 3.3,
                "detections": 30,
                "average_confidence": 0.82
            }
        ],
        "recommendations": [
            "Review the flagged video segments."
        ],
        "interpretation": (
            "This is a screening indicator, not proof of malpractice."
        )
    }

    writer = ReportWriter()
    paths = writer.write_report(sample_assessment)

    print("Reports generated:")
    print(paths)