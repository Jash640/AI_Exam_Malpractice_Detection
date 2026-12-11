
from collections import defaultdict


class TemporalAnalyzer:

    def __init__(self, merge_gap=2.0):
        self.merge_gap = merge_gap
        self.events = []

    def add_detection(self, timestamp, behavior, confidence):

        self.events.append({
            "timestamp": round(float(timestamp), 2),
            "behavior": str(behavior),
            "confidence": round(float(confidence), 3)
        })

    def analyze(self):

        grouped = defaultdict(list)

        for event in sorted(self.events, key=lambda x: x["timestamp"]):
            grouped[event["behavior"]].append(event)

        incidents = []

        for behavior, detections in grouped.items():

            current = None

            for detection in detections:

                timestamp = detection["timestamp"]

                if current is None:
                    current = {
                        "behavior": behavior,
                        "start_time": timestamp,
                        "end_time": timestamp,
                        "detections": 1,
                        "confidences": [detection["confidence"]]
                    }

                elif timestamp - current["end_time"] <= self.merge_gap:

                    current["end_time"] = timestamp
                    current["detections"] += 1
                    current["confidences"].append(
                        detection["confidence"]
                    )

                else:
                    incidents.append(self._finalize(current))

                    current = {
                        "behavior": behavior,
                        "start_time": timestamp,
                        "end_time": timestamp,
                        "detections": 1,
                        "confidences": [detection["confidence"]]
                    }

            if current is not None:
                incidents.append(self._finalize(current))

        return sorted(incidents, key=lambda x: x["start_time"])

    @staticmethod
    def _finalize(event):

        return {
            "behavior": event["behavior"],
            "start_time": event["start_time"],
            "end_time": event["end_time"],
            "duration": round(
                event["end_time"] - event["start_time"], 2
            ),
            "detections": event["detections"],
            "average_confidence": round(
                sum(event["confidences"]) /
                len(event["confidences"]), 3
            )
        }


if __name__ == "__main__":

    analyzer = TemporalAnalyzer(merge_gap=2.0)

    sample_detections = [
        (4.27, "mobile_use", 0.29),
        (4.30, "mobile_use", 0.42),
        (4.34, "mobile_use", 0.29),
        (7.84, "hand_move", 0.27),
        (8.54, "hand_move", 0.27),
        (8.68, "mobile_use", 0.29),
        (9.34, "hand_move", 0.29),
        (9.38, "hand_move", 0.33)
    ]

    for timestamp, behavior, confidence in sample_detections:
        analyzer.add_detection(timestamp, behavior, confidence)

    results = analyzer.analyze()

    print("\nTEMPORAL ANALYSIS RESULTS\n")

    for event in results:
        print(event)
