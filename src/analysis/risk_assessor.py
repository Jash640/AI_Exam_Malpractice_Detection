class RiskAssessor:

    BEHAVIOR_WEIGHTS = {
        "mobile_use": 70,
        "side_watching": 50,
        "eye_movement": 30,
        "hand_move": 20,
        "mouth_open": 5
    }

    def assess(self, incidents, video_duration=None):

        if not isinstance(incidents, list):
            raise TypeError("incidents must be a list")

        if video_duration is None:
            video_duration = max(
                (float(i.get("end_time", 0)) for i in incidents),
                default=0
            )

        video_duration = max(float(video_duration), 0.001)

        grouped = {}

        for incident in incidents:
            behavior = incident.get("behavior", "unknown")

            duration = max(
                0.0,
                float(incident.get("duration", 0))
            )

            confidence = max(
                0.0,
                min(1.0, float(
                    incident.get("average_confidence", 0)
                ))
            )

            if behavior not in grouped:
                grouped[behavior] = {
                    "duration": 0.0,
                    "confidence_total": 0.0,
                    "episodes": 0,
                    "detections": 0
                }

            item = grouped[behavior]

            item["duration"] += duration
            item["confidence_total"] += confidence * duration
            item["episodes"] += 1
            item["detections"] += int(
                incident.get("detections", 0)
            )

        behavior_breakdown = {}
        behavior_coverage = {}
        behavior_confidence = {}

        for behavior, item in grouped.items():

            coverage = min(
                item["duration"] / video_duration,
                1.0
            )

            average_confidence = (
                item["confidence_total"] / item["duration"]
                if item["duration"] > 0
                else 0
            )

            episodes = item["episodes"]

            # A small bonus for repeated separate episodes.
            repetition_factor = 1 + min(
                0.15 * max(episodes - 1, 0),
                0.30
            )

            weight = self.BEHAVIOR_WEIGHTS.get(
                behavior, 10
            )

            score = (
                weight
                * (coverage ** 0.5)
                * (0.7 + 0.3 * average_confidence)
                * repetition_factor
            )

            behavior_breakdown[behavior] = round(score, 2)
            behavior_coverage[behavior] = coverage
            behavior_confidence[behavior] = average_confidence

        total_score = sum(behavior_breakdown.values())

        # Combined behavior indicators.
        combination_bonus = 0

        mobile = behavior_coverage.get("mobile_use", 0)
        side = behavior_coverage.get("side_watching", 0)
        hand = behavior_coverage.get("hand_move", 0)

        if mobile >= 0.10 and side >= 0.10:
            combination_bonus += 12

        if mobile >= 0.10 and hand >= 0.10:
            combination_bonus += 5

        if side >= 0.10 and hand >= 0.10:
            combination_bonus += 4

        total_score += combination_bonus
        risk_score = round(min(total_score, 100), 2)

        if risk_score < 20:
            risk_level = "Low"
        elif risk_score < 50:
            risk_level = "Medium"
        else:
            risk_level = "High"

        recommendations = self._recommendations(
            risk_level,
            grouped
        )

        if combination_bonus:
            recommendations.append(
                "Multiple behavior indicators occurred in the same "
                "video. Review their overlapping timestamps."
            )

        return {
            "risk_score": risk_score,
            "risk_level": risk_level,
            "total_incidents": len(incidents),
            "video_duration": round(video_duration, 2),
            "behavior_breakdown": behavior_breakdown,
            "combination_bonus": combination_bonus,
            "incidents": incidents,
            "recommendations": recommendations,
            "interpretation": (
                "The risk score is a heuristic screening indicator based "
                "on detected behavior, confidence, video coverage and "
                "behavior combinations. It is not a probability of "
                "cheating or proof of examination malpractice. "
                "Human review is required."
            )
        }

    @staticmethod
    def _recommendations(level, grouped):

        recommendations = []

        if level == "Low":
            recommendations.append(
                "No strong combination of suspicious indicators was "
                "identified. Review any individual flagged segments."
            )
        else:
            recommendations.append(
                "Review flagged video segments before making a decision."
            )

        if "mobile_use" in grouped:
            recommendations.append(
                "Review detected mobile-use segments."
            )

        if "side_watching" in grouped:
            recommendations.append(
                "Review repeated side-watching behavior."
            )

        if "hand_move" in grouped:
            recommendations.append(
                "Review hand movements in context."
            )

        if "eye_movement" in grouped:
            recommendations.append(
                "Review repeated eye-movement detections."
            )

        return recommendations