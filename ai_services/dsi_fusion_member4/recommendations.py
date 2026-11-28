"""
Recommendations engine for the HR Dashboard.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from .config import (
    MASKING_THRESHOLD,
    RED_TIER_THRESHOLD,
    YELLOW_TIER_THRESHOLD,
)
from .severity import classify_risk_tier


@dataclass(frozen=True)
class RecommendationCard:
    """A single recommendation card shown to HR staff."""

    title: str
    subtitle: str
    action: str
    priority: str  # "high", "medium", "low"
    color: str  # hex color for the card accent


class RecommendationsEngine:
    """Analyzes an employee's check-in history and produces recommendation cards."""

    def __init__(self, sessions: List[Dict]) -> None:
        self.sessions = sessions or []
        self._latest = self.sessions[0] if self.sessions else None
        self._tier_counts: Dict[str, int] = {}
        self._has_masking = False
        self._recent_avg_dsi: Optional[float] = None
        self._analyze()

    def _analyze(self) -> None:
        if not self.sessions:
            return
        self._tier_counts = {"GREEN": 0, "YELLOW": 0, "RED": 0}
        for s in self.sessions:
            tier = s.get("risk_tier", "GREEN")
            self._tier_counts[tier] = self._tier_counts.get(tier, 0) + 1
        self._has_masking = any(
            s.get("masking_alert")
            for s in self.sessions
            if s.get("masking_alert")
        )
        recent_dsi_vals = [
            s.get("dsi")
            for s in self.sessions[:7]
            if s.get("dsi") is not None
        ]
        if recent_dsi_vals:
            self._recent_avg_dsi = sum(recent_dsi_vals) / len(recent_dsi_vals)

    def analyze(self) -> List[RecommendationCard]:
        """Generate recommendation cards based on the employee's data."""
        cards: List[RecommendationCard] = []

        if not self.sessions:
            cards.append(
                RecommendationCard(
                    title="No session data available",
                    subtitle="This employee has no recorded check-ins.",
                    action="Ask the employee to complete a check-in session.",
                    priority="low",
                    color="#6C757D",
                )
            )
            return cards

        # High priority: RED risk tier
        red_count = self._tier_counts.get("RED", 0)
        if red_count > 0:
            cards.append(
                RecommendationCard(
                    title=f"{red_count} high-risk session(s) detected",
                    subtitle="Employee has recorded DSI in the RED tier (0.70+).",
                    action="Schedule an immediate wellness check-in and consider referral to counseling services.",
                    priority="high",
                    color="#DC2626",
                )
            )

        # High priority: Masking detected
        if self._has_masking:
            cards.append(
                RecommendationCard(
                    title="Emotional masking detected",
                    subtitle="Text and non-verbal cues show significant discordance (|Δ| > 0.50).",
                    action="Conduct a private follow-up interview to understand underlying concerns.",
                    priority="high",
                    color="#EA580C",
                )
            )

        # Medium priority: YELLOW risk tier
        yellow_count = self._tier_counts.get("YELLOW", 0)
        if yellow_count > 0 and red_count == 0:
            cards.append(
                RecommendationCard(
                    title=f"{yellow_count} moderate-risk session(s) detected",
                    subtitle="Employee shows moderate DSI levels (0.45–0.70).",
                    action="Monitor closely with weekly check-ins and offer well-being resources.",
                    priority="medium",
                    color="#D97706",
                )
            )

        # Medium priority: Declining trend
        if (
            self._recent_avg_dsi is not None
            and self._latest is not None
        ):
            latest_dsi = self._latest.get("dsi", 0)
            if latest_dsi > self._recent_avg_dsi + 0.05:
                cards.append(
                    RecommendationCard(
                        title="DSI trending upward",
                        subtitle=(
                            f"Latest DSI ({latest_dsi:.2f}) is above the "
                            f"recent average ({self._recent_avg_dsi:.2f})."
                        ),
                        action="Check in with the employee to identify new stressors or workload changes.",
                        priority="medium",
                        color="#CA8A04",
                    )
                )

        # Low priority: All clear
        if not cards:
            cards.append(
                RecommendationCard(
                    title="No immediate concerns",
                    subtitle="Employee sessions are within normal DSI ranges.",
                    action="Continue routine monitoring with standard quarterly check-ins.",
                    priority="low",
                    color="#16A34A",
                )
            )

        # Low priority: Consistent good performance
        green_count = self._tier_counts.get("GREEN", 0)
        total = len(self.sessions)
        if green_count == total and total >= 3:
            cards.append(
                RecommendationCard(
                    title="Consistently stable",
                    subtitle=f"All {total} recent sessions in the GREEN tier.",
                    action="Recognize and reinforce positive well-being practices.",
                    priority="low",
                    color="#15803D",
                )
            )

        return cards