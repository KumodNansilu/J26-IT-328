"""
Recommendations Panel widget for the HR Dashboard.
Theme-aware: adapts to light/dark mode automatically.
"""

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.database.connection import DatabaseManager
from app.ui import get as theme_get
from ai_services.dsi_fusion_member4.recommendations import RecommendationsEngine


def _t(key: str) -> str:
    """Return a theme token value."""
    return theme_get(key)


class RecommendationCardWidget(QFrame):
    """A single recommendation card displayed in the panel."""

    def __init__(self, card, parent=None):
        super().__init__(parent)
        self.setObjectName("recCard")
        self.setFixedHeight(95)

        # Theme-aware colors
        bg_card = _t("BG_CARD")
        border = _t("BORDER")
        text_main = _t("TEXT")
        text_dim = _t("TEXT_DIM")

        self.setStyleSheet(
            f"""
            QFrame#recCard {{
                background-color: {bg_card};
                border: 1px solid {border};
                border-left: 4px solid {card.color};
                border-radius: 8px;
            }}
            """
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(12)

        # Priority indicator dot
        dot = QLabel("●")
        dot.setStyleSheet(
            f"color: {card.color}; font-size: 16px; font-weight: bold;"
        )
        dot.setFixedWidth(20)
        layout.addWidget(dot)

        # Card content
        content = QVBoxLayout()
        content.setSpacing(2)

        title = QLabel(card.title)
        title.setStyleSheet(
            f"color: {text_main}; font-weight: 700; font-size: 13px;"
        )
        title.setWordWrap(True)
        content.addWidget(title)

        subtitle = QLabel(card.subtitle)
        subtitle.setStyleSheet(f"color: {text_dim}; font-size: 11px;")
        subtitle.setWordWrap(True)
        content.addWidget(subtitle)

        action = QLabel(f"Action: {card.action}")
        action.setStyleSheet(
            f"color: {text_dim}; font-size: 11px; font-style: italic;"
        )
        action.setWordWrap(True)
        content.addWidget(action)

        layout.addLayout(content, 1)

        # Priority badge
        badge = QLabel(card.priority.upper())
        badge.setAlignment(Qt.AlignCenter)
        badge.setStyleSheet(
            f"""
            QLabel {{
                color: {card.color};
                background-color: {card.color}22;
                border: 1px solid {card.color}55;
                border-radius: 6px;
                font-weight: 700;
                font-size: 10px;
                padding: 2px 8px;
            }}
            """
        )
        badge.setFixedWidth(70)
        layout.addWidget(badge)


class RecommendationsPanel(QWidget):
    """Panel showing employee-specific recommendation cards."""

    def __init__(self, db: DatabaseManager, parent=None):
        super().__init__(parent)
        self.db = db
        self._employee_id = None

        # Theme-aware colors
        bg_app = _t("BG_APP")
        text_main = _t("TEXT")
        text_dim = _t("TEXT_DIM")
        border = _t("BORDER")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # Header
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        self.header_label = QLabel("Recommendations")
        self.header_label.setStyleSheet(
            f"color: {text_main}; font-weight: 700; font-size: 14px;"
        )
        header.addWidget(self.header_label)
        header.addStretch()
        layout.addLayout(header)

        # Scroll area for cards
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet(
            f"""
            QScrollArea {{
                border: none;
                background: transparent;
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 8px;
            }}
            QScrollBar::handle:vertical {{
                background: {border};
                border-radius: 4px;
            }}
            """
        )

        self.cards_container = QWidget()
        self.cards_layout = QVBoxLayout(self.cards_container)
        self.cards_layout.setContentsMargins(0, 0, 0, 0)
        self.cards_layout.setSpacing(8)
        self.cards_layout.addStretch()

        self.scroll.setWidget(self.cards_container)
        layout.addWidget(self.scroll, 1)

        # Placeholder (shown when no employee selected)
        self.placeholder = QLabel(
            "Select an employee to view recommendations"
        )
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setStyleSheet(
            f"color: {text_dim}; font-size: 13px; font-style: italic; padding: 40px;"
        )
        self.placeholder.setVisible(False)
        layout.addWidget(self.placeholder)

        # Initialize empty
        self._show_placeholder()

    def set_employee(self, employee_id):
        """Set the current employee and refresh recommendations."""
        self._employee_id = employee_id
        self.refresh()

    def refresh(self):
        """Fetch sessions for the current employee and update cards."""
        # Clear existing cards
        while self.cards_layout.count() > 1:
            child = self.cards_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        self.placeholder.setVisible(False)
        self.scroll.setVisible(True)

        if not self._employee_id:
            self._show_placeholder()
            return

        try:
            sessions = self.db.get_checkins(
                employee_id=self._employee_id, limit=50
            )
        except Exception as e:
            self._show_error(str(e))
            return

        if not sessions:
            self._show_placeholder("No sessions found for this employee.")
            return

        engine = RecommendationsEngine(sessions)
        cards = engine.analyze()

        for card in cards:
            card_widget = RecommendationCardWidget(card)
            self.cards_layout.insertWidget(
                self.cards_layout.count() - 1, card_widget
            )

    def _show_placeholder(self, message=None):
        """Show the placeholder message instead of cards."""
        self.scroll.setVisible(False)
        if message:
            self.placeholder.setText(message)
        else:
            self.placeholder.setText(
                "Select an employee to view recommendations"
            )
        self.placeholder.setVisible(True)

    def _show_error(self, message):
        """Show an error message."""
        self.scroll.setVisible(False)
        self.placeholder.setText(f"Error loading recommendations: {message}")
        self.placeholder.setVisible(True)