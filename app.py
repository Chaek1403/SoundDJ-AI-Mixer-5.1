"""Sound DJ — Airy PyQt6 GUI for AI Stereo Max & Virtual 5.1 Home Theater."""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import QEasingCurve, QPointF, QPropertyAnimation, QRectF, Qt, QTimer, pyqtProperty, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QRadialGradient
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


APP_DIR = Path(__file__).resolve().parent
VENV_PYTHON = APP_DIR / ".venv" / "bin" / "python"
WORKER_SCRIPT = APP_DIR / "engine_worker.py"
LOGS_DIR = APP_DIR / "logs"
CHANNELS = ("FL", "FC", "FR", "LFE", "SL", "SR")

QSS = """
QMainWindow, QWidget#Root { background: #111018; color: #eee9f3; font-family: "Inter", "Noto Sans", sans-serif; }
QTabWidget::pane { border: none; background: transparent; }
QTabBar::tab { background: transparent; color: #9991a7; padding: 10px 18px; margin-right: 6px; border-radius: 10px; font-size: 13px; font-weight: 600; }
QTabBar::tab:hover { background: #24202e; color: #eee9f3; }
QTabBar::tab:selected { background: #342b40; color: #e8d7f1; }
QFrame#ConsoleHeader { background: #1c1824; border: 1px solid #382e43; border-radius: 20px; }
QFrame.Card[active="true"] { border-color: #896c92; }
QFrame.Card { background: #1b1823; border: 1px solid #332c3c; border-radius: 18px; }
QLabel.CardTitle { font-size: 16px; font-weight: 700; color: #f3edf6; }
QLabel.Muted { font-size: 12px; color: #a9a0b4; }
QPushButton.Pill, QPushButton.PillWarm, QPushButton.ActionBtn { background: #262130; color: #c7bdcf; border: 1px solid #3b3245; border-radius: 10px; padding: 9px 12px; font-size: 12px; font-weight: 600; }
QPushButton.Pill:hover, QPushButton.PillWarm:hover, QPushButton.ActionBtn:hover { background: #342b3d; border-color: #68536f; }
QPushButton.Pill:checked { background: #403047; color: #efd6ef; border: 1px solid #b58ab9; }
QPushButton.PillWarm:checked { background: #453139; color: #f1c3bc; border: 1px solid #c68e94; }
QComboBox { background: #262130; color: #eee9f3; border: 1px solid #3b3245; border-radius: 10px; padding: 9px 14px; font-size: 12px; }
QComboBox:hover { border-color: #8d7096; }
QComboBox QAbstractItemView { background: #262130; color: #eee9f3; border: 1px solid #493c50; selection-background-color: #49364d; }
QSlider::groove:horizontal { height: 5px; background: #38303f; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #bd94c2; border-radius: 2px; }
QSlider::handle:horizontal { background: #f3dff1; width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; }
QProgressBar { background: #302938; border: none; border-radius: 4px; height: 8px; }
QProgressBar::chunk { background: #bd94c2; border-radius: 4px; }
QPlainTextEdit { background: #14121a; border: 1px solid #342d3c; border-radius: 12px; color: #d7cedd; font-family: "JetBrains Mono", "Fira Code", monospace; font-size: 11px; padding: 10px; }
"""


class SignalMark(QWidget):
    """A quiet accent that responds to the current signal."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(44, 44)
        self._level = 0.0
        self._animation = QPropertyAnimation(self, b"level", self)
        self._animation.setDuration(190)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)

    def _get_level(self) -> float:
        return self._level

    def _render_level(self, value: float) -> None:
        self._level = value
        self.update()

    level = pyqtProperty(float, _get_level, _render_level)

    def set_level(self, value: float) -> None:
        self._animation.stop()
        self._animation.setStartValue(self._level)
        self._animation.setEndValue(value)
        self._animation.start()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#37283e"))
        painter.drawRoundedRect(self.rect(), 13, 13)
        for x, base, range_ in ((12, 8, 9), (22, 16, 16), (32, 10, 10)):
            height = base + range_ * self._level
            painter.setBrush(QColor("#dfb8de" if x == 22 else "#aa87b3"))
            painter.drawRoundedRect(QRectF(x - 2, 22 - height / 2, 4, height), 2, 2)


class ToggleSwitch(QPushButton):
    """A gently animated, keyboard-accessible switch."""

    def __init__(self, accent: str = "#bd94c2", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setFixedSize(54, 30)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.accent = QColor(accent)
        self._position = 0.0
        self._animation = QPropertyAnimation(self, b"position", self)
        self._animation.setDuration(180)
        self._animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.toggled.connect(self._animate)

    def _get_position(self) -> float:
        return self._position

    def _set_position(self, value: float) -> None:
        self._position = value
        self.update()

    position = pyqtProperty(float, _get_position, _set_position)

    def _animate(self, checked: bool) -> None:
        self._animation.stop()
        self._animation.setStartValue(self._position)
        self._animation.setEndValue(1.0 if checked else 0.0)
        self._animation.start()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        off = QColor("#403747")
        t = self._position
        track = QColor(*(round(a + (b - a) * t) for a, b in zip(off.getRgb()[:3], self.accent.getRgb()[:3])))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(0, 0, self.width(), self.height(), 15, 15)
        p.setBrush(QColor("#faf4fa"))
        p.drawEllipse(QRectF(4 + 24 * t, 4, 22, 22))
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#f1d8f1"), 1))
            p.drawRoundedRect(QRectF(0.5, 0.5, 53, 29), 15, 15)


class SpatialRadarWidget(QWidget):
    """Real-time 5.1 room radar showing speaker energy and shockwave/circular beams."""

    SPEAKER_POS = {
        "FL": (-0.65, -0.68),
        "FC": (0.0, -0.82),
        "FR": (0.65, -0.68),
        "LFE": (0.38, -0.84),
        "SL": (-0.78, 0.58),
        "SR": (0.78, 0.58),
    }

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 260)
        self.levels: Dict[str, float] = {c: -72.0 for c in CHANNELS}
        self.target_levels = dict(self.levels)
        self._smooth_timer = QTimer(self)
        self._smooth_timer.timeout.connect(self._smooth_levels)
        self._smooth_timer.start(25)
        self.pan_angle = 0.0
        self.beam_vx = 0.0
        self.beam_vy = 1.0
        self.target_vx = 0.0
        self.target_vy = 1.0
        self.beam_alpha = 0.0
        self.beam_mode = "scene"
        self.beam_trail: deque[tuple[float, float]] = deque(maxlen=12)
        self.active_fx = "idle"
        self.fx_progress = 0.0
        self.active = False

    def update_state(self, telem: Dict[str, Any], active: bool) -> None:
        self.active = active
        self.target_levels = telem.get("channel_db", self.target_levels) if active else {c: -72.0 for c in CHANNELS}
        for ch in CHANNELS:
            if not active:
                self.levels[ch] = -72.0
        self.pan_angle = float(telem.get("pan_angle_deg", 0.0))
        self.active_fx = telem.get("active_fx", "idle")
        self.fx_progress = float(telem.get("fx_progress", 0.0))
        if self.active and self.active_fx in ("circular", "scene"):
            self.beam_mode = self.active_fx
            rad = math.radians(self.pan_angle - 90.0)
            tx, ty = math.cos(rad), math.sin(rad)
            if self.beam_alpha < 0.05:
                self.beam_vx, self.beam_vy = tx, ty
                self.beam_trail.clear()
            self.target_vx, self.target_vy = tx, ty
        elif not self.active:
            self.beam_alpha = 0.0
            self.beam_trail.clear()
        self.update()

    def _smooth_levels(self) -> None:
        changed = False
        for ch in CHANNELS:
            current = self.levels.get(ch, -72.0)
            target = float(self.target_levels.get(ch, -72.0))
            value = -72.0 if target <= -72 else current + (target - current) * 0.28
            if abs(value - current) > 0.05:
                changed = True
            self.levels[ch] = value

        beam_target_alpha = 1.0 if (self.active and self.active_fx in ("circular", "scene")) else 0.0
        if beam_target_alpha > self.beam_alpha:
            self.beam_alpha = min(1.0, self.beam_alpha + 0.24)
            changed = True
        elif beam_target_alpha == 0.0 and self.beam_alpha > 0.01:
            self.beam_alpha *= 0.85
            if self.beam_alpha <= 0.01:
                self.beam_alpha = 0.0
                self.beam_trail.clear()
            changed = True

        if self.beam_alpha > 0.02:
            old_x, old_y = self.beam_vx, self.beam_vy
            self.beam_vx += (self.target_vx - self.beam_vx) * 0.24
            self.beam_vy += (self.target_vy - self.beam_vy) * 0.24
            norm = math.hypot(self.beam_vx, self.beam_vy)
            if norm > 1e-6:
                self.beam_vx /= norm
                self.beam_vy /= norm
            if math.hypot(self.beam_vx - old_x, self.beam_vy - old_y) > 0.004:
                changed = True
            if not self.beam_trail or math.hypot(self.beam_vx - self.beam_trail[-1][0], self.beam_vy - self.beam_trail[-1][1]) > 0.025:
                self.beam_trail.append((self.beam_vx, self.beam_vy))
                changed = True

        if changed:
            self.update()

    @staticmethod
    def _norm(db: float) -> float:
        return max(0.0, min(1.0, (db + 72.0) / 72.0))

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.52
        radius = min(w, h) * 0.39

        # Room circles + subtle orientation axes
        p.setPen(QPen(QColor("#403447"), 1.5))
        p.setBrush(QColor("#191620"))
        p.drawEllipse(QPointF(cx, cy), radius * 1.05, radius * 1.05)
        p.setPen(QPen(QColor("#302a38"), 1, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), radius * 0.58, radius * 0.58)
        p.setPen(QPen(QColor("#27222f"), 1, Qt.PenStyle.DotLine))
        p.drawLine(QPointF(cx - radius, cy), QPointF(cx + radius, cy))
        p.drawLine(QPointF(cx, cy - radius), QPointF(cx, cy + radius))

        # Screen line at top
        p.setPen(QPen(QColor("#594a60"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(cx - radius * 0.55, cy - radius * 1.12), QPointF(cx + radius * 0.55, cy - radius * 1.12))

        # Expanding shockwave / smooth tracked target beam
        if self.active and self.active_fx == "shockwave":
            ring_r = radius * (0.2 + 0.9 * self.fx_progress)
            alpha = int(190 * (1.0 - self.fx_progress))
            p.setPen(QPen(QColor(251, 146, 60, alpha), 3))
            p.drawEllipse(QPointF(cx, cy - radius * 0.45 * (1.0 - self.fx_progress)), ring_r, ring_r)
        if self.active and self.beam_alpha > 0.02:
            base_col = QColor("#d3a0a2" if self.beam_mode == "scene" else "#df9eaf")

            # Fading motion trail so target path is immediately readable
            n_trail = len(self.beam_trail)
            for idx, (tvx, tvy) in enumerate(self.beam_trail):
                frac = (idx + 1) / max(1, n_trail)
                t_col = QColor(base_col)
                t_col.setAlpha(int(95 * frac * self.beam_alpha))
                p.setBrush(t_col)
                p.setPen(Qt.PenStyle.NoPen)
                tx = cx + tvx * radius * 0.9
                ty = cy + tvy * radius * 0.9
                dot_r = 3.0 + 4.5 * frac
                p.drawEllipse(QPointF(tx, ty), dot_r, dot_r)

            bx = cx + self.beam_vx * radius * 0.9
            by = cy + self.beam_vy * radius * 0.9

            line_col = QColor(base_col)
            line_col.setAlpha(int(215 * self.beam_alpha))
            style = Qt.PenStyle.DashLine if self.beam_mode == "scene" else Qt.PenStyle.SolidLine
            p.setPen(QPen(line_col, 2.8, style, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(cx, cy), QPointF(bx, by))

            # Soft target halo + crisp core dot
            halo = QRadialGradient(bx, by, 22)
            h_in = QColor(base_col)
            h_in.setAlpha(int(140 * self.beam_alpha))
            h_out = QColor(base_col)
            h_out.setAlpha(0)
            halo.setColorAt(0.0, h_in)
            halo.setColorAt(1.0, h_out)
            p.setBrush(halo)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(bx, by), 22, 22)

            dot_col = QColor(base_col)
            dot_col.setAlpha(int(245 * self.beam_alpha))
            p.setBrush(dot_col)
            p.drawEllipse(QPointF(bx, by), 9, 9)

        # Listener head dot
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#475569"))
        p.drawEllipse(QPointF(cx, cy), 8, 8)

        # Speakers
        font = QFont("Inter", 9, QFont.Weight.Bold)
        p.setFont(font)
        for name, (dx, dy) in self.SPEAKER_POS.items():
            sx = cx + dx * radius
            sy = cy + dy * radius
            lvl = self._norm(self.levels.get(name, -72.0)) if self.active else 0.0
            base_col = QColor("#d3a0a2") if name == "LFE" else (QColor("#a7c2b4") if name == "FC" else QColor("#bd94c2"))

            if lvl > 0.03:
                glow_r = 16 + lvl * 24
                grad = QRadialGradient(sx, sy, glow_r)
                c_inner = QColor(base_col)
                c_inner.setAlpha(int(170 * lvl))
                c_outer = QColor(base_col)
                c_outer.setAlpha(0)
                grad.setColorAt(0.0, c_inner)
                grad.setColorAt(1.0, c_outer)
                p.setBrush(grad)
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(sx, sy), glow_r, glow_r)

            box_r = 14 if name != "LFE" else 11
            # Show differences across the whole meter range, including quiet tails.
            idle = QColor("#302937")
            intensity = lvl ** 0.58
            fill = QColor.fromRgbF(*(a + intensity * (b - a) for a, b in zip(
                idle.getRgbF()[:3], base_col.getRgbF()[:3])))
            p.setBrush(fill)
            p.setPen(QPen(base_col if lvl > 0 else QColor("#594a60"), 1.5))
            p.drawRoundedRect(QRectF(sx - box_r, sy - box_r, box_r * 2, box_r * 2), 6, 6)

            p.setPen(QColor("#111018") if lvl >= 0.35 else QColor("#E2E8F0"))
            p.drawText(QRectF(sx - box_r, sy - box_r, box_r * 2, box_r * 2), Qt.AlignmentFlag.AlignCenter, name)


class SoundDJWindow(QMainWindow):
    telemetry_signal = pyqtSignal(dict)
    log_signal = pyqtSignal(str)
    status_signal = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Sound DJ v2 — AI Spatial Audio")
        self.resize(980, 720)
        self.setMinimumSize(780, 620)
        self.setStyleSheet(QSS)

        self._worker: Optional[subprocess.Popen] = None
        self._stereo_mode = "stereo_active"
        self._explosion_mode = "cinema"
        self._log_path = str(LOGS_DIR)

        self._build_ui()
        self.telemetry_signal.connect(self._on_telemetry)
        self.log_signal.connect(self._on_log)
        self.status_signal.connect(self._on_status)

        self._start_worker()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(26, 22, 26, 22)
        main.setSpacing(18)

        # Header
        header = QFrame()
        header.setObjectName("ConsoleHeader")
        hdr = QHBoxLayout(header)
        hdr.setContentsMargins(18, 12, 18, 12)
        hdr.setSpacing(14)
        self.mark = SignalMark()
        hdr.addWidget(self.mark)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        lbl_title = QLabel("Sound DJ")
        lbl_title.setStyleSheet("font-size: 25px; font-weight: 800; color: #F8FAFC;")
        lbl_sub = QLabel("Стерео и домашний кинотеатр")
        lbl_sub.setProperty("class", "Muted")
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_sub)

        self.status_pill = QLabel("● Ожидание")
        self.status_pill.setStyleSheet(
            "background: #171E2B; color: #94A3B8; padding: 7px 14px; border-radius: 12px; font-size: 12px; font-weight: 600;"
        )
        hdr.addLayout(title_box)
        hdr.addStretch()
        hdr.addWidget(self.status_pill)
        main.addWidget(header)

        # Tabs
        self.tabs = QTabWidget()
        main.addWidget(self.tabs)

        self.tabs.addTab(self._build_control_tab(), "Управление")
        self.tabs.addTab(self._build_radar_tab(), "Радар и Логи")

    def _make_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("class", "Card")
        return card

    def _build_control_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 14, 4, 4)
        lay.setSpacing(16)

        # --- Output Device Selector Bar ---
        dev_card = self._make_card()
        dev_row = QHBoxLayout(dev_card)
        dev_row.setContentsMargins(20, 12, 20, 12)
        dev_row.setSpacing(12)
        lbl_dev = QLabel("Куда выводить звук:")
        lbl_dev.setStyleSheet("font-size: 13px; font-weight: 600; color: #CBD5E1;")
        self.combo_device = QComboBox()
        self.combo_device.addItem("Авто (текущее устройство системы)", "auto")
        self.combo_device.currentIndexChanged.connect(lambda _idx: self._push_config())
        btn_ref = QPushButton("Обновить")
        btn_ref.setProperty("class", "ActionBtn")
        btn_ref.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_ref.clicked.connect(lambda: self._send_cmd({"cmd": "refresh_devices"}))
        dev_row.addWidget(lbl_dev)
        dev_row.addWidget(self.combo_device, 1)
        dev_row.addWidget(btn_ref)
        lay.addWidget(dev_card)

        # --- Card 1: Stereo Speakers ---
        c_st = self._make_card()
        self.stereo_card = c_st
        v1 = QVBoxLayout(c_st)
        v1.setContentsMargins(22, 20, 22, 20)
        v1.setSpacing(14)

        h1 = QHBoxLayout()
        t1_box = QVBoxLayout()
        t1_box.setSpacing(4)
        t1 = QLabel("Стерео для двух колонок")
        t1.setProperty("class", "CardTitle")
        d1 = QLabel("Настрой сцену и бас. Для фильмов можно добавить разборчивость речи или включить AI Шоу.")
        d1.setProperty("class", "Muted")
        d1.setWordWrap(True)
        t1_box.addWidget(t1)
        t1_box.addWidget(d1)
        self.toggle_stereo = ToggleSwitch("#bd94c2")
        self.toggle_stereo.clicked.connect(self._on_stereo_toggled)
        h1.addLayout(t1_box, 1)
        h1.addWidget(self.toggle_stereo)
        v1.addLayout(h1)

        # Sub-mode buttons
        sub_row = QHBoxLayout()
        sub_row.setSpacing(10)
        self.btn_st_mon = QPushButton("Мониторинг и логи 5.1")
        self.btn_st_act = QPushButton("Улучшенное стерео")
        for b in (self.btn_st_mon, self.btn_st_act):
            b.setCheckable(True)
            b.setProperty("class", "Pill")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_st_act.setChecked(True)
        self.st_group = QButtonGroup(self)
        self.st_group.addButton(self.btn_st_mon)
        self.st_group.addButton(self.btn_st_act)
        self.btn_st_mon.clicked.connect(lambda: self._set_stereo_submode("stereo_monitor"))
        self.btn_st_act.clicked.connect(lambda: self._set_stereo_submode("stereo_active"))
        sub_row.addWidget(self.btn_st_act, 1)
        sub_row.addWidget(self.btn_st_mon, 1)
        self.btn_st_original = QPushButton("A/B · Оригинал")
        self.btn_st_original.setToolTip("Сравнить с исходным стерео при близкой громкости")
        self.btn_st_show = QPushButton("AI Шоу")
        self.btn_st_show.setToolTip("Адаптивно подчеркнуть атмосферу, речь и мощные эффекты")
        for button in (self.btn_st_original, self.btn_st_show):
            button.setCheckable(True)
            button.setProperty("class", "PillWarm" if button is self.btn_st_show else "Pill")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.toggled.connect(self._push_config)
            sub_row.addWidget(button)
        v1.addLayout(sub_row)

        # Sliders
        sliders = QHBoxLayout()
        sliders.setSpacing(20)
        self.sl_width = self._make_slider("Ширина сцены", 100, 150, 115)
        self.sl_clarity = self._make_slider("Разборчивость речи", 100, 155, 100)
        self.sl_bass = self._make_slider("Глубина баса", 80, 125, 105)
        for box, _sl in (self.sl_width, self.sl_clarity, self.sl_bass):
            sliders.addLayout(box)
        v1.addLayout(sliders)
        lay.addWidget(c_st)

        # --- Card 2: Home Theater 5.1 ---
        c_ht = self._make_card()
        self.cinema_card = c_ht
        v2 = QVBoxLayout(c_ht)
        v2.setContentsMargins(22, 20, 22, 20)
        v2.setSpacing(14)

        h2 = QHBoxLayout()
        t2_box = QVBoxLayout()
        t2_box.setSpacing(4)
        t2 = QLabel("Домашний кинотеатр · 5.1")
        t2.setProperty("class", "CardTitle")
        d2 = QLabel(
            "В режиме «Кино» диалог остаётся у экрана, а тылы передают окружение. "
            "В режимах «Шоу» природа и пролёты оживляют тылы."
        )
        d2.setProperty("class", "Muted")
        d2.setWordWrap(True)
        t2_box.addWidget(t2)
        t2_box.addWidget(d2)
        self.toggle_ht = ToggleSwitch("#d3a0a2")
        self.toggle_ht.clicked.connect(self._on_ht_toggled)
        h2.addLayout(t2_box, 1)
        h2.addWidget(self.toggle_ht)
        v2.addLayout(h2)

        fx_row = QHBoxLayout()
        fx_row.setSpacing(10)
        self.btn_fx_wave = QPushButton("Шоу · волна")
        self.btn_fx_circ = QPushButton("Шоу · пролёт")
        self.btn_fx_cin = QPushButton("Кино · естественно")
        self.fx_group = QButtonGroup(self)
        for b, mode in (
            (self.btn_fx_wave, "shockwave"),
            (self.btn_fx_circ, "circular"),
            (self.btn_fx_cin, "cinema"),
        ):
            b.setCheckable(True)
            b.setProperty("class", "PillWarm")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.fx_group.addButton(b)
            b.clicked.connect(lambda _c=False, m=mode: self._set_explosion_mode(m))
        self.btn_fx_cin.setChecked(True)
        fx_row.addWidget(self.btn_fx_cin)
        fx_row.addWidget(self.btn_fx_wave)
        fx_row.addWidget(self.btn_fx_circ)
        v2.addLayout(fx_row)

        self.lbl_hw_info = QLabel("Аудиовыход: проверка... | AC-3 (a52): проверка...")
        self.lbl_hw_info.setProperty("class", "Muted")
        self.lbl_hw_info.setWordWrap(True)
        v2.addWidget(self.lbl_hw_info)

        lay.addWidget(c_ht)
        lay.addStretch()
        return w

    def _make_slider(self, title: str, mn: int, mx: int, val: int):
        box = QVBoxLayout()
        box.setSpacing(6)
        top = QHBoxLayout()
        lbl = QLabel(title)
        lbl.setStyleSheet("font-size: 12px; color: #CBD5E1; font-weight: 600;")
        v_lbl = QLabel(f"{val / 100:.2f}x")
        v_lbl.setProperty("class", "Muted")
        top.addWidget(lbl)
        top.addStretch()
        top.addWidget(v_lbl)

        sl = QSlider(Qt.Orientation.Horizontal)
        sl.setRange(mn, mx)
        sl.setValue(val)

        def _chg(v: int) -> None:
            v_lbl.setText(f"{v / 100:.2f}x")
            self._push_config()

        sl.valueChanged.connect(_chg)
        box.addLayout(top)
        box.addWidget(sl)
        return box, sl

    def _build_radar_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 14, 4, 4)
        lay.setSpacing(14)

        top = QHBoxLayout()
        top.setSpacing(16)

        # Radar card
        c_rad = self._make_card()
        r_lay = QVBoxLayout(c_rad)
        r_lay.setContentsMargins(16, 16, 16, 16)
        self.radar = SpatialRadarWidget()
        self.lbl_route = QLabel("Алгоритм в режиме ожидания")
        self.lbl_route.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_route.setToolTip("Пунктир показывает баланс эффекта между SL и SR. Яркость колонок показывает весь сигнал канала.")
        self.lbl_route.setStyleSheet("font-size: 12px; color: #bd94c2; font-weight: 600;")
        r_lay.addWidget(self.radar)
        r_lay.addWidget(self.lbl_route)
        top.addWidget(c_rad, 5)

        # Meters & AI tags card
        c_met = self._make_card()
        m_lay = QVBoxLayout(c_met)
        m_lay.setContentsMargins(18, 18, 18, 18)
        m_lay.setSpacing(10)

        m_hdr = QLabel("Куда уходит звук (виртуальные 6 каналов)")
        m_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #F0F6FC;")
        m_lay.addWidget(m_hdr)

        self.bars: Dict[str, QProgressBar] = {}
        self._bar_animations: Dict[str, QPropertyAnimation] = {}
        self.bar_lbls: Dict[str, QLabel] = {}
        for ch in CHANNELS:
            row = QHBoxLayout()
            name = QLabel(ch)
            name.setFixedWidth(34)
            name.setStyleSheet("font-size: 12px; font-weight: 700; color: #94A3B8;")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            if ch == "LFE":
                bar.setStyleSheet("QProgressBar::chunk { background-color: #d3a0a2; border-radius: 5px; }")
            elif ch == "FC":
                bar.setStyleSheet("QProgressBar::chunk { background-color: #a7c2b4; border-radius: 5px; }")
            db_lbl = QLabel("-72 dB")
            db_lbl.setFixedWidth(52)
            db_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            db_lbl.setProperty("class", "Muted")
            row.addWidget(name)
            row.addWidget(bar, 1)
            row.addWidget(db_lbl)
            m_lay.addLayout(row)
            bar.setValue(0)
            self.bars[ch] = bar
            animation = QPropertyAnimation(bar, b"value", bar)
            animation.setDuration(125)
            animation.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._bar_animations[ch] = animation
            self.bar_lbls[ch] = db_lbl

        self.lbl_ai_tags = QLabel("AI события: —")
        self.lbl_ai_tags.setWordWrap(True)
        self.lbl_ai_tags.setStyleSheet("font-size: 12px; color: #CBD5E1; padding-top: 6px;")
        self.lbl_perf = QLabel("Инференс: — мс")
        self.lbl_perf.setProperty("class", "Muted")
        m_lay.addWidget(self.lbl_ai_tags)
        m_lay.addWidget(self.lbl_perf)
        m_lay.addStretch()
        top.addWidget(c_met, 5)
        lay.addLayout(top, 6)

        # Logs card
        c_log = self._make_card()
        l_lay = QVBoxLayout(c_log)
        l_lay.setContentsMargins(16, 14, 16, 14)
        l_lay.setSpacing(8)
        lh = QHBoxLayout()
        lt = QLabel("Лог оркестратора (в реальном времени)")
        lt.setStyleSheet("font-size: 13px; font-weight: 700;")
        btn_open = QPushButton("Открыть папку логов")
        btn_open.setProperty("class", "ActionBtn")
        btn_open.clicked.connect(lambda: subprocess.Popen(["xdg-open", str(LOGS_DIR)]))
        btn_clr = QPushButton("Очистить")
        btn_clr.setProperty("class", "ActionBtn")
        lh.addWidget(lt)
        lh.addStretch()
        lh.addWidget(btn_open)
        lh.addWidget(btn_clr)
        l_lay.addLayout(lh)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(400)
        btn_clr.clicked.connect(self.log_view.clear)
        l_lay.addWidget(self.log_view)
        lay.addWidget(c_log, 4)

        return w

    def _start_worker(self) -> None:
        py = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)
        self._worker = subprocess.Popen(
            [py, str(WORKER_SCRIPT), "--ipc"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        import threading
        def _reader() -> None:
            assert self._worker and self._worker.stdout
            for line in self._worker.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    self.log_signal.emit(line)
                    continue
                t = msg.get("type")
                if t == "telemetry":
                    self.telemetry_signal.emit(msg)
                elif t == "log":
                    self.log_signal.emit(msg.get("line", ""))
                elif t in ("status", "ready"):
                    self.status_signal.emit(msg)

        threading.Thread(target=_reader, daemon=True).start()

    def _send_cmd(self, payload: Dict[str, Any]) -> None:
        if self._worker and self._worker.stdin and self._worker.poll() is None:
            self._worker.stdin.write(json.dumps(payload) + "\n")
            self._worker.stdin.flush()

    def _current_mode(self) -> str:
        if self.toggle_ht.isChecked():
            return "surround_51"
        if self.toggle_stereo.isChecked():
            return self._stereo_mode
        return "stopped"

    def _on_stereo_toggled(self, checked: bool) -> None:
        if checked and self.toggle_ht.isChecked():
            self.toggle_ht.setChecked(False)
        self._push_config()

    def _on_ht_toggled(self, checked: bool) -> None:
        if checked and self.toggle_stereo.isChecked():
            self.toggle_stereo.setChecked(False)
        self._push_config()

    def _set_stereo_submode(self, mode: str) -> None:
        self._stereo_mode = mode
        if self.toggle_stereo.isChecked():
            self._push_config()

    def _set_explosion_mode(self, mode: str) -> None:
        self._explosion_mode = mode
        self._push_config()

    def _push_config(self) -> None:
        target_sink = self.combo_device.currentData() or "auto"
        self._send_cmd({
            "cmd": "configure",
            "mode": self._current_mode(),
            "target_sink": target_sink,
            "explosion_mode": self._explosion_mode,
            "stereo_original": self.btn_st_original.isChecked(),
            "stereo_show": self.btn_st_show.isChecked(),
            "stereo_width": self.sl_width[1].value() / 100.0,
            "dialogue_clarity": self.sl_clarity[1].value() / 100.0,
            "bass_boost": self.sl_bass[1].value() / 100.0,
        })

    def _on_status(self, msg: Dict[str, Any]) -> None:
        if "devices" in msg:
            cur_data = self.combo_device.currentData() or "auto"
            self.combo_device.blockSignals(True)
            self.combo_device.clear()
            self.combo_device.addItem("Авто (текущее устройство системы)", "auto")
            for dev in msg["devices"]:
                self.combo_device.addItem(dev["description"], dev["name"])
            idx = self.combo_device.findData(cur_data)
            self.combo_device.setCurrentIndex(idx if idx >= 0 else 0)
            self.combo_device.blockSignals(False)

        mode = msg.get("mode", "stopped")
        phys = msg.get("physical_sink", "—")
        ac3 = "плагин найден" if msg.get("ac3_ready") else "плагин не найден"
        output = "6-канальный PCM" if msg.get("play_channels") == 6 else "стереопревью"
        path = f" · {output}" if mode == "surround_51" else ""
        if mode == "surround_51" and msg.get("play_channels") != 6:
            path += " (бас идёт в L/R)"
        self.lbl_hw_info.setText(f"Выход: {phys}{path} · a52: {ac3}")
        self.lbl_hw_info.setToolTip("Наличие плагина a52 не подтверждает передачу AC-3 по оптике.")

        labels = {
            "stopped": ("● Ожидание", "#94A3B8", "#171E2B"),
            "stereo_monitor": ("● Стерео: Монитор + Логи", "#bd94c2", "#162A3B"),
            "stereo_active": ("● Улучшенное стерео", "#a7c2b4", "#133229"),
            "surround_51": ("● Кинотеатр 5.1", "#d3a0a2", "#362216"),
        }
        txt, fg, bg = labels.get(mode, labels["stopped"])
        self.status_pill.setText(txt)
        self.status_pill.setStyleSheet(
            f"background: {bg}; color: {fg}; padding: 7px 14px; border-radius: 12px; font-size: 12px; font-weight: 700;"
        )
        for card, active in ((self.stereo_card, mode.startswith("stereo")), (self.cinema_card, mode == "surround_51")):
            if card.property("active") != active:
                card.setProperty("active", active)
                card.style().unpolish(card)
                card.style().polish(card)
        if mode == "stopped":
            self.mark.set_level(0)
            self.radar.update_state({}, False)
            self.lbl_route.setText("Алгоритм в режиме ожидания")
            for channel, bar in self.bars.items():
                self._bar_animations[channel].stop()
                bar.setValue(0)
                self.bar_lbls[channel].setText("−72 dB")
            self.lbl_ai_tags.setText("AI события: —")
            self.lbl_perf.setText("Инференс: — мс")

    def _on_telemetry(self, msg: Dict[str, Any]) -> None:
        active = self._current_mode() != "stopped"
        self.radar.update_state(msg, active)
        ch_db = msg.get("channel_db", {})
        self.mark.set_level(SpatialRadarWidget._norm(max(ch_db.values(), default=-72)) if active else 0)
        for ch in CHANNELS:
            db = float(ch_db.get(ch, -72.0))
            pct = round(100 * SpatialRadarWidget._norm(db))
            if pct == 0:
                self._bar_animations[ch].stop()
                self.bars[ch].setValue(0)
            elif self.radar.isVisible():
                animation = self._bar_animations[ch]
                animation.stop()
                animation.setStartValue(self.bars[ch].value())
                animation.setEndValue(pct)
                animation.start()
            else:
                self.bars[ch].setValue(pct)
            self.bar_lbls[ch].setText(f"{db:+.0f} dB")

        events = msg.get("events", [])
        ev_str = ", ".join(f"{n} ({int(p*100)}%)" for n, p in events[:3]) or "тишина / фон"
        sp = int(float(msg.get("speech_conf", 0.0)) * 100)
        self.lbl_ai_tags.setText(f"AI: {ev_str}  |  Речь: {sp}%")
        self.lbl_perf.setText(f"Инференс DFNet3_ll: {msg.get('inference_ms', 0)} мс / 40 мс кадр")
        self.lbl_route.setText(msg.get("route_summary", ""))

    def _on_log(self, line: str) -> None:
        if line:
            self.log_view.appendPlainText(line)

    def closeEvent(self, event: Any) -> None:
        self._send_cmd({"cmd": "stop"})
        if self._worker and self._worker.poll() is None:
            try:
                self._worker.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._worker.kill()
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    win = SoundDJWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
