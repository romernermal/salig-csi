#!/usr/bin/env python3
"""CSI dataset recorder v2 — PySide6 + pyqtgraph UI. Logic lives in csi_core.py.

Usage: .venv/bin/python csi_recorder_v2.py
"""
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox,
                               QPlainTextEdit, QPushButton, QRadioButton,
                               QSpinBox, QTabWidget, QTextEdit, QToolButton,
                               QVBoxLayout, QWidget)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import csi_core
from csi_core import (RATE_PRESETS, Reader, Session, baseline_mean,
                      cached_count, check_port, classify_ports,
                      delete_capture, feature_series, get_baseline,
                      list_capture_files, load_note, load_settings, mark_spans,
                      per_packet_series, rename_capture, save_note,
                      save_settings, set_baseline)
try:
    import statistical_fall_detection as statfall
except ImportError:
    statfall = None
from analyze_csi import parse_timing, timing_summary

WINDOW = 20  # feature_series default; live X aligns each value to window end
MIN_FRAMES = statfall.MIN_FRAMES if statfall is not None else 30

ACCENT = "#4d6bfe"
GREEN = "#27ae60"
RED = "#c0392b"
ORANGE = "#e67e22"
GRAY = "#7f8c8d"

pg.setConfigOption("background", "w")
pg.setConfigOption("foreground", "k")

APP_QSS = f"""
QMainWindow, QWidget {{ background-color: #f7f8fc; color: #1f2330; }}
QLineEdit, QComboBox, QSpinBox {{
    border: 1px solid #cfd4e6; border-radius: 4px;
    padding: 3px 6px; background: white;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{
    border: 1px solid {ACCENT};
}}
QPushButton {{
    border: 1px solid #cfd4e6; border-radius: 4px;
    padding: 5px 10px; background: #f5f6fb;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: #9aa0b5; background: #eceef5; }}
QPushButton#pill {{
    border: 1px solid {ACCENT}; color: {ACCENT}; background: #eef1ff;
    border-radius: 11px; padding: 3px 12px;
}}
QPushButton#pill:disabled {{
    border-color: #cfd4e6; color: #9aa0b5; background: #f0f2f8;
}}
QToolButton#vpToggle {{
    border: none; color: {ACCENT}; font-weight: 600;
    padding: 4px 0; background: transparent;
}}
QTabBar::tab {{
    background: #e9ecf6; color: #333; padding: 6px 14px;
}}
QTabBar::tab:selected {{
    background: white; color: {ACCENT};
    border-bottom: 2px solid {ACCENT};
}}
QTabWidget::pane {{ border: 1px solid #dfe3f0; background: white; }}
QStatusBar {{ border-top: 1px solid #dfe3f0; background: #f7f8fc; }}
QListWidget {{
    background: white; alternate-background-color: #eef1f8;
    color: #1f2330; border: 1px solid #dfe3f0; border-radius: 4px;
}}
QListWidget::item {{ padding: 3px 6px; }}
QListWidget::item:selected {{ background: {ACCENT}; color: white; }}
"""


def _bold(size):
    f = QFont()
    f.setPointSize(size)
    f.setBold(True)
    return f


def _opt_float(text):
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _safe_float(text, default):
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def _primary_style(color, disabled_color="#c9cedd"):
    return (f"QPushButton {{ background-color: {color}; color: white;"
            " border: none; border-radius: 6px; font-size: 13pt;"
            " font-weight: 600; padding: 10px 18px; }"
            f"QPushButton:disabled {{ background-color: {disabled_color};"
            " color: #f4f5f9; }")


class RecorderWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = load_settings()
        self.reader = Reader()
        self.session = Session(self.reader)
        self.ui = {
            "last_n": 0, "last_t": time.time(), "silent": 0,
            "over": 0, "under": 0, "motion": False,
            "fover": 0, "funder": 0, "fmotion": False,
            "statprof": None, "statlatch": None, "stat_state": "—",
            "stat_alarm": False,
        }
        if statfall is not None:
            try:
                self.ui["statprof"] = statfall.load_profile(
                    HERE / "stat_calibration.json")
            except Exception:
                self.ui["statprof"] = None
            try:
                self.ui["statlatch"] = statfall.FallLatch()
            except Exception:
                self.ui["statlatch"] = None

        self._mark_open = None
        self._mark_label = None
        self._live_spans = []
        self._pre_deadline = None
        self._drawn = -1
        self._force_redraw = False
        self._rate = 0.0
        self._rssi = None
        self._port_open = False
        self._buf = 0
        self._live_x0 = 0.0
        self._live_x1 = 0.0
        self._xlim = None
        self._ylock = None
        self._ylock_pending = False
        self._off_x0 = 0.0
        self._off_x1 = 1.0
        self._mark_items = []
        self._dbl_plots = {}
        self._packet_x_packets = bool(
            self.cfg.get("packet_x_packets", True))
        self._packet_n = 0
        self._packet_x0 = 0.0
        self._packet_step = 0.0
        self._packet_axis_unit = None

        self.setWindowTitle("CSI Recorder v2")
        self.resize(1000, 720)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet(APP_QSS)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(self._build_record_tab(), "Record")
        self.tabs.addTab(self._build_library_tab(), "Library")
        self.tabs.addTab(self._build_plot_tab(), "Plot")
        self.tabs.addTab(self._build_live_tab(), "Live")

        self.status_msg = QLabel("plug in RX and press Refresh")
        self.status_info = QLabel("")
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().addWidget(self.status_msg, 1)
        self.statusBar().addPermanentWidget(self.status_info)

        self._wire()
        self._refresh_ports()
        self._refresh_list()
        self._set_banner(False)
        self._set_fall_stat("—", False)
        self._update_status_info()

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(250)
        self.poll_timer.timeout.connect(self.poll)
        self.poll_timer.start()

        self.draw_timer = QTimer(self)
        self.draw_timer.setInterval(250)
        self.draw_timer.timeout.connect(self._draw_live_timer)
        self.draw_timer.start()

        self._pre_timer = QTimer(self)
        self._pre_timer.setInterval(250)
        self._pre_timer.timeout.connect(self._pre_tick)

        self.mark_shortcut = QShortcut(QKeySequence("Space"), self)
        self.mark_shortcut.activated.connect(self.toggle_mark)
        self._sync_buttons()

    # ---------- UI ----------
    def _build_record_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 12, 12, 12)
        v.setSpacing(8)

        row = QHBoxLayout()
        row.addWidget(QLabel("Port:"))
        self.port_combo = QComboBox()
        self.port_combo.setMinimumWidth(260)
        row.addWidget(self.port_combo)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self._refresh_ports)
        row.addWidget(refresh)
        self.port_state = QLabel("no ports scanned")
        row.addWidget(self.port_state, 1)
        v.addLayout(row)

        clsrow = QHBoxLayout()
        clsrow.addWidget(QLabel("Class:"))
        for name in ("fall", "adl", "empty", "still"):
            b = QPushButton(name)
            b.setObjectName("pill")
            b.clicked.connect(lambda _=False, n=name: self._set_class(n))
            clsrow.addWidget(b)
        clsrow.addStretch(1)
        v.addLayout(clsrow)

        form = QHBoxLayout()
        form.addWidget(QLabel("Label:"))
        self.label_edit = QLineEdit(str(self.cfg.get("label", "walk")))
        self.label_edit.setMinimumWidth(100)
        form.addWidget(self.label_edit, 1)
        form.addWidget(QLabel("Subject:"))
        self.subject_edit = QLineEdit(str(self.cfg.get("subject", "")))
        self.subject_edit.setPlaceholderText("S1")
        self.subject_edit.setMinimumWidth(70)
        form.addWidget(self.subject_edit)
        form.addWidget(QLabel("Room:"))
        self.room_edit = QLineEdit(str(self.cfg.get("room", "")))
        self.room_edit.setPlaceholderText("cluttered / non_cluttered")
        self.room_edit.setMinimumWidth(110)
        form.addWidget(self.room_edit)
        form.addWidget(QLabel("Timer s (0=manual):"))
        self.timer_spin = QSpinBox()
        self.timer_spin.setRange(0, 3600)
        self.timer_spin.setSuffix(" s")
        self.timer_spin.setValue(self._cfg_int("timer", 15))
        form.addWidget(self.timer_spin)
        form.addWidget(QLabel("Start in:"))
        self.preroll_spin = QSpinBox()
        self.preroll_spin.setRange(0, 120)
        self.preroll_spin.setSuffix(" s")
        self.preroll_spin.setValue(self._cfg_int("preroll", 5))
        form.addWidget(self.preroll_spin)
        form.addWidget(QLabel("Note:"))
        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText("room, subject, conditions…")
        form.addWidget(self.note_edit, 3)
        v.addLayout(form)

        brow = QHBoxLayout()
        self.rec_btn = QPushButton("● Record")
        self.stop_btn = QPushButton("■ Stop")
        self.mark_btn = QPushButton("◎ Mark")
        for b in (self.rec_btn, self.stop_btn, self.mark_btn):
            b.setFont(_bold(10))
            brow.addWidget(b)
        self.mark_state = QLabel("")
        self.mark_state.setStyleSheet(f"color: {ORANGE}; font-weight: 600;")
        brow.addWidget(self.mark_state, 1)
        self.big_timer = QLabel("--")
        self.big_timer.setFont(_bold(44))
        brow.addWidget(self.big_timer)
        v.addLayout(brow)

        self.live_var = QLabel("idle")
        v.addWidget(self.live_var)
        v.addStretch(1)

        self.rec_btn.clicked.connect(self.start_record)
        self.stop_btn.clicked.connect(lambda: self.stop_record())
        self.mark_btn.clicked.connect(self.toggle_mark)
        self._set_rec_style(False)
        self._set_mark_style(False)
        self.stop_btn.setStyleSheet(_primary_style(RED))
        return w

    def _build_library_tab(self):
        w = QWidget()
        self.lib_tab = w
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 12, 12, 12)
        self.lib_list = QListWidget()
        self.lib_list.setAlternatingRowColors(True)
        self.lib_list.itemDoubleClicked.connect(lambda _i: self.plot_selected())
        self.lib_list.itemSelectionChanged.connect(self._on_lib_select)
        v.addWidget(self.lib_list)
        row = QHBoxLayout()
        for text, slot in (("★ Set as baseline", self._do_set_baseline),
                           ("Rename", self._do_rename),
                           ("Delete", self._do_delete),
                           ("Plot selected", self.plot_selected),
                           ("Plot vs baseline", self.plot_vs_baseline)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        refresh = QPushButton("Refresh list")
        refresh.clicked.connect(self._refresh_list)
        row.addWidget(refresh)
        v.addLayout(row)
        self.lib_note = QLabel("")
        self.lib_note.setWordWrap(True)
        v.addWidget(self.lib_note)
        return w

    def _build_plot_tab(self):
        w = QWidget()
        self.plot_tab = w
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 12, 12, 12)
        row = QHBoxLayout()
        self.off_plot_btn = QPushButton("Plot selected (1=single, 2=compare)")
        self.off_plot_btn.clicked.connect(self.plot_selected)
        row.addWidget(self.off_plot_btn)
        base_btn = QPushButton("Plot vs baseline")
        base_btn.clicked.connect(self.plot_vs_baseline)
        row.addWidget(base_btn)
        row.addSpacing(12)
        row.addWidget(QLabel("X:"))
        off_reset = QPushButton("Reset view")
        off_reset.setObjectName("pill")
        off_reset.setToolTip("Show all data and reset zoom")
        off_reset.clicked.connect(self._off_reset)
        row.addWidget(off_reset)
        for text, dur in (("Last 5s", 5), ("15s", 15), ("30s", 30),
                          ("1m", 60), ("All", None)):
            b = QPushButton(text)
            b.setObjectName("pill")
            b.clicked.connect(lambda _=False, d=dur: self._off_preset(d))
            row.addWidget(b)
        self.off_autoy = QCheckBox("Auto Y")
        self.off_autoy.setChecked(True)
        self.off_autoy.toggled.connect(self._off_auto_y)
        row.addWidget(self.off_autoy)
        row.addStretch(1)
        v.addLayout(row)

        self.off_plot = pg.PlotWidget()
        self.off_plot.setBackground("w")
        self.off_plot.showGrid(x=True, y=True, alpha=0.2)
        self.off_plot.setLabel("bottom", "Seconds")
        self.off_plot.setLabel("left", "Mean phase variance (rad²)")
        self.off_plot.getViewBox().disableAutoRange(axis="x")
        v.addWidget(self.off_plot, 1)
        self._enable_double_click_reset(self.off_plot)
        return w

    def _build_live_tab(self):
        w = QWidget()
        self.live_tab = w
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 12, 12, 12)
        v.setSpacing(6)

        row1 = QHBoxLayout()
        self.banner = QLabel("—")
        self.banner.setFont(_bold(20))
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.setMinimumWidth(130)
        self.banner.setFixedHeight(42)
        row1.addWidget(self.banner)
        row1.addWidget(QLabel("Threshold:"))
        self.thr_edit = QLineEdit(
            f"{_safe_float(self.cfg.get('threshold'), 3.0):g}")
        self.thr_edit.setFixedWidth(64)
        row1.addWidget(self.thr_edit)
        self.use_mean_cb = QCheckBox("mean")
        self.use_mean_cb.setChecked(bool(self.cfg.get("use_mean", True)))
        row1.addWidget(self.use_mean_cb)
        row1.addWidget(QLabel("Fast:"))
        self.thr_fast_edit = QLineEdit(
            f"{_safe_float(self.cfg.get('thr_fast'), 12.0):g}")
        self.thr_fast_edit.setFixedWidth(64)
        row1.addWidget(self.thr_fast_edit)
        self.use_fast_cb = QCheckBox("on")
        self.use_fast_cb.setChecked(bool(self.cfg.get("use_fast", True)))
        row1.addWidget(self.use_fast_cb)
        row1.addWidget(QLabel("Rate:"))
        self.rate_combo = QComboBox()
        for r in RATE_PRESETS:
            self.rate_combo.addItem(f"{r} Hz", r)
        try:
            idx = RATE_PRESETS.index(int(self.cfg.get("rate", 4)))
        except (ValueError, TypeError):
            idx = RATE_PRESETS.index(4)
        self.rate_combo.setCurrentIndex(idx)
        row1.addWidget(self.rate_combo)
        row1.addStretch(1)
        v.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("View:"))
        self.view_combo = QComboBox()
        self.view_combo.addItem("Windowed", "windowed")
        self.view_combo.addItem("Packet", "packet")
        self.view_combo.addItem("Both", "both")
        row2.addWidget(self.view_combo)
        row2.addSpacing(12)
        row2.addWidget(QLabel("Live window:"))
        self.window_spin = QSpinBox()
        self.window_spin.setRange(MIN_FRAMES, 1200)
        self.window_spin.setSuffix(" packets")
        self.window_spin.setValue(self._clamp_frames(
            self.cfg.get("live_frames", 150)))
        row2.addWidget(self.window_spin)
        self.window_secs = QLabel("≈ — s")
        self.window_secs.setStyleSheet(f"color: {ACCENT};")
        row2.addWidget(self.window_secs)
        row2.addSpacing(12)
        self.automark_cb = QCheckBox("Auto-mark on MOTION")
        self.automark_cb.setChecked(bool(self.cfg.get("automark", False)))
        row2.addWidget(self.automark_cb)
        self.statfall_cb = QCheckBox("Stat fall")
        self.statfall_cb.setChecked(bool(self.cfg.get("use_statfall", False)))
        row2.addWidget(self.statfall_cb)
        self.fall_stat = QLabel("FALL: —")
        self.fall_stat.setFont(_bold(14))
        self.fall_stat.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.fall_stat.setMinimumWidth(150)
        row2.addWidget(self.fall_stat)
        row2.addStretch(1)
        v.addLayout(row2)

        showrow = QHBoxLayout()
        showrow.addWidget(QLabel("Show:"))
        self.show_vars = {}
        show_cfg = self.cfg.get("show", {})
        for key in ("mean", "max", "fast", "amp", "thr", "base"):
            cb = QCheckBox(key)
            cb.setChecked(bool(show_cfg.get(key, True)))
            showrow.addWidget(cb)
            self.show_vars[key] = cb
        showrow.addStretch(1)
        v.addLayout(showrow)

        self.vp_toggle = QToolButton()
        self.vp_toggle.setObjectName("vpToggle")
        self.vp_toggle.setCheckable(True)
        self.vp_toggle.setChecked(bool(self.cfg.get("view_controls", True)))
        self.vp_toggle.setText("Viewport controls ▾")
        self.vp_toggle.toggled.connect(self._on_vp_toggle)
        v.addWidget(self.vp_toggle)

        self.vp_body = QWidget()
        vp = QVBoxLayout(self.vp_body)
        vp.setContentsMargins(0, 0, 0, 0)
        vp.setSpacing(4)
        prow = QHBoxLayout()
        prow.addWidget(QLabel("Presets:"))
        for text, dur in (("Last 5s", 5), ("15s", 15), ("30s", 30),
                          ("1m", 60), ("All", None)):
            b = QPushButton(text)
            b.setObjectName("pill")
            b.clicked.connect(lambda _=False, d=dur: self._live_preset(d))
            prow.addWidget(b)
        self.follow_cb = QCheckBox("Follow")
        self.follow_cb.setChecked(bool(self.cfg.get("follow", True)))
        prow.addWidget(self.follow_cb)
        self.autoy_cb = QCheckBox("Auto Y")
        self.autoy_cb.setChecked(bool(self.cfg.get("auto_y", True)))
        prow.addWidget(self.autoy_cb)
        reset = QPushButton("Reset view")
        reset.setObjectName("pill")
        reset.setToolTip("Show all data and reset zoom")
        reset.clicked.connect(lambda: self._reset_view(self._primary_plot()))
        prow.addWidget(reset)
        self.bar_borders_cb = QCheckBox("Bar borders")
        self.bar_borders_cb.setToolTip("Packet view only")
        self.bar_borders_cb.setChecked(bool(self.cfg.get("bar_borders", False)))
        prow.addWidget(self.bar_borders_cb)
        self.packet_x_btn = QPushButton()
        self.packet_x_btn.setObjectName("pill")
        self.packet_x_btn.setToolTip(
            "Packet graph axis: packet number or elapsed seconds.\n"
            "0 = oldest packet in the current window; X presets and\n"
            "X min/max always stay in seconds.")
        self.packet_x_btn.clicked.connect(self._on_packet_x_unit)
        self._update_packet_x_btn()
        self.packet_x_btn.setEnabled(False)  # Windowed view has no packet plot
        prow.addWidget(self.packet_x_btn)
        prow.addStretch(1)
        vp.addLayout(prow)

        limrow = QHBoxLayout()
        limrow.addWidget(QLabel("X min (s)"))
        self.xmin_edit = QLineEdit()
        self.xmin_edit.setFixedWidth(62)
        limrow.addWidget(self.xmin_edit)
        limrow.addWidget(QLabel("X max (s)"))
        self.xmax_edit = QLineEdit()
        self.xmax_edit.setFixedWidth(62)
        limrow.addWidget(self.xmax_edit)
        limrow.addWidget(QLabel("Y min"))
        self.ymin_edit = QLineEdit()
        self.ymin_edit.setFixedWidth(62)
        limrow.addWidget(self.ymin_edit)
        limrow.addWidget(QLabel("Y max"))
        self.ymax_edit = QLineEdit()
        self.ymax_edit.setFixedWidth(62)
        limrow.addWidget(self.ymax_edit)
        self.lim_apply = QPushButton("Apply")
        self.lim_apply.clicked.connect(self._apply_limits)
        limrow.addWidget(self.lim_apply)
        self.lim_auto = QPushButton("Auto")
        self.lim_auto.clicked.connect(self._auto_limits)
        limrow.addWidget(self.lim_auto)
        limrow.addSpacing(16)
        self.y_dyn = QRadioButton("Y dynamic")
        self.y_dyn.setChecked(True)
        self.y_lock = QRadioButton("Y locked")
        limrow.addWidget(self.y_dyn)
        limrow.addWidget(self.y_lock)
        limrow.addStretch(1)
        vp.addLayout(limrow)
        v.addWidget(self.vp_body)
        self._on_vp_toggle(self.vp_toggle.isChecked())

        self.live_plot = self._make_plot("Seconds",
                                         "Mean phase variance (rad²)", True)
        self.delta_plot = self._make_plot("Seconds",
                                          "Mean |Δamp| / packet", False)
        self.delta_plot.setVisible(False)
        v.addWidget(self.live_plot, 3)
        v.addWidget(self.delta_plot, 2)
        self._init_live_curves()
        self._enable_double_click_reset(self.live_plot)
        self._enable_double_click_reset(self.delta_plot)
        if self.autoy_cb.isChecked():
            self.live_plot.enableAutoRange(axis="y")
        else:
            self.live_plot.disableAutoRange(axis="y")
        self.delta_plot.disableAutoRange(axis="y")
        return w

    def _make_plot(self, xlabel, ylabel, legend):
        p = pg.PlotWidget()
        p.setBackground("w")
        p.showGrid(x=True, y=True, alpha=0.2)
        p.setLabel("bottom", xlabel)
        p.setLabel("left", ylabel)
        p.getViewBox().disableAutoRange(axis="x")
        p.setXRange(0, 2, padding=0)
        if legend:
            p.addLegend(offset=(10, 10))
        return p

    def _init_live_curves(self):
        p = self.live_plot
        self.mean_curve = p.plot([], [], pen=pg.mkPen("#2f6fed", width=2),
                                 name="mean")
        self.max_curve = p.plot([], [], pen=pg.mkPen(ORANGE, width=1),
                                name="max")
        self.fast_curve = p.plot([], [], pen=pg.mkPen("#8e44ad", width=1),
                                 name="fast max W8")
        self.thr_line = pg.InfiniteLine(
            angle=0, pen=pg.mkPen(RED, style=Qt.PenStyle.DashLine))
        self.fast_line = pg.InfiniteLine(
            angle=0, pen=pg.mkPen("#8e44ad", style=Qt.PenStyle.DotLine))
        self.base_line = pg.InfiniteLine(
            angle=0, pen=pg.mkPen(GRAY, style=Qt.PenStyle.DashLine))
        self.thr_dots = pg.ScatterPlotItem(size=6, pen=None,
                                          brush=pg.mkBrush(RED))
        for item in (self.thr_line, self.fast_line, self.base_line,
                     self.thr_dots):
            p.addItem(item)
        self.thr_line.setVisible(False)
        self.fast_line.setVisible(False)
        self.base_line.setVisible(False)

        # amplitude swing gets its own right-hand Y scale
        pi = p.getPlotItem()
        self.amp_vb = pg.ViewBox()
        pi.showAxis("right")
        pi.getAxis("right").setLabel("Amplitude swing")
        pi.scene().addItem(self.amp_vb)
        pi.getAxis("right").linkToView(self.amp_vb)
        self.amp_vb.setXLink(pi.vb)
        pi.vb.sigResized.connect(self._sync_amp_vb)
        self.amp_curve = pg.PlotCurveItem(pen=pg.mkPen(GREEN, width=1,
                                                       style=Qt.PenStyle.DashLine))
        self.amp_vb.addItem(self.amp_curve)
        self._sync_amp_vb()

        d = self.delta_plot
        bar_pen = (pg.mkPen("#2b3a8f", width=0.7)
                   if self.cfg.get("bar_borders") else None)
        self.delta_bars = pg.BarGraphItem(
            x=[], height=[], width=1.0,
            brush=pg.mkBrush(77, 107, 254, 170), pen=bar_pen)
        d.addItem(self.delta_bars)
        self.delta_median = pg.InfiniteLine(
            angle=0, pen=pg.mkPen(GRAY, style=Qt.PenStyle.DashLine))
        d.addItem(self.delta_median)

    def _sync_amp_vb(self):
        pi = self.live_plot.getPlotItem()
        self.amp_vb.setGeometry(pi.vb.sceneBoundingRect())
        self.amp_vb.linkedViewChanged(pi.vb, self.amp_vb.XAxis)

    def _enable_double_click_reset(self, plot):
        # pyqtgraph 0.14 has no double-click reset. The viewport event is
        # reliable; scene.sigMouseClicked often never reports double=True.
        self._dbl_plots[plot.viewport()] = plot
        plot.viewport().installEventFilter(self)

    def eventFilter(self, obj, ev):
        plot = self._dbl_plots.get(obj)
        if plot is not None and ev.type() == QEvent.Type.MouseButtonDblClick:
            self._reset_view(plot)
        elif (ev.type() == QEvent.Type.Wheel
              and isinstance(obj, (QSpinBox, QComboBox))
              and not obj.hasFocus()):
            return True  # stray wheel must not change timer/frames/rate
        return super().eventFilter(obj, ev)

    def _reset_view(self, plot):
        if plot is self.off_plot:
            self.off_autoy.setChecked(True)
            self._off_preset(None)
            return
        # X autorange is off (follow owns X), so autoRange() alone leaves the
        # range unchanged and follow restores it on the next tick.
        self.follow_cb.setChecked(False)
        self._clear_xlim()
        self._clear_ylim()
        self._live_preset(None)
        self.y_dyn.setChecked(True)
        self.autoy_cb.setChecked(True)
        for p in self._visible_plots():
            p.enableAutoRange(axis="y")
        self._force_redraw = True

    def _wire(self):
        self.use_mean_cb.toggled.connect(lambda _: self.persist())
        self.use_fast_cb.toggled.connect(lambda _: self.persist())
        self.automark_cb.toggled.connect(lambda _: self.persist())
        self.statfall_cb.toggled.connect(lambda _: self.persist())
        self.thr_edit.editingFinished.connect(self.persist)
        self.thr_fast_edit.editingFinished.connect(self.persist)
        self.label_edit.editingFinished.connect(self.persist)
        self.subject_edit.editingFinished.connect(self.persist)
        self.room_edit.editingFinished.connect(self.persist)
        self.timer_spin.valueChanged.connect(lambda _: self.persist())
        self.preroll_spin.valueChanged.connect(lambda _: self.persist())
        self.rate_combo.currentIndexChanged.connect(self._on_rate_change)
        for cb in self.show_vars.values():
            cb.toggled.connect(lambda _: self.persist())
        self.window_spin.valueChanged.connect(self._on_window_change)
        self.follow_cb.toggled.connect(lambda _: self.persist())
        self.autoy_cb.toggled.connect(self._on_auto_y)
        self.y_lock.toggled.connect(self._on_y_lock)
        self.y_dyn.clicked.connect(self._on_y_dynamic)
        self.bar_borders_cb.toggled.connect(self._on_bar_borders)
        self.view_combo.currentIndexChanged.connect(self._on_view_change)
        self.vp_toggle.toggled.connect(lambda _: self.persist())
        self.tabs.currentChanged.connect(self._on_tab_change)
        for wdg in (self.timer_spin, self.preroll_spin, self.window_spin,
                    self.rate_combo):
            wdg.installEventFilter(self)
        self.live_plot.getViewBox().sigRangeChangedManually.connect(
            self._on_manual_range)
        self.delta_plot.getViewBox().sigRangeChangedManually.connect(
            self._on_manual_range)
        self.delta_plot.getViewBox().sigXRangeChanged.connect(
            lambda *_: self._update_packet_axis())
        self._update_window_label()

    # ---------- settings ----------
    def _cfg_int(self, key, default):
        try:
            return int(float(self.cfg.get(key, default)))
        except (TypeError, ValueError):
            return default

    def _clamp_frames(self, value):
        try:
            value = int(value)
        except (TypeError, ValueError):
            value = 150
        return max(MIN_FRAMES, min(1200, value))

    def persist(self):
        show = dict(self.cfg.get("show", {}))
        show.update({k: v.isChecked() for k, v in self.show_vars.items()})
        self.cfg.update(
            threshold=_safe_float(self.thr_edit.text(), 3.0),
            thr_fast=_safe_float(self.thr_fast_edit.text(), 12.0),
            use_mean=self.use_mean_cb.isChecked(),
            use_fast=self.use_fast_cb.isChecked(),
            rate=int(self.rate_combo.currentData()),
            label=self.label_edit.text(),
            subject=self.subject_edit.text().strip(),
            room=self.room_edit.text().strip(),
            timer=str(self.timer_spin.value()),
            preroll=str(self.preroll_spin.value()),
            automark=self.automark_cb.isChecked(),
            use_statfall=self.statfall_cb.isChecked(),
            show=show,
            live_frames=self.window_spin.value(),
            follow=self.follow_cb.isChecked(),
            auto_y=self.autoy_cb.isChecked(),
            bar_borders=self.bar_borders_cb.isChecked(),
            packet_x_packets=self._packet_x_packets,
            view_controls=self.vp_toggle.isChecked())
        save_settings(self.cfg)

    def _set_class(self, name):
        self.label_edit.setText(name)
        self.persist()

    # ---------- status ----------
    def _status(self, msg, kind=None):
        color = {"good": GREEN, "bad": RED}.get(kind, "#333")
        self.status_msg.setStyleSheet(f"color: {color};")
        self.status_msg.setText(msg)

    def _update_status_info(self):
        port = self.reader.port or self.port_combo.currentData() or "no port"
        rssi = "—" if self._rssi is None else str(self._rssi)
        if self.banner.text() == "OFF":
            state, color = "OFF", GRAY
        elif self.ui.get("stat_alarm"):
            state, color = "FALL", ORANGE
        else:
            state = self.banner.text()
            color = {  "QUIET": GREEN, "MOTION": RED}.get(state, GRAY)
        self.status_info.setText(
            f"{port} | RSSI {rssi} | {self.reader.packets} pkts | "
            f"{self._rate:.0f}/s | "
            f"<span style='color:{color}; font-weight:600'>{state}</span>")

    def _set_banner(self, motion):
        self.ui["motion"] = motion
        self.banner.setText("MOTION" if motion else "QUIET")
        bg = RED if motion else GREEN
        self.banner.setStyleSheet(
            f"background-color: {bg}; color: white; border-radius: 6px;")
        self._automark_on_motion(motion)
        self._update_status_info()

    def _set_banner_off(self):
        self.banner.setText("OFF")
        self.banner.setStyleSheet(
            f"background-color: {GRAY}; color: white; border-radius: 6px;")
        self._update_status_info()

    def _set_fall_stat(self, state, alarm):
        self.ui["stat_state"] = state
        if alarm:
            text, bg = "FALL: ALARM", ORANGE
        elif state == "FALL":
            text, bg = "FALL: event", ORANGE
        elif state == "LIKELY":
            text, bg = "FALL: likely", GRAY
        elif state == "NO CALIB":
            text, bg = "FALL: NO CALIB", GRAY
        else:
            text, bg = "FALL: —", GRAY
        self.fall_stat.setText(text)
        self.fall_stat.setStyleSheet(
            f"background-color: {bg}; color: white; border-radius: 4px;"
            " padding: 4px 8px;")

    # ---------- ports / recording ----------
    def _refresh_ports(self):
        ports = classify_ports()
        current = self.port_combo.currentData()
        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        for dev, _esp, label in ports:
            self.port_combo.addItem(label, dev)
        esp_ports = [d for d, e, _ in ports if e]
        if esp_ports:
            idx = self.port_combo.findData(
                current if current in [d for d, _, _ in ports] else esp_ports[0])
            if idx >= 0:
                self.port_combo.setCurrentIndex(idx)
            self.port_state.setText(f"ESP32 on {esp_ports[0]}")
            self._status(f"ESP32 found on {esp_ports[0]} — ready", "good")
        elif ports:
            self.port_combo.setCurrentIndex(0)
            self.port_state.setText(f"{len(ports)} port(s), none look like ESP32")
            self._status("No ESP32 detected — select manually if listed", "bad")
        else:
            self.port_state.setText("no serial ports")
            self._status("No ESP32 found — plug in RX, then Refresh", "bad")
        self.port_combo.blockSignals(False)
        self._update_status_info()

    def _sync_buttons(self):
        recording = self.session.recording
        pending = self._pre_deadline is not None
        self.rec_btn.setEnabled(not recording and not pending)
        self.stop_btn.setEnabled(recording or pending)
        self.mark_btn.setEnabled(recording)
        self._set_rec_style(recording or pending)

    def _set_rec_style(self, active):
        self.rec_btn.setStyleSheet(
            _primary_style(RED if active else GREEN,
                           disabled_color=RED if active else "#c9cedd"))

    def _set_mark_style(self, open_):
        self.mark_btn.setStyleSheet(
            _primary_style(ORANGE if open_ else ACCENT))

    def start_record(self):
        if self.session.recording:
            return
        port = self.port_combo.currentData()
        if not port:
            QMessageBox.warning(self, "No port", "Select a serial port first.")
            return
        secs = self.timer_spin.value()
        pre = self.preroll_spin.value()
        if pre > 0 and self._pre_deadline is None:
            self._pre_deadline = time.monotonic() + pre
            self.big_timer.setText(f"{pre}")
            self._sync_buttons()
            self._pre_timer.start()
            self._status(f"starting in {pre}s — get into position…")
            return
        self._begin_record(port, secs)

    def _begin_record(self, port, secs):
        self._pre_deadline = None
        self._pre_timer.stop()
        try:
            path = self.session.start(
                port, self.label_edit.text().strip() or "capture", secs)
        except RuntimeError as e:
            self.big_timer.setText("ERR")
            self._status(str(e), "bad")
            QMessageBox.critical(
                self, "Serial port failed",
                f"{e}\n\nCheck cable, driver, port.")
            self._sync_buttons()
            return
        self.persist()
        self.ui["silent"] = 0
        self._sync_buttons()
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        self._status(f"recording → {path.name}", "good")

    def _pre_tick(self):
        if self._pre_deadline is None:
            return
        left = self._pre_deadline - time.monotonic()
        if left <= 0:
            self._begin_record(self.port_combo.currentData(),
                               self.timer_spin.value())
            return
        self.big_timer.setText(f"{left:.0f}")
        self._status(f"starting in {left:.0f}s — get into position…")

    def stop_record(self, auto=False):
        if self._pre_deadline is not None and not self.session.recording:
            self._pre_deadline = None
            self._pre_timer.stop()
            self.big_timer.setText("--")
            self._sync_buttons()
            self._status("delayed start cancelled")
            return
        if not self.session.recording:
            return
        if self._mark_open is not None:
            self.reader.cmds.put(("mark", "END", self._mark_label or "event"))
            self._mark_open = None
            self._mark_label = None
            self.mark_state.setText("")
            self._set_mark_style(False)
        path, n = self.session.stop()
        if not n and path:
            n = cached_count(path)  # Reader may have closed the window first
        note = self.note_edit.text().strip()
        if note and path:
            save_note(path, note)
            self.note_edit.clear()
        self._sync_buttons()
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        self.big_timer.setText("--")
        self._status(
            f"saved {path.name} — {n} packets"
            + (" (timer)" if auto else ""), "good" if n else "bad")
        self._refresh_list()
        self.tabs.setCurrentWidget(self.lib_tab)

    def toggle_mark(self):
        foc = QApplication.focusWidget()
        if isinstance(foc, (QLineEdit, QTextEdit, QPlainTextEdit,
                            QSpinBox)):
            return
        if not self.session.recording:
            return
        label = self.label_edit.text().strip() or "event"
        subj = self.subject_edit.text().strip() or None
        rm = self.room_edit.text().strip() or None
        if self._mark_open is None:
            self.reader.cmds.put(("mark", "START", label, None, 0, subj, rm))
            self._mark_open = self.reader.packets
            self._mark_label = label
            self.mark_state.setText("● MARKING… (Space to end)")
            self._set_mark_style(True)
        else:
            self.reader.cmds.put(("mark", "END", self._mark_label or label, None, 0, subj, rm))
            self._live_spans.append((self._mark_open, self.reader.packets))
            self._mark_open = None
            self._mark_label = None
            self.mark_state.setText("")
            self._set_mark_style(False)
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def _automark_on_motion(self, motion):
        if not self.automark_cb.isChecked() or not self.session.recording:
            return
        now = time.time()
        if (motion and self._mark_open is None
                and now > self.ui.get("am_cool", 0)):
            self.reader.cmds.put(("mark", "START", "auto"))
            self._mark_open = self.reader.packets
            self._mark_label = "auto"
            self.mark_state.setText("● AUTO-MARKING…")
            self._set_mark_style(True)
        elif (not motion and self._mark_open is not None
              and self._mark_label == "auto"):
            self.reader.cmds.put(("mark", "END", "auto"))
            self._live_spans.append((self._mark_open, self.reader.packets))
            self._mark_open = None
            self._mark_label = None
            self.mark_state.setText("")
            self._set_mark_style(False)
            self.ui["am_cool"] = now + 5

    def _on_tab_change(self, _idx):
        self.persist()
        if self.tabs.currentWidget() is self.live_tab:
            self.reader.live = True
            port = self.port_combo.currentData()
            if not (self.reader.port and self.reader.ser
                    and self.reader.ser.is_open):
                if not port:
                    self._status(
                        "Live: no port selected — pick one on Record", "bad")
                    return
                try:
                    check_port(port)
                    self.reader.cmds.put(("open", port))
                    self._status(f"Live: connected on {port}", "good")
                except RuntimeError as e:
                    self._status(f"Live: {e}", "bad")
        else:
            # keep the port open: closing asynchronously races a quick
            # switch to Record and would open an empty capture window
            self.reader.live = False

    # ---------- poll ----------
    def poll(self):
        latest = None
        err_seen = None
        try:
            while True:
                n, rssi, open_, err, buf = self.reader.stats.get_nowait()
                latest = n
                self._buf = buf
                self._port_open = open_
                self._rssi = rssi
                if err and err_seen is None:
                    err_seen = err
        except queue.Empty:
            pass

        now = time.time()
        if latest is not None:
            dt = now - self.ui["last_t"]
            # one rate per poll: a stats burst would divide by ~0
            self._rate = (max(0.0, (latest - self.ui["last_n"]) / dt)
                          if dt > 0 else 0.0)
            self.ui.update(last_n=latest, last_t=now)

        if err_seen:
            self._status(f"serial error: {err_seen}", "bad")
            self.big_timer.setText("ERR")
            if self.session.recording:
                self.stop_record()

        n = self.reader.packets if latest is None else latest
        msg = f"{n} pkts | {self._rate:.0f}/s"
        if self._rssi is not None:
            msg += f" | RSSI {self._rssi}"
        if self.session.recording:
            left = self.session.time_left(now)
            if self.session.deadline is not None:
                if left <= 0:
                    self.stop_record(auto=True)
                else:
                    self.big_timer.setText(f"{left:.0f}")
                    msg += f" | {left:.0f}s left"
            else:
                self.big_timer.setText(f"{left:.0f}s")
            if self.session.recording:
                msg += f"  → {self.session.path.name}"
                self.ui["silent"] = (self.ui["silent"] + 1
                                    if self._rate == 0 else 0)
                if self.ui["silent"] >= 12:
                    self._status(
                        "NO DATA for 3 s — board unplugged?", "bad")
        self.live_var.setText(msg)
        self._update_window_label()
        self._update_status_info()

    # ---------- window / x / y controls ----------
    def _update_window_label(self):
        n = self.window_spin.value()
        if self._rate > 0:
            self.window_secs.setText(f"≈ {n / self._rate:.1f} s")
        else:
            self.window_secs.setText("≈ — s")

    def _on_window_change(self, _value):
        self._force_redraw = True
        self._update_window_label()
        self.persist()

    def _on_rate_change(self, _idx):
        self.persist()
        self.draw_timer.setInterval(
            max(100, int(1000 / max(1, int(self.rate_combo.currentData())))))

    def _on_vp_toggle(self, shown):
        self.vp_body.setVisible(shown)
        self.vp_toggle.setText(
            "Viewport controls ▾" if shown else "Viewport controls ▸")

    def _on_manual_range(self, *_args):
        if not self.follow_cb.isChecked():
            return
        self.follow_cb.setChecked(False)

    def _clear_xlim(self):
        self._xlim = None
        self.xmin_edit.clear()
        self.xmax_edit.clear()

    def _clear_ylim(self):
        self._ylock = None
        self.ymin_edit.clear()
        self.ymax_edit.clear()

    def _apply_limits(self):
        xlo = _opt_float(self.xmin_edit.text())
        xhi = _opt_float(self.xmax_edit.text())
        ylo = _opt_float(self.ymin_edit.text())
        yhi = _opt_float(self.ymax_edit.text())
        if xlo is not None and xhi is not None and xlo >= xhi:
            self._status("ignored: X min must be < X max", "bad")
            return
        if ylo is not None and yhi is not None and ylo >= yhi:
            self._status("ignored: Y min must be < Y max", "bad")
            return
        self._xlim = (xlo, xhi) if (xlo is not None or xhi is not None) else None
        if xlo is not None or xhi is not None:
            self.follow_cb.setChecked(False)
        if ylo is not None or yhi is not None:
            cur = self._primary_plot().getViewBox().viewRange()[1]
            self._ylock = (cur[0] if ylo is None else ylo,
                           cur[1] if yhi is None else yhi)
            self.autoy_cb.blockSignals(True)
            self.autoy_cb.setChecked(False)
            self.autoy_cb.blockSignals(False)
            self.y_lock.blockSignals(True)
            self.y_lock.setChecked(True)
            self.y_lock.blockSignals(False)
            self._primary_plot().disableAutoRange(axis="y")
        elif self._ylock is not None:
            self.y_dyn.setChecked(True)
        self._force_redraw = True
        xt = ("auto" if self._xlim is None
              else f"[{self._xlim[0] if self._xlim[0] is not None else 'auto'}, "
                   f"{self._xlim[1] if self._xlim[1] is not None else 'auto'}]")
        yt = ("auto" if self._ylock is None
              else f"[{self._ylock[0]:.2f}, {self._ylock[1]:.2f}]")
        self._status(f"view: X {xt}  Y {yt}")

    def _auto_limits(self):
        self._clear_xlim()
        self._clear_ylim()
        self.y_dyn.setChecked(True)
        self.autoy_cb.setChecked(True)
        self.follow_cb.setChecked(True)
        for p in self._visible_plots():
            p.enableAutoRange(axis="y")
            p.autoRange()
        self._force_redraw = True
        self._status("view: auto")

    def _on_bar_borders(self, checked):
        self.delta_bars.setOpts(
            pen=pg.mkPen("#2b3a8f", width=0.7) if checked else None)
        self._force_redraw = True
        self.persist()

    def _update_packet_x_btn(self):
        self.packet_x_btn.setText(
            "Axis: packets" if self._packet_x_packets else "Axis: seconds")

    def _on_packet_x_unit(self):
        self._packet_x_packets = not self._packet_x_packets
        self._update_packet_x_btn()
        self._force_redraw = True
        self._update_packet_axis()
        self.persist()

    def _update_packet_axis(self):
        show_packets = (self.view_combo.currentData() != "windowed"
                        and self._packet_x_packets)
        want = "packets" if show_packets else "seconds"
        axis = self.delta_plot.getAxis("bottom")
        if want != self._packet_axis_unit:
            self.delta_plot.setLabel(
                "bottom", "Packets" if show_packets else "Seconds")
            if not show_packets:
                axis.setTicks(None)
            self._packet_axis_unit = want
        if not show_packets:
            return
        n, x0, step = self._packet_n, self._packet_x0, self._packet_step
        if n <= 0 or step <= 0:
            axis.setTicks([[]])
            return
        lo, hi = self.delta_plot.getViewBox().viewRange()[0]
        i0 = max(0, int(np.ceil((lo - x0) / step - 0.5)))
        i1 = min(n - 1, int(np.floor((hi - x0) / step - 0.5)))
        if i1 < i0:
            axis.setTicks([[]])
            return
        count = i1 - i0 + 1
        cands = [c for c in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000,
                             2000, 5000) if c <= max(1, count)]
        tick_step = min(cands, key=lambda c: abs(count / c - 8))
        first = int(np.ceil(i0 / tick_step)) * tick_step
        axis.setTicks([[(x0 + (i + 0.5) * step, str(i))
                        for i in range(first, i1 + 1, tick_step)]])

    def _on_y_dynamic(self):
        # user click only (setChecked elsewhere must not undo a Y lock)
        self._clear_ylim()
        self.autoy_cb.setChecked(True)
        for p in self._visible_plots():
            p.enableAutoRange(axis="y")
        self._force_redraw = True

    def _on_auto_y(self, checked):
        if checked:
            self._clear_ylim()
            self.y_dyn.setChecked(True)
            for p in self._visible_plots():
                p.enableAutoRange(axis="y")
        else:
            for p in self._visible_plots():
                p.disableAutoRange(axis="y")
        self.persist()

    def _on_y_lock(self, checked):
        if not checked:
            self._clear_ylim()
            if self.autoy_cb.isChecked():
                for p in self._visible_plots():
                    p.enableAutoRange(axis="y")
            self._force_redraw = True
            return
        p = self._primary_plot()
        lo, hi = p.getViewBox().viewRange()[1]
        self.autoy_cb.blockSignals(True)
        self.autoy_cb.setChecked(False)
        self.autoy_cb.blockSignals(False)
        p.disableAutoRange(axis="y")
        if hi > lo:
            self._ylock = (float(lo), float(hi))
            self.ymin_edit.setText(f"{lo:.2f}")
            self.ymax_edit.setText(f"{hi:.2f}")
        else:
            self._ylock = None
            self._ylock_pending = True
        self._force_redraw = True

    def _on_view_change(self, _idx):
        mode = self.view_combo.currentData()
        self.live_plot.setVisible(mode != "packet")
        self.delta_plot.setVisible(mode != "windowed")
        self.packet_x_btn.setEnabled(mode != "windowed")
        if mode == "both":
            self.delta_plot.setXLink(self.live_plot)
        else:
            self.delta_plot.setXLink(None)
        if self.y_lock.isChecked():
            self._ylock = None
            self._ylock_pending = True
        if self.autoy_cb.isChecked():
            for p in self._visible_plots():
                p.enableAutoRange(axis="y")
        self._force_redraw = True

    def _visible_plots(self):
        mode = self.view_combo.currentData()
        if mode == "packet":
            return [self.delta_plot]
        if mode == "windowed":
            return [self.live_plot]
        return [self.live_plot, self.delta_plot]

    def _primary_plot(self):
        if self.view_combo.currentData() == "packet":
            return self.delta_plot
        return self.live_plot

    def _set_x_all(self, lo, hi):
        if hi <= lo:
            return
        for p in self._visible_plots():
            p.setXRange(lo, hi, padding=0)

    def _live_preset(self, duration):
        if self._live_x1 <= self._live_x0:
            self._status("no live data yet", "bad")
            return
        self.follow_cb.setChecked(False)
        self._clear_xlim()
        lo = self._live_x0 if duration is None else self._live_x1 - duration
        self._set_x_all(lo, self._live_x1)
        self._status("last 5s" if duration == 5 else
                     "last 15s" if duration == 15 else
                     "last 30s" if duration == 30 else
                     "last 1m" if duration == 60 else "all data")

    def _apply_live_x(self):
        x0, x1 = self._live_x0, self._live_x1
        if self._xlim is not None:
            lo = x0 if self._xlim[0] is None else self._xlim[0]
            hi = x1 if self._xlim[1] is None else self._xlim[1]
            if hi > lo:
                self._set_x_all(lo, hi)
            return
        if not self.follow_cb.isChecked():
            return
        p = self._primary_plot()
        vr = p.getViewBox().viewRange()[0]
        span = vr[1] - vr[0]
        if not np.isfinite(span) or span <= 0:
            span = max(10.0, x1 - x0)
        self._set_x_all(x1 - span, x1)

    # ---------- live draw ----------
    def _draw_live_timer(self):
        try:
            self._draw_live()
        except Exception as e:
            self._status(f"plot error (retrying): {e}", "bad")
        finally:
            interval = max(100, int(
                1000 / max(1, int(self.rate_combo.currentData()))))
            self.draw_timer.start(interval)

    def _draw_live(self):
        frames, stamps = self.reader.snapshot_with_ts()
        if len(frames) < 25:
            return
        if self.reader.packets == self._drawn and not self._force_redraw:
            return
        self._force_redraw = False
        self._drawn = self.reader.packets

        nframes = self.window_spin.value()
        m = np.array(frames[-nframes:])
        st = np.array(stamps[-len(m):], dtype=float)
        if len(st) == len(m) and len(st) > 1 and np.isfinite(st).all():
            x_all = st - st[0]
        else:
            x_all = np.arange(len(m), dtype=float) / max(1.0, self._rate)
        feat = feature_series(m)
        feat8 = feature_series(m, W=8)["max"]
        var = feat["mean"]
        mode = self.view_combo.currentData()
        pdelta = (per_packet_series(m)["delta"]
                  if mode != "windowed" else None)
        xw = x_all[WINDOW - 1:] if len(x_all) >= WINDOW else x_all
        x8 = x_all[7:] if len(x_all) >= 8 else x_all
        self._live_x0, self._live_x1 = float(x_all[0]), float(x_all[-1])
        show = {k: v.isChecked() for k, v in self.show_vars.items()}

        self.mean_curve.setData(xw, var)
        self.max_curve.setData(xw, feat["max"])
        self.fast_curve.setData(x8, feat8)
        self.amp_curve.setData(xw, feat["amp"])
        self.mean_curve.setVisible(show["mean"])
        self.max_curve.setVisible(show["max"])
        self.fast_curve.setVisible(show["fast"])
        self.amp_curve.setVisible(show["amp"] and mode != "packet")

        thr = _safe_float(self.thr_edit.text(), 0.0) or None
        if thr and self.use_mean_cb.isChecked():
            over = np.nonzero(var > thr)[0]
            self.thr_dots.setData(xw[over], var[over])
            self.thr_dots.setVisible(show["thr"])
            self.thr_line.setValue(thr)
            self.thr_line.setVisible(show["thr"])
            cur = var[-1] > thr
            self.ui["over"], self.ui["under"] = (
                (self.ui["over"] + 1, 0) if cur
                else (0, self.ui["under"] + 1))
            if not self.ui["motion"] and self.ui["over"] >= 2:
                slow_hit = True
            elif self.ui["motion"] and self.ui["under"] >= 4:
                slow_hit = False
            else:
                slow_hit = self.ui["motion"]
        else:
            self.thr_dots.setData([], [])
            self.thr_dots.setVisible(False)
            self.thr_line.setVisible(False)
            slow_hit = False

        fthr = (_safe_float(self.thr_fast_edit.text(), 0.0)
                if self.use_fast_cb.isChecked() else None)
        if fthr and len(feat8):
            self.fast_line.setValue(fthr)
            self.fast_line.setVisible(show["thr"])
            fcur = feat8[-1] > fthr
            self.ui["fover"], self.ui["funder"] = (
                (self.ui["fover"] + 1, 0) if fcur
                else (0, self.ui["funder"] + 1))
            if not self.ui["fmotion"] and self.ui["fover"] >= 2:
                fast_hit = True
            elif self.ui["fmotion"] and self.ui["funder"] >= 4:
                fast_hit = False
            else:
                fast_hit = self.ui["fmotion"]
        else:
            self.fast_line.setVisible(False)
            fast_hit = self.ui["fmotion"]
        self.ui["fmotion"] = fast_hit

        # statistical fall detector (gated cascade): alarm needs motion +
        # latched FALL. Copied branch-for-branch from csi_recorder.py.
        stat_alarm = bool(self.ui.get("stat_alarm", False))
        try:
            if (statfall is not None and self.statfall_cb.isChecked()
                    and len(m) >= statfall.MIN_FRAMES):
                prof = self.ui.get("statprof")
                if prof is None:
                    self._set_fall_stat("NO CALIB", False)
                    stat_alarm = False
                    if self.ui.get("statlatch") is not None:
                        self.ui["statlatch"].alarm = False
                else:
                    st, info = statfall.detect(m, prof)
                    latch = self.ui.get("statlatch")
                    if latch is None:
                        latch = statfall.FallLatch()
                        self.ui["statlatch"] = latch
                    # stricter latch while uncalibrated (reliable=false)
                    latch.require = 2 if prof.reliable else 3
                    motion_now = bool(slow_hit or fast_hit)
                    if st == statfall.STATE_INCOMPLETE:
                        # true hold (Bug-1): no hit, no miss
                        stat_alarm = latch.update(st, info=info)
                    elif st == statfall.STATE_FALL and motion_now:
                        stat_alarm = latch.update(st, info=info)
                    else:
                        # shape without motion gate, or no shape:
                        # decay the latch, never latch on LIKELY
                        if st != statfall.STATE_FALL:
                            latch.update(statfall.STATE_NONE, info=info)
                        stat_alarm = latch.alarm
                    self._set_fall_stat(st, stat_alarm)
            else:
                if statfall is not None and self.statfall_cb.isChecked() \
                        and self.ui.get("statprof") is None:
                    self._set_fall_stat("NO CALIB", False)
                stat_alarm = bool(self.ui.get("statlatch").alarm) \
                    if self.ui.get("statlatch") is not None else False
        except Exception:
            stat_alarm = bool(self.ui.get("stat_alarm", False))
        self.ui["stat_alarm"] = stat_alarm

        if not self.use_mean_cb.isChecked() and not self.use_fast_cb.isChecked():
            self._set_banner_off()
        else:
            self._set_banner(slow_hit or fast_hit)

        # marks: absolute packet counters -> window x
        for plot, item in self._mark_items:
            plot.removeItem(item)
        self._mark_items.clear()
        base_pkt = self.reader.packets - len(m)
        spans = list(self._live_spans)
        if self._mark_open is not None:
            spans.append((self._mark_open, self.reader.packets))
        for s, e in spans:
            a = max(0, min(int(s) - base_pkt, len(x_all) - 1))
            b = max(0, min(int(e) - base_pkt, len(x_all) - 1))
            if b <= a:
                continue
            xa, xb = float(x_all[a]), float(x_all[b])
            for plot in self._visible_plots():
                region = pg.LinearRegionItem(
                    values=(xa, xb), movable=False,
                    brush=pg.mkBrush(39, 174, 96, 45),
                    pen=pg.mkPen(39, 174, 96, 120))
                region.setZValue(-20)
                plot.addItem(region)
                self._mark_items.append((plot, region))

        bm = baseline_mean()
        if bm is not None and show["base"]:
            self.base_line.setValue(bm)
            self.base_line.setVisible(mode != "packet")
        else:
            self.base_line.setVisible(False)

        if mode != "windowed":
            n = len(pdelta)
            if n:
                lo, hi = float(x_all[0]), float(x_all[-1])
                step = (hi - lo) / n if hi > lo else 1.0
                # Reader stamps when a USB chunk is parsed, so several
                # packets share a timestamp and others leave gaps. One
                # even slot per packet keeps every bar visible.
                xb = lo + (np.arange(n) + 0.5) * step
                widths = step * 0.9
            else:
                xb, widths, step = x_all, 0.1, 0.0
            self._packet_n = n
            self._packet_x0 = float(x_all[0])
            self._packet_step = step
            self.delta_bars.setOpts(x=xb, height=pdelta,
                                    width=np.maximum(widths, 1e-6))
            med = float(np.median(pdelta)) if n else 0.0
            self.delta_median.setValue(med)
            self.delta_median.setVisible(True)
            self.delta_plot.setTitle("Live CSI (packet)")
        if mode != "packet":
            self.live_plot.setTitle("Live CSI")

        primary = self._primary_plot()
        if self._ylock_pending:
            primary.getViewBox().autoRange()
            lo, hi = primary.getViewBox().viewRange()[1]
            if hi > lo:
                self._ylock = (float(lo), float(hi))
                self.ymin_edit.setText(f"{lo:.2f}")
                self.ymax_edit.setText(f"{hi:.2f}")
            self._ylock_pending = False
        if self._ylock is not None:
            primary.setYRange(*self._ylock, padding=0)

        self._apply_live_x()
        self._update_packet_axis()
        self._sync_amp_vb()
        self._update_status_info()
        self._update_window_label()

    # ---------- library ----------
    def _refresh_list(self):
        base = get_baseline()
        self.lib_list.clear()
        for p in list_capture_files():
            star = " ★" if base and p.resolve() == base.resolve() else ""
            note = " 📝" if p.with_suffix(".json").is_file() else ""
            item = QListWidgetItem(
                f"{p.name}{star}  ({cached_count(p)} pkts){note}")
            item.setData(Qt.ItemDataRole.UserRole, str(p))
            self.lib_list.addItem(item)

    def _selected_logs(self):
        return [Path(i.data(Qt.ItemDataRole.UserRole))
                for i in self.lib_list.selectedItems()]

    def _do_set_baseline(self):
        logs = self._selected_logs()
        if logs:
            set_baseline(logs[0])
            self._status(f"baseline → {logs[0].name}", "good")
            self._refresh_list()

    def _do_rename(self):
        logs = self._selected_logs()
        if len(logs) != 1:
            QMessageBox.information(self, "Rename",
                                    "Select exactly one recording.")
            return
        new, ok = QInputDialog.getText(
            self, "Rename", "New name (without extension):",
            text=logs[0].stem)
        if ok and new.strip():
            try:
                out = rename_capture(logs[0], new.strip())
            except OSError as e:
                QMessageBox.critical(self, "Rename failed", str(e))
                return
            self._status(f"renamed → {out.name}", "good")
            self._refresh_list()

    def _do_delete(self):
        logs = self._selected_logs()
        if not logs:
            return
        names = "\n".join(p.name for p in logs)
        ans = QMessageBox.question(
            self, "Delete", f"Delete {len(logs)} file(s)?\n{names}")
        if ans != QMessageBox.StandardButton.Yes:
            return
        for p in logs:
            delete_capture(p)
        self._status(f"deleted {len(logs)} file(s)", "good")
        self._refresh_list()

    def _on_lib_select(self):
        logs = self._selected_logs()
        if logs:
            note = load_note(logs[0])
            self.lib_note.setText(
                logs[0].name + (f" — note: {note}" if note else ""))

    # ---------- offline plotting ----------
    def _load_log(self, path):
        frames, _skipped, marks = csi_core.parse_log(path)
        if len(frames) == 0:
            return None
        feat = feature_series(frames)
        var = feat["mean"]
        ts, _ids = parse_timing(path)
        span, rate, _gaps = timing_summary(ts, _ids)
        if len(ts) >= 2 and np.isfinite(ts).all():
            x = (ts - ts[0]) / 1e6
        else:
            x = np.arange(len(frames), dtype=float)
        return {"frames": frames, "feat": feat, "var": var, "marks": marks,
                "x": x, "rate": rate, "span": span}

    def _off_reset(self):
        self.off_autoy.setChecked(True)
        self._off_preset(None)

    def _off_preset(self, duration):
        if self._off_x1 <= self._off_x0:
            self._status("plot a clip first", "bad")
            return
        if duration is None:
            self.off_plot.setXRange(self._off_x0, self._off_x1, padding=0)
        else:
            self.off_plot.setXRange(self._off_x1 - duration, self._off_x1,
                                    padding=0)

    def _off_auto_y(self, checked):
        if checked:
            self.off_plot.enableAutoRange(axis="y")
        else:
            self.off_plot.disableAutoRange(axis="y")

    def plot_selected(self):
        logs = self._selected_logs()
        if not logs:
            self._status("select a recording in Library first", "bad")
            return
        if len(logs) > 2:
            logs = logs[:2]
        self._plot_logs(logs)
        self.tabs.setCurrentWidget(self.plot_tab)

    def plot_vs_baseline(self):
        logs = self._selected_logs()
        base = get_baseline()
        if not logs or not base:
            QMessageBox.information(
                self, "Baseline",
                "Select a recording and set a baseline first.")
            return
        self._plot_logs([logs[0], base])
        self.tabs.setCurrentWidget(self.plot_tab)

    def _plot_logs(self, paths):
        loaded = []
        for p in paths:
            d = self._load_log(p)
            if d is not None:
                loaded.append((p, d))
        if not loaded:
            self._status("no valid CSI_DATA in selection", "bad")
            return
        self.off_plot.clear()
        self.off_plot.addLegend(offset=(10, 10))
        thr = _safe_float(self.thr_edit.text(), 0.0) or None
        xmax = 1.0
        for p, d in loaded:
            x = d["x"]
            var = d["var"]
            xw = x[:len(var)]
            self.off_plot.plot(xw, var, pen=pg.mkPen("#2f6fed", width=2),
                               name=f"{p.stem} ({var.mean():.2f})")
            if len(loaded) == 1:
                self.off_plot.plot(x[:len(d["feat"]["max"])],
                                   d["feat"]["max"],
                                   pen=pg.mkPen(ORANGE, width=1),
                                   name="max subcarrier")
                fast8 = feature_series(d["frames"], W=8)["max"]
                self.off_plot.plot(x[:len(fast8)], fast8,
                                   pen=pg.mkPen("#8e44ad", width=1),
                                   name="fast max W8")
            if thr and len(loaded) == 1:
                over = np.nonzero(var > thr)[0]
                self.off_plot.plot(xw[over], var[over], pen=None,
                                   symbol="o", symbolSize=5,
                                   symbolBrush=RED, symbolPen=None)
                self.off_plot.addLine(y=thr, pen=pg.mkPen(
                    RED, style=Qt.PenStyle.DashLine))
            xmax = max(xmax, float(x[-1]) if len(x) else 1.0)
            for label, start, end in mark_spans(d["marks"]):
                a = min(max(int(start), 0), max(len(x) - 1, 0))
                b = min(max(int(end) if end is not None
                            else len(x) - 1, 0), max(len(x) - 1, 0))
                xa = float(x[a]) if len(x) else 0.0
                xb = float(x[b]) if len(x) else 0.0
                if xb > xa:
                    region = pg.LinearRegionItem(
                        values=(xa, xb), movable=False,
                        brush=pg.mkBrush(39, 174, 96, 45),
                        pen=pg.mkPen(39, 174, 96, 120))
                    region.setZValue(-20)
                    self.off_plot.addItem(region)
        self.off_plot.setLabel("bottom", "Seconds")
        self.off_plot.setLabel("left", "Mean phase variance (rad²)")
        if len(loaded) == 2:
            (p1, d1), (p2, d2) = loaded
            ratio = d1["var"].mean() / d2["var"].mean()
            self.off_plot.setTitle(
                f"{p1.stem} vs {p2.stem} (ratio {ratio:.1f}x)")
            self._status(f"compared {p1.name} vs {p2.name}", "good")
        else:
            p, d = loaded[0]
            self.off_plot.setTitle(
                f"{p.stem}: {len(d['var']) + WINDOW - 1} packets, "
                f"{d['span']:.1f}s @ {d['rate']:.0f}Hz")
            self._status(f"plotted {p.name}", "good")
        self._off_x0, self._off_x1 = 0.0, xmax
        self.off_plot.setXRange(0, xmax, padding=0)
        self.off_plot.enableAutoRange(axis="y")

    # ---------- shutdown ----------
    def closeEvent(self, event):
        self.persist()
        self.poll_timer.stop()
        self.draw_timer.stop()
        self._pre_timer.stop()
        self.reader.cmds.put(("stop",))
        self.reader.cmds.put(("close",))
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    font = QFont()
    font.setPointSize(10)
    app.setFont(font)
    win = RecorderWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
