#!/usr/bin/env python3
"""CSI dataset recorder — UI only. All logic lives in csi_core.py.

Usage: python3 csi_recorder.py   (Linux needs Tk: sudo pacman -S tk)
"""
import queue
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import csi_core
from csi_core import (RATE_PRESETS, Reader, Session, baseline_mean,
                      check_port, classify_ports, count_packets,
                      delete_capture, feature_series, get_baseline,
                      list_capture_files, load_note, load_settings,
                      mark_spans, per_packet_series, propose_threshold,
                      rename_capture, save_note,
                      save_settings, set_baseline, variance_of)


def main():
    import tkinter as tk
    from tkinter import messagebox, simpledialog, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    import numpy as np
    from analyze_csi import variance_series, WINDOW
    try:
        import statistical_fall_detection as statfall
    except ImportError:
        statfall = None

    cfg = load_settings()
    reader = Reader()
    session = Session(reader)
    root = tk.Tk()
    root.title("CSI Recorder")
    root.geometry("780x760")

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=10, pady=(10, 0))
    status_var = tk.StringVar(value="plug in RX and press Refresh")
    status_lbl = tk.Label(root, textvariable=status_var, anchor="w", padx=6, pady=4)
    status_lbl.pack(fill="x", padx=10, pady=6)

    def status(msg, color=None):
        status_var.set(msg)
        status_lbl.config(bg={"bad": "#c0392b", "good": "#27ae60"}.get(color),
                          fg="white" if color else "black")

    def safe_float(var, default):
        try:
            return float(var.get())
        except (ValueError, tk.TclError):
            return default

    def persist():
        cfg.update(threshold=safe_float(thr_var, 3.0),
                   thr_fast=safe_float(thr_fast_var, 12.0),
                   use_mean=use_mean_var.get(), use_fast=use_fast_var.get(),
                   rate=rate_var.get(), label=label_var.get(),
                   subject=subject_var.get().strip(), room=room_var.get().strip(),
                   timer=timer_var.get(), preroll=preroll_var.get(),
                   automark=automark_var.get(),
                   use_statfall=use_statfall_var.get(),
                   show={k: v.get() for k, v in show_vars.items()})
        save_settings(cfg)

    def sync_rec_buttons():
        rec = not session.recording
        rec_btn.config(state="normal" if rec else "disabled")
        live_rec_btn.config(state="normal" if rec else "disabled")
        stop_btn.config(state="normal" if not rec else "disabled")
        live_stop_btn.config(state="normal" if not rec else "disabled")
        mark_btn.config(state="normal" if not rec else "disabled")

    ui = {"last_n": 0, "last_t": time.time(), "silent": 0,
          "over": 0, "under": 0, "motion": False,
          "fover": 0, "funder": 0, "fmotion": False,
          "statprof": None, "statlatch": None, "stat_state": "—"}
    if statfall is not None:
        try:
            ui["statprof"] = statfall.load_profile(HERE / "stat_calibration.json")
        except Exception:
            ui["statprof"] = None
        try:
            ui["statlatch"] = statfall.FallLatch()
        except Exception:
            ui["statlatch"] = None

    # ---------- shared: axis controls ----------
    def axis_box(parent, redraw):
        f = ttk.Frame(parent)
        f.pack(fill="x", pady=(4, 0))
        vars_ = {}
        for key, label in (("xmin", "X min"), ("xmax", "X max"),
                           ("ymin", "Y min"), ("ymax", "Y max")):
            ttk.Label(f, text=label + ":").pack(side="left")
            v = tk.StringVar()
            ttk.Entry(f, textvariable=v, width=7).pack(side="left", padx=(0, 8))
            vars_[key] = v

        def num(v):
            try:
                return float(v.get())
            except ValueError:
                return None

        def apply(_evt=None):
            redraw(num(vars_["xmin"]), num(vars_["xmax"]),
                   num(vars_["ymin"]), num(vars_["ymax"]))

        ttk.Button(f, text="Apply", command=apply).pack(side="left")
        ttk.Button(f, text="Auto", command=lambda: [v.set("") for v in vars_.values()] or redraw(None, None, None, None)).pack(side="left", padx=4)
        return vars_

    # ---------- tab: Record ----------
    rec = ttk.Frame(nb, padding=8)
    nb.add(rec, text="Record")
    port_var = tk.StringVar()
    prow = ttk.Frame(rec)
    prow.pack(fill="x")
    ttk.Label(prow, text="Port:").pack(side="left")
    port_menu = ttk.OptionMenu(prow, port_var, "")
    port_menu.pack(side="left", padx=4)
    ttk.Button(prow, text="Refresh", command=lambda: refresh_ports()).pack(side="left")
    port_state = tk.StringVar(value="no ports scanned")
    ttk.Label(prow, textvariable=port_state).pack(side="left", padx=8)

    setup = ttk.Frame(rec)
    setup.pack(fill="x", pady=(8, 0))
    ttk.Label(setup, text="Label:").pack(side="left")
    label_var = tk.StringVar(value=cfg.get("label", "walk"))
    ttk.Entry(setup, textvariable=label_var, width=10).pack(side="left", padx=4)
    ttk.Label(setup, text="Subject:").pack(side="left", padx=(8, 0))
    subject_var = tk.StringVar(value=cfg.get("subject", ""))
    ttk.Entry(setup, textvariable=subject_var, width=8).pack(side="left", padx=4)
    ttk.Label(setup, text="Room:").pack(side="left", padx=(8, 0))
    room_var = tk.StringVar(value=cfg.get("room", ""))
    ttk.Entry(setup, textvariable=room_var, width=12).pack(side="left", padx=4)
    ttk.Label(setup, text="Timer s (0=manual):").pack(side="left", padx=(12, 0))
    timer_var = tk.StringVar(value=str(cfg.get("timer", 15)))
    ttk.Entry(setup, textvariable=timer_var, width=5).pack(side="left", padx=4)
    ttk.Label(setup, text="Note:").pack(side="left", padx=(12, 0))
    note_var = tk.StringVar()
    ttk.Entry(setup, textvariable=note_var).pack(side="left", fill="x", expand=True, padx=4)

    brow = ttk.Frame(rec)
    brow.pack(fill="x", pady=8)
    rec_btn = ttk.Button(brow, text="● Record")
    rec_btn.pack(side="left", padx=4, ipadx=10, ipady=4)
    stop_btn = ttk.Button(brow, text="■ Stop", state="disabled")
    stop_btn.pack(side="left", padx=4, ipadx=10, ipady=4)
    ttk.Label(brow, text="Start in(s):").pack(side="left", padx=(12, 0))
    preroll_var = tk.StringVar(value=cfg.get("preroll", "5"))
    ttk.Entry(brow, textvariable=preroll_var, width=4).pack(side="left", padx=4)
    big_timer = tk.StringVar(value="--")
    tk.Label(brow, textvariable=big_timer, font=("TkDefaultFont", 44, "bold")).pack(side="right", padx=10)
    live_var = tk.StringVar(value="idle")
    ttk.Label(rec, textvariable=live_var).pack(anchor="w")

    # ---------- tab: Library ----------
    lib = ttk.Frame(nb, padding=8)
    nb.add(lib, text="Library")
    listbox = tk.Listbox(lib, height=6)
    listbox.pack(fill="both", expand=True)
    lrow = ttk.Frame(lib)
    lrow.pack(fill="x", pady=(4, 0))
    ttk.Button(lrow, text="★ Set as baseline",
               command=lambda: do_set_baseline()).pack(side="left")
    ttk.Button(lrow, text="Rename",
               command=lambda: do_rename()).pack(side="left", padx=6)
    ttk.Button(lrow, text="Delete",
               command=lambda: do_delete()).pack(side="left", padx=6)
    ttk.Button(lrow, text="Refresh list",
               command=lambda: refresh_list()).pack(side="right")

    # ---------- tab: Plot ----------
    plotf = ttk.Frame(nb, padding=8)
    nb.add(plotf, text="Plot")
    prow2 = ttk.Frame(plotf)
    prow2.pack(fill="x", pady=(0, 4))
    ttk.Button(prow2, text="Plot selected (1=single, 2=compare)",
               command=lambda: plot_sel()).pack(side="left")
    ttk.Button(prow2, text="Plot vs baseline",
               command=lambda: plot_vs_baseline()).pack(side="left", padx=6)
    fig = plt.Figure(figsize=(7, 3.0))
    plot_lim = {"xmin": None, "xmax": None, "ymin": None, "ymax": None}

    def redraw_plot(xmin, xmax, ymin, ymax):
        plot_lim.update(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        for ax in fig.axes:
            if xmin is None and xmax is None and ymin is None and ymax is None:
                ax.autoscale(True)
            else:
                ax.set_xlim(xmin, xmax)
                ax.set_ylim(ymin, ymax)
        canvas.draw()

    axis_box(plotf, redraw_plot)
    FigureCanvasTkAgg(fig, master=plotf).get_tk_widget().pack(fill="both", expand=True)
    canvas = fig.canvas

    # ---------- tab: Live ----------
    live = ttk.Frame(nb, padding=8)
    nb.add(live, text="Live")
    lctl = ttk.Frame(live)
    lctl.pack(fill="x")
    banner = tk.StringVar(value="—")
    banner_lbl = tk.Label(lctl, textvariable=banner, font=("TkDefaultFont", 20, "bold"),
                          width=10)
    banner_lbl.pack(side="left", padx=4)
    ttk.Label(lctl, text="Threshold:").pack(side="left", padx=(12, 0))
    thr_var = tk.DoubleVar(value=cfg.get("threshold", 3.0))
    thr_entry = ttk.Entry(lctl, textvariable=thr_var, width=6)
    thr_entry.pack(side="left", padx=4)
    use_mean_var = tk.BooleanVar(value=cfg.get("use_mean", True))
    ttk.Checkbutton(lctl, text="on", variable=use_mean_var,
                    command=lambda: persist()).pack(side="left")
    ttk.Label(lctl, text="Fast:").pack(side="left", padx=(12, 0))
    thr_fast_var = tk.DoubleVar(value=cfg.get("thr_fast", 12.0))
    ttk.Entry(lctl, textvariable=thr_fast_var, width=6).pack(side="left", padx=4)
    use_fast_var = tk.BooleanVar(value=cfg.get("use_fast", True))
    ttk.Checkbutton(lctl, text="on", variable=use_fast_var,
                    command=lambda: persist()).pack(side="left")
    ttk.Label(lctl, text="Rate:").pack(side="left", padx=(12, 0))
    rate_var = tk.IntVar(value=cfg.get("rate", 4))
    ttk.OptionMenu(lctl, rate_var, rate_var.get(), *RATE_PRESETS).pack(side="left")
    ttk.Label(lctl, text="Hz").pack(side="left")
    ttk.Button(lctl, text="Calibrate (15s quiet)",
               command=lambda: start_calibration()).pack(side="left", padx=(12, 0))
    pause_var = tk.StringVar(value="Pause")
    ttk.Button(lctl, textvariable=pause_var,
               command=lambda: toggle_pause()).pack(side="left", padx=(12, 0))
    ttk.Button(lctl, text="Snapshot",
               command=lambda: snapshot_live()).pack(side="left", padx=4)
    automark_var = tk.BooleanVar(value=cfg.get("automark", False))
    ttk.Checkbutton(lctl, text="Auto-mark on MOTION",
                     variable=automark_var,
                     command=lambda: persist()).pack(side="left", padx=(12, 0))
    # statistical fall detector (gated cascade — never touches MOTION banner)
    fallrow = ttk.Frame(live)
    fallrow.pack(fill="x", pady=(4, 0))
    fall_stat_var = tk.StringVar(value="FALL: —")
    fall_stat_lbl = tk.Label(fallrow, textvariable=fall_stat_var,
                             font=("TkDefaultFont", 14, "bold"), width=14)
    fall_stat_lbl.pack(side="left", padx=4)
    use_statfall_var = tk.BooleanVar(value=cfg.get("use_statfall", False))
    ttk.Checkbutton(fallrow, text="Stat fall",
                    variable=use_statfall_var,
                    command=lambda: persist()).pack(side="left")
    ttk.Button(fallrow, text="Calibrate Stat Fall",
               command=lambda: start_stat_calibration()).pack(side="left", padx=(12, 0))

    def set_fall_stat(state, alarm):
        """Separate FALL indicator. MOTION/QUIET banner untouched."""
        ui["stat_state"] = state
        if alarm:
            fall_stat_var.set("FALL: ALARM")
            fall_stat_lbl.config(bg="#c0392b", fg="white")
        elif state == "FALL":
            fall_stat_var.set("FALL: event")
            fall_stat_lbl.config(bg="#e67e22", fg="white")
        elif state == "LIKELY":
            fall_stat_var.set("FALL: likely")
            fall_stat_lbl.config(bg="#7f8c8d", fg="white")
        elif state == "NO CALIB":
            fall_stat_var.set("FALL: NO CALIB")
            fall_stat_lbl.config(bg="gray", fg="white")
        else:
            fall_stat_var.set("FALL: —")
            fall_stat_lbl.config(bg="gray", fg="white")

    def start_stat_calibration():
        if statfall is None:
            status("statistical_fall_detection.py missing", "bad")
            return
        status("stat-fall calibrating on stat_fall_captures/ …")
        import threading

        def work():
            try:
                prof, _details = statfall.calibrate(HERE / "stat_fall_captures")
                statfall.save_profile(prof, HERE / "stat_calibration.json")
                ui["statprof"] = prof
                ui["statlatch"] = statfall.FallLatch()
                msg = (f"stat-fall calibrated: fall={prof.n_fall} "
                       f"adl={prof.n_adl} empty={prof.n_empty} "
                       f"reliable={prof.reliable}")
                root.after(0, lambda: status(msg, "good" if prof.reliable else None))
            except Exception as e:
                root.after(0, lambda: status(f"stat-fall calibration failed: {e}", "bad"))
            root.after(0, lambda: set_fall_stat(
                "—" if ui["statprof"] is None else ui["stat_state"],
                bool(ui.get("stat_alarm", False))))

        threading.Thread(target=work, daemon=True).start()
    # trace toggles (persisted)
    trow = ttk.Frame(live)
    trow.pack(fill="x", pady=(4, 0))
    ttk.Label(trow, text="Show:").pack(side="left")
    show_vars = {}
    for key in ("mean", "max", "fast", "amp", "thr", "base"):
        v = tk.BooleanVar(value=cfg.get("show", {}).get(key, True))
        ttk.Checkbutton(trow, text=key, variable=v,
                        command=lambda: persist()).pack(side="left")
        show_vars[key] = v
    # view mode: not persisted — every launch opens the familiar layout
    vrow = ttk.Frame(live)
    vrow.pack(fill="x", pady=(4, 0))
    ttk.Label(vrow, text="View:").pack(side="left")
    view_var = tk.StringVar(value="windowed")
    for text, val in (("Windowed", "windowed"), ("Packet", "packet"),
                      ("Both", "both")):
        ttk.Radiobutton(vrow, text=text, value=val, variable=view_var,
                        command=lambda: on_view_change()).pack(side="left")
    # record-from-live (same session as Record tab)
    rrow = ttk.Frame(live)
    rrow.pack(fill="x", pady=(4, 0))
    live_rec_btn = ttk.Button(rrow, text="● Record")
    live_rec_btn.pack(side="left", padx=4)
    live_stop_btn = ttk.Button(rrow, text="■ Stop", state="disabled")
    live_stop_btn.pack(side="left", padx=4)
    ttk.Label(rrow, text="(uses Record-tab label/timer/note)").pack(side="left", padx=8)
    live_info = tk.StringVar(value="select the Live tab to connect")
    ttk.Label(live, textvariable=live_info).pack(anchor="w", pady=(4, 0))
    livefig = plt.Figure(figsize=(7, 3.0))
    livefig.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.15,
                            hspace=0.4)
    live_lim = {"xmin": None, "xmax": None, "ymin": None, "ymax": None}

    def valid_lim(lo, hi):
        return lo is not None and hi is not None and lo < hi

    def redraw_live(xmin, xmax, ymin, ymax):
        if not valid_lim(xmin, xmax) and (xmin is not None or xmax is not None):
            status("ignored: X min must be < X max", "bad")
            return
        if not valid_lim(ymin, ymax) and (ymin is not None or ymax is not None):
            status("ignored: Y min must be < Y max", "bad")
            return
        live_lim.update(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        if xmin is None and xmax is None and ymin is None and ymax is None:
            # shared Auto button: back to breathing, drop any Y freeze
            ymode_var.set("dynamic")
            ui["ylock"] = None
            ui["ylock_pending"] = False
        # X is a shared domain (both panels); Y limits apply to the variance
        # panel only — the delta panel always auto-scales (different unit).
        for a_ in livefig.axes:
            if valid_lim(xmin, xmax):
                a_.set_xlim(xmin, xmax)
        if livefig.axes and valid_lim(ymin, ymax):
            livefig.axes[0].set_ylim(ymin, ymax)
        livecanvas.draw()

    live_axis_vars = axis_box(live, redraw_live)
    # Y mode, Live-only (variance panel; delta always auto-scales).
    yrow = ttk.Frame(live)
    yrow.pack(fill="x", pady=(4, 0))
    ttk.Label(yrow, text="Y (variance):").pack(side="left")
    ymode_var = tk.StringVar(value="dynamic")
    y_dyn = ttk.Radiobutton(yrow, text="Dynamic", value="dynamic",
                            variable=ymode_var, command=lambda: on_ymode())
    y_lock = ttk.Radiobutton(yrow, text="Locked", value="locked",
                             variable=ymode_var, command=lambda: on_ymode())
    y_dyn.pack(side="left")
    y_lock.pack(side="left")

    def on_view_change():
        # Packet-only view has no variance panel: the Y lock is meaningless
        # there, so park the radios instead of letting them lie.
        st = "disabled" if view_var.get() == "packet" else "normal"
        y_dyn.config(state=st)
        y_lock.config(state=st)

    def on_ymode():
        if ymode_var.get() != "locked" or view_var.get() == "packet":
            return
        if livefig.axes:
            # Freeze exactly what's visible: no visual snap.
            lo, hi = livefig.axes[0].get_ylim()
            ui["ylock"] = (float(lo), float(hi))
            live_axis_vars["ymin"].set(f"{lo:.2f}")
            live_axis_vars["ymax"].set(f"{hi:.2f}")
        else:
            ui["ylock_pending"] = True  # capture on the next drawn frame
    FigureCanvasTkAgg(livefig, master=live).get_tk_widget().pack(fill="both", expand=True)
    livecanvas = livefig.canvas

    CAL_SECS = 15

    def start_calibration():
        if session.recording:
            messagebox.showwarning("Calibrate", "Stop the recording first.")
            return
        if not (reader.port and reader.ser and reader.ser.is_open):
            messagebox.showwarning("Calibrate",
                                   "No open port — open the Live tab first (it auto-connects).")
            return
        from datetime import datetime as _dt
        cal_path = (csi_core.CAPTURE_DIR /
                    f"calib_{_dt.now():%Y%m%d_%H%M%S}.log")
        reader.cmds.put(("start", str(cal_path)))
        reader.live = True
        ui["cal"] = {"t0": time.time(), "path": cal_path}
        rec_btn.config(state="disabled")
        status("calibrating — stay still / leave the room…", "good")
        root.after(250, cal_tick)

    def cal_accept_dialog(prop, prop_fast, n):
        """Returns (threshold|None, fast|None, set_baseline_bool)."""
        out = {}
        dlg = tk.Toplevel(root)
        dlg.title("Calibration result")
        dlg.transient(root)
        ttk.Label(dlg, text=f"Proposed thresholds (median + 3·MAD over {n} windows):\n"
                            f"mean {prop:.2f}   fast {prop_fast:.2f}").pack(padx=12, pady=8)
        trow = ttk.Frame(dlg)
        trow.pack(padx=12, pady=4)
        ttk.Label(trow, text="Mean:").pack(side="left")
        tval = tk.StringVar(value=str(round(prop, 2)))
        ttk.Entry(trow, textvariable=tval, width=8).pack(side="left", padx=6)
        ttk.Label(trow, text="Fast:").pack(side="left")
        fval = tk.StringVar(value=str(round(prop_fast, 2)))
        ttk.Entry(trow, textvariable=fval, width=8).pack(side="left", padx=6)
        as_base = tk.BooleanVar(value=True)
        ttk.Checkbutton(dlg, text="Also set capture as ★ baseline",
                        variable=as_base).pack(padx=12, pady=4)

        def done(ok):
            try:
                out["thr"] = float(tval.get()) if ok else None
                out["fast"] = float(fval.get()) if ok else None
            except ValueError:
                out["thr"] = out["fast"] = None
            out["base"] = bool(as_base.get()) if ok else False
            dlg.destroy()

        brow = ttk.Frame(dlg)
        brow.pack(padx=12, pady=8)
        ttk.Button(brow, text="Accept", command=lambda: done(True)).pack(side="left", padx=6)
        ttk.Button(brow, text="Discard", command=lambda: done(False)).pack(side="left", padx=6)
        dlg.grab_set()
        root.wait_window(dlg)
        return out.get("thr"), out.get("fast"), out.get("base", False)

    def cal_tick():
        cal = ui.get("cal")
        if not cal:
            return
        left = CAL_SECS - (time.time() - cal["t0"])
        if left > 0:
            live_info.set(f"calibrating… {left:.0f}s left — stay still")
            root.after(250, cal_tick)
            return
        ui["cal"] = None
        reader.cmds.put(("stop",))
        rec_btn.config(state="normal")
        frames = reader.snapshot()
        # only frames that arrived during the calibration window
        if len(frames) < 40:
            status("calibration failed: too few packets — check the link", "bad")
            return
        m = np.array(frames[-int(min(len(frames), 15 * 80)):])
        var = feature_series(m)["mean"]
        fast = feature_series(m, W=8)["max"]
        prop = propose_threshold(var)
        prop_fast = propose_threshold(fast)
        livefig.clear()
        ax = livefig.add_subplot(111)
        ax.plot(var, label="calibration")
        ax.axhline(prop, color="red", linestyle="--", label=f"proposed ({prop:.2f})")
        ax.set_xlabel("Packet index")
        ax.set_ylabel("Mean phase variance (rad^2)")
        ax.set_title("Calibration preview — accept only if room was quiet")
        ax.legend(fontsize="small")
        livefig.tight_layout()
        livecanvas.draw()
        ui["drawn"] = reader.packets  # don't overwrite preview next cycle
        ui["hold"] = True  # freeze live redraws while deciding
        ans, ans_fast, as_base = cal_accept_dialog(prop, prop_fast, len(var))
        if ans:
            thr_var.set(round(ans, 2))
            if ans_fast:
                thr_fast_var.set(round(ans_fast, 2))
            persist()
            msg = f"threshold → {ans:.2f} / fast {thr_fast_var.get():.2f} (calibrated, saved {cal['path'].name})"
            if as_base:
                set_baseline(cal["path"])
                refresh_list()
                msg += " ★ baseline"
            status(msg, "good")
        else:
            status(f"calibration discarded (capture kept: {cal['path'].name})", None)
        ui["hold"] = False

    # ---------- actions ----------
    def refresh_ports():
        ports = classify_ports()
        menu = port_menu["menu"]
        menu.delete(0, "end")
        for dev, esp, label in ports:
            menu.add_command(label=label, command=lambda v=dev: port_var.set(v))
        esp_ports = [d for d, e, _ in ports if e]
        if esp_ports:
            if port_var.get() not in [d for d, _, _ in ports]:
                port_var.set(esp_ports[0])
            port_state.set(f"ESP32 on {esp_ports[0]}")
            if not session.recording:
                rec_btn.config(state="normal")
            status(f"ESP32 found on {esp_ports[0]} — ready", "good")
        elif ports:
            port_var.set(ports[0][0])
            port_state.set(f"{len(ports)} port(s), none look like ESP32")
            status("No ESP32 detected — select manually if listed", "bad")
        else:
            port_var.set("")
            port_state.set("no serial ports")
            rec_btn.config(state="disabled")
            status("No ESP32 found — plug in RX, then Refresh", "bad")

    def start_record():
        port = port_var.get()
        if not port:
            messagebox.showwarning("No port", "Select a serial port first.")
            return
        try:
            secs = int(timer_var.get() or 0)
            pre = int(preroll_var.get() or 0)
        except ValueError:
            messagebox.showwarning("Bad input", "Timer and start-delay must be seconds (0 = off).")
            return
        if pre > 0 and ui.get("pre") is None:
            # walk-away countdown, then start for real
            ui["pre"] = time.time() + pre
            rec_btn.config(state="disabled")
            stop_btn.config(state="normal")  # Stop cancels the countdown
            status(f"starting in {pre}s — get into position…")
            root.after(250, pre_tick)
            return
        ui["pre"] = None
        try:
            path = session.start(port, label_var.get().strip() or "capture", secs)
        except RuntimeError as e:
            big_timer.set("ERR")
            status(str(e), "bad")
            messagebox.showerror("Serial port failed", f"{e}\n\nCheck cable, driver, port.")
            rec_btn.config(state="normal")
            return
        persist()
        ui["silent"] = 0
        sync_rec_buttons()
        root.focus()  # park focus so Space hits toggle_mark, not buttons
        status(f"recording → {path.name}", "good")

    def pre_tick():
        if ui.get("pre") is None:  # cancelled via Stop
            return
        left = ui["pre"] - time.time()
        if left <= 0:
            start_record()
            return
        big_timer.set(f"{left:.0f}")
        status(f"starting in {left:.0f}s — get into position…")
        root.after(250, pre_tick)

    def stop_record(auto=False):
        if ui.get("pre") is not None and not session.recording:
            ui["pre"] = None  # cancel pending delayed start
            sync_rec_buttons()
            big_timer.set("--")
            status("delayed start cancelled")
            return
        if not session.recording:
            return
        if ui.get("mark_open") is not None:  # never leave a dangling interval
            reader.cmds.put(("mark", "END", label_var.get().strip() or "event"))
            ui["mark_open"] = None
            mark_state.set("")
        path, n = session.stop()
        note = note_var.get().strip()
        if note and path:
            save_note(path, note)
            note_var.set("")
        sync_rec_buttons()
        root.focus()
        big_timer.set("--")
        status(f"saved {path.name} — {n} packets" + (" (timer)" if auto else ""),
               "good" if n else "bad")
        refresh_list()
        nb.select(lib)

    rec_btn.config(command=start_record)
    stop_btn.config(command=lambda: stop_record())
    live_rec_btn.config(command=start_record)
    live_stop_btn.config(command=lambda: stop_record())
    mark_btn = ttk.Button(brow, text="◎ Mark", state="disabled")
    mark_btn.pack(side="left", padx=4, ipadx=10, ipady=4)
    mark_state = tk.StringVar(value="")
    tk.Label(brow, textvariable=mark_state, foreground="red",
             font=("TkDefaultFont", 11, "bold")).pack(side="left", padx=8)

    def toggle_mark(_evt=None):
        # Space is also "activate button" / "type space": ignore it while
        # typing in entries, and park focus after clicks (see below).
        foc = root.focus_get()
        if foc and foc.winfo_class() in ("Entry", "TEntry", "Text"):
            return
        if not session.recording:
            return
        subj = subject_var.get().strip() or None
        rm = room_var.get().strip() or None
        if ui.get("mark_open") is None:
            reader.cmds.put(("mark", "START", label_var.get().strip() or "event",
                             None, 0, subj, rm))
            ui["mark_open"] = ui["last_n"]
            mark_state.set("● MARKING… (Space to end)")
        else:
            reader.cmds.put(("mark", "END", label_var.get().strip() or "event",
                             None, 0, subj, rm))
            ui.setdefault("live_spans", []).append((ui["mark_open"], ui["last_n"]))
            ui["mark_open"] = None
            mark_state.set("")
        root.focus()  # park focus so Space doesn't retrigger buttons

    mark_btn.config(command=toggle_mark)
    root.bind("<space>", toggle_mark)

    def toggle_pause(_evt=None):
        foc = root.focus_get()
        if foc and foc.winfo_class() in ("Entry", "TEntry", "Text"):
            return
        ui["paused"] = not ui.get("paused")
        pause_var.set("Resume" if ui["paused"] else "Pause")
        status("live feed paused (recording unaffected)" if ui["paused"] else "live feed resumed")
        root.focus()

    root.bind("p", toggle_pause)
    root.bind("P", toggle_pause)

    def snapshot_live():
        from datetime import datetime as _dt
        out = (csi_core.CAPTURE_DIR /
               f"live_{_dt.now():%Y%m%d_%H%M%S}.png")
        csi_core.CAPTURE_DIR.mkdir(exist_ok=True)
        livefig.savefig(out, dpi=100)
        status(f"snapshot → {out.name}", "good")

    def automark_on_motion(motion):
        """Opt-in: open mark on MOTION, close on QUIET. Only while recording;
        5 s cooldown after each close so borderline flicker doesn't spam."""
        if not automark_var.get() or not session.recording:
            return
        now = time.time()
        if motion and ui.get("mark_open") is None and now > ui.get("am_cool", 0):
            reader.cmds.put(("mark", "START", "auto"))
            ui["mark_open"] = ui["last_n"]
            mark_state.set("● AUTO-MARKING…")
        elif not motion and ui.get("mark_open") is not None:
            reader.cmds.put(("mark", "END", "auto"))
            ui.setdefault("live_spans", []).append((ui["mark_open"], ui["last_n"]))
            ui["mark_open"] = None
            mark_state.set("")
            ui["am_cool"] = now + 5

    def selected_logs():
        return [csi_core.CAPTURE_DIR / listbox.get(i).split(" ★")[0].rsplit("  (", 1)[0]
                for i in listbox.curselection()]

    def draw(ax_fig, logs, title, thr=None):
        ax_fig.clear()
        ax = ax_fig.add_subplot(111)
        for log in logs:
            var = variance_series(log)
            ax.plot(var, label=f"{log.stem} ({var.mean():.2f})")
            ax.plot(np.nonzero(var > (thr or 0))[0], var[var > (thr or 0)], ".",
                    color="red", markersize=3)
            _, _, marks = csi_core.parse_log(log)
            for label, start, end in mark_spans(marks):
                ax.axvspan(start, end if end is not None else start,
                           color="green", alpha=0.2)
        ax.set_xlabel(f"Packet index (window={WINDOW})")
        ax.set_ylabel("Mean phase variance (rad^2)")
        ax.set_title(title)
        if thr:
            ax.axhline(thr, color="red", linestyle=":", label=f"threshold {thr}")
        ax.legend(fontsize="small")
        lim = plot_lim if ax_fig is fig else live_lim
        ax.set_xlim(lim["xmin"], lim["xmax"])
        ax.set_ylim(lim["ymin"], lim["ymax"])
        ax_fig.tight_layout()

    def plot_sel():
        logs = selected_logs()
        if not logs:
            return
        thr = safe_float(thr_var, 0.0) or None
        if len(logs) == 1:
            draw(fig, logs, logs[0].name, thr)
            note = f"plotted {logs[0].name}"
        else:
            a, b = logs[:2]
            va, vb = variance_series(a), variance_series(b)
            draw(fig, logs[:2], f"{a.stem} vs {b.stem} ({va.mean()/vb.mean():.1f}x)", thr)
            note = f"compared {a.name} vs {b.name}"
        canvas.draw()
        status(note, "good")
        nb.select(plotf)

    def plot_vs_baseline():
        logs = selected_logs()
        base = get_baseline()
        if not logs or not base:
            messagebox.showinfo("Baseline", "Select a recording and set a baseline first.")
            return
        a = logs[0]
        va, vb = variance_series(a), variance_series(base)
        draw(fig, [a, base], f"{a.stem} vs {base.stem} ({va.mean()/vb.mean():.1f}x)",
             safe_float(thr_var, 0.0) or None)
        canvas.draw()
        status(f"compared {a.name} vs {base.name}", "good")
        nb.select(plotf)

    def do_set_baseline():
        logs = selected_logs()
        if logs:
            set_baseline(logs[0])
            status(f"baseline → {logs[0].name}", "good")
            refresh_list()

    def do_delete():
        logs = selected_logs()
        if not logs:
            return
        names = "\n".join(p.name for p in logs)
        if not messagebox.askyesno("Delete", f"Delete {len(logs)} file(s)?\n{names}"):
            return
        for p in logs:
            delete_capture(p)
        status(f"deleted {len(logs)} file(s)", "good")
        refresh_list()

    def do_rename():
        logs = selected_logs()
        if len(logs) != 1:
            messagebox.showinfo("Rename", "Select exactly one recording.")
            return
        new = simpledialog.askstring("Rename", "New name (without extension):",
                                     initialvalue=logs[0].stem)
        if new and new.strip():
            try:
                out = rename_capture(logs[0], new.strip())
            except OSError as e:
                messagebox.showerror("Rename failed", str(e))
                return
            status(f"renamed → {out.name}", "good")
            refresh_list()

    def refresh_list():
        base = get_baseline()
        sel = set(listbox.curselection())
        listbox.delete(0, "end")
        for p in list_capture_files():
            mark = " ★" if base and p.resolve() == base.resolve() else ""
            note = " 📝" if p.with_suffix(".json").is_file() else ""
            listbox.insert("end", f"{p.name}{mark}  ({count_packets(p)} pkts){note}")
        for i in sel:
            if i < listbox.size():
                listbox.select_set(i)

    def on_select(_evt):
        logs = selected_logs()
        if logs:
            note = load_note(logs[0])
            status(logs[0].name + (f" — note: {note}" if note else ""))

    listbox.bind("<<ListboxSelect>>", on_select)

    def ensure_live_port():
        """Auto-connect when entering Live; release when leaving (unless recording)."""
        persist()
        if nb.tab(nb.select(), "text") == "Live":
            reader.live = True
            if not (reader.port and reader.ser and reader.ser.is_open):
                port = port_var.get()
                if not port:
                    status("Live: no port selected — pick one on the Record tab", "bad")
                    return
                try:
                    check_port(port)
                    reader.cmds.put(("open", port))
                    status(f"Live: connected on {port}", "good")
                except RuntimeError as e:
                    status(f"Live: {e}", "bad")
        else:
            reader.live = False
            if not session.recording and reader.port:
                reader.cmds.put(("close",))

    nb.bind("<<NotebookTabChanged>>", lambda _e: ensure_live_port())

    def poll():
        try:
            while True:
                n, rssi, open_, err, buf = reader.stats.get_nowait()
                ui["buf"] = buf
                if err:
                    status(f"serial error: {err}", "bad")
                    big_timer.set("ERR")
                    if session.recording:
                        stop_record()
                        break
                now = time.time()
                dt = now - ui["last_t"]
                rate = (n - ui["last_n"]) / dt if dt > 0 else 0
                ui.update(last_n=n, last_t=now)
                msg = f"{n} pkts | {rate:.0f}/s" + (f" | RSSI {rssi}" if rssi is not None else "")
                if session.recording:
                    left = session.time_left(now)
                    if session.deadline is not None:
                        if left <= 0:
                            stop_record(auto=True)
                            break
                        big_timer.set(f"{left:.0f}")
                        msg += f" | {left:.0f}s left"
                    else:
                        big_timer.set(f"{left:.0f}s")
                    msg += f"  → {session.path.name}"
                    ui["silent"] = ui["silent"] + 1 if rate == 0 else 0
                    if ui["silent"] >= 12:
                        status("NO DATA for 3 s — board unplugged?", "bad")
                live_var.set(msg)
        except queue.Empty:
            pass
        root.after(250, poll)

    def live_draw():
        try:
            thr = safe_float(thr_var, 0.0) or None
            frames = reader.snapshot() if reader.live else []
            # NOTE: compare the monotonic packet counter, not buffer length —
            # the deque is maxlen-capped, so len() stops changing once full
            # and the tab would freeze seconds after opening.
            if (nb.tab(nb.select(), "text") == "Live" and len(frames) > 25
                    and reader.packets != ui.get("drawn")
                    and not ui.get("hold") and not ui.get("paused")):
                ui["drawn"] = reader.packets
                mode = view_var.get()  # windowed | packet | both (not persisted)
                m = np.array(frames[-150:])
                feat = feature_series(m)
                feat8 = feature_series(m, W=8)["max"]
                pdelta = (per_packet_series(m)["delta"]
                          if mode != "windowed" else None)
                var = feat["mean"]
                show = {k: v.get() for k, v in show_vars.items()}
                livefig.clear()
                ax_var = None
                if mode != "packet":
                    ax_var = (livefig.add_subplot(2, 1, 1) if mode == "both"
                              else livefig.add_subplot(111))
                    ax = ax_var
                if ax_var is not None:
                    if show["mean"]:
                        ax.plot(var, label=f"live mean ({var.mean():.2f})")
                    if show["max"]:
                        ax.plot(feat["max"], label=f"live max ({feat['max'].mean():.2f})",
                                color="orange", linewidth=1)
                    if show["fast"]:
                        ax.plot(feat8, label=f"fast max W8 ({feat8.mean():.2f})",
                                color="purple", linewidth=1)
                    ax2 = ax.twinx()
                    if show["amp"]:
                        ax2.plot(feat["amp"], label="amp swing", color="green",
                                 linewidth=1, linestyle="--")
                        ax2.set_ylabel("Amplitude swing")
                    h1, l1 = ax.get_legend_handles_labels()
                    h2, l2 = ax2.get_legend_handles_labels()
                if thr and use_mean_var.get():
                    over = np.nonzero(var > thr)[0]
                    if show["thr"] and ax_var is not None:
                        ax.plot(over, var[over], ".", color="red", markersize=4)
                        ax.axhline(thr, color="red", linestyle=":", label=f"threshold {thr}")
                    cur = var[-1] > thr
                    ui["over"], ui["under"] = (ui["over"] + 1, 0) if cur else (0, ui["under"] + 1)
                    if not ui["motion"] and ui["over"] >= 2:
                        slow_hit = True
                    elif ui["motion"] and ui["under"] >= 4:
                        slow_hit = False
                    else:
                        slow_hit = ui["motion"]
                else:
                    slow_hit = False
                try:
                    fthr = thr_fast_var.get() if use_fast_var.get() else None
                except (ValueError, tk.TclError):
                    fthr = None
                if fthr and len(feat8):
                    if show["thr"] and ax_var is not None:
                        ax.axhline(fthr, color="purple", linestyle=":",
                                   label=f"fast thr {fthr}")
                    fcur = feat8[-1] > fthr
                    ui["fover"], ui["funder"] = (ui["fover"] + 1, 0) if fcur else (0, ui["funder"] + 1)
                    if not ui["fmotion"] and ui["fover"] >= 2:
                        fast_hit = True
                    elif ui["fmotion"] and ui["funder"] >= 4:
                        fast_hit = False
                    else:
                        fast_hit = ui["fmotion"]
                else:
                    fast_hit = ui["fmotion"]
                ui["fmotion"] = fast_hit
                # statistical fall detector (gated cascade): runs on the
                # same 150-frame slice; alarm needs motion + latched FALL.
                stat_alarm = bool(ui.get("stat_alarm", False))
                try:
                    if (statfall is not None and use_statfall_var.get()
                            and len(m) >= statfall.MIN_FRAMES):
                        prof = ui.get("statprof")
                        if prof is None:
                            set_fall_stat("NO CALIB", False)
                            stat_alarm = False
                            if ui.get("statlatch") is not None:
                                ui["statlatch"].alarm = False
                        else:
                            st, info = statfall.detect(m, prof)
                            latch = ui.get("statlatch")
                            if latch is None:
                                latch = statfall.FallLatch()
                                ui["statlatch"] = latch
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
                            set_fall_stat(st, stat_alarm)
                    else:
                        if statfall is not None and use_statfall_var.get() \
                                and ui.get("statprof") is None:
                            set_fall_stat("NO CALIB", False)
                        stat_alarm = bool(ui.get("statlatch").alarm) \
                            if ui.get("statlatch") is not None else False
                except Exception:
                    stat_alarm = bool(ui.get("stat_alarm", False))
                ui["stat_alarm"] = stat_alarm
                if not use_mean_var.get() and not use_fast_var.get():
                    banner.set("OFF")
                    banner_lbl.config(bg="gray", fg="white")
                else:
                    set_banner(slow_hit or fast_hit)
                # marked spans: absolute packet coords -> current window coords
                base = reader.packets - len(frames)
                spans = list(ui.get("live_spans", []))
                if ui.get("mark_open") is not None:
                    spans.append((ui["mark_open"], reader.packets))
                # spans are (start, end) packet pairs — not the 3-tuples that
                # csi_core.mark_spans returns for file marks. Unpack as two.
                if ax_var is not None:
                    for s, e in spans:
                        a, b = max(s - base, 0), max((e if e is not None else s) - base, 0)
                        if b > 0 and a < len(var):
                            ax.axvspan(a, min(b, len(var)), color="green", alpha=0.25)
                    bm = baseline_mean()
                    if bm is not None and show["base"]:
                        ax.axhline(bm, linestyle="--", label=f"baseline ({bm:.2f})")
                if mode != "windowed":
                    # Companion panel: raw per-packet activity under the
                    # smeared windowed trace. Own Y scale (different unit);
                    # packet j of m is absolute packet (packets - len(m) + j).
                    axd = (livefig.add_subplot(2, 1, 2, sharex=ax_var)
                           if mode == "both" else livefig.add_subplot(111))
                    n = len(pdelta)
                    axd.bar(range(n), pdelta, color="C0", alpha=0.7,
                            label="per-packet |Δamp|")
                    med = float(np.median(pdelta)) if n else 0.0
                    axd.axhline(med, color="gray", linestyle="--",
                                linewidth=1, label=f"median ({med:.2f})")
                    base_p = reader.packets - len(m)
                    for s, e in spans:
                        a, b = max(s - base_p, 0), max((e if e is not None else s) - base_p, 0)
                        if b > 0 and a < n:
                            axd.axvspan(a, min(b, n), color="green", alpha=0.25)
                    axd.set_ylabel("Mean |Δamp| / packet")
                    axd.legend(fontsize="small", loc="lower right")
                    if mode == "packet":
                        axd.set_xlabel("Packet index (last ~150)")
                        axd.set_title("Live CSI (packet)")
                if ax_var is not None:
                    ax.set_xlabel("Packet index (last ~150)")
                    ax.set_ylabel("Mean phase variance (rad^2)")
                    ax.set_title("Live CSI")
                    lines = h1 + h2
                    labels = l1 + l2
                    ax.legend(lines, labels, fontsize="small")
                # Limits: filled Y entries beat everything; else the Y lock;
                # else autoscale. Y applies to the variance panel only.
                if valid_lim(live_lim["xmin"], live_lim["xmax"]):
                    for a_ in livefig.axes:
                        a_.set_xlim(live_lim["xmin"], live_lim["xmax"])
                yl = None
                if valid_lim(live_lim["ymin"], live_lim["ymax"]):
                    yl = (live_lim["ymin"], live_lim["ymax"])
                elif (ymode_var.get() == "locked" and ui.get("ylock")
                        and ax_var is not None):
                    yl = ui["ylock"]
                if yl is not None and ax_var is not None:
                    ax_var.set_ylim(*yl)
                if (ui.get("ylock_pending") and ax_var is not None
                        and livefig.axes):
                    # freeze exactly what's visible: no visual snap
                    lo, hi = ax_var.get_ylim()
                    ui["ylock"] = (float(lo), float(hi))
                    ui["ylock_pending"] = False
                    live_axis_vars["ymin"].set(f"{lo:.2f}")
                    live_axis_vars["ymax"].set(f"{hi:.2f}")
                    ax_var.set_ylim(lo, hi)
                livecanvas.draw()
                buf = ui.get("buf", 0)
                backlog = (f" | serial buf {buf}B"
                           + (" ⚠LAG" if buf and buf > 20000 else ""))
                live_info.set(f"{reader.packets} pkts | {len(frames)} buffered | "
                              + (f"RSSI {reader.rssi}" if reader.rssi is not None else "")
                              + backlog)
        except Exception as e:  # never break the reschedule chain: a dead tab looks frozen
            live_info.set(f"plot error (retrying): {e}")
        finally:
            interval = max(100, int(1000 / max(1, rate_var.get())))
            root.after(interval, live_draw)

    def set_banner(motion):
        ui["motion"] = motion
        banner.set("MOTION" if motion else "QUIET")
        banner_lbl.config(bg="#c0392b" if motion else "#27ae60", fg="white")
        automark_on_motion(motion)

    def on_close():
        persist()
        reader.cmds.put(("stop",))
        reader.cmds.put(("close",))
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    refresh_ports()
    refresh_list()
    set_banner(False)
    root.after(250, poll)
    root.after(500, live_draw)
    root.mainloop()


if __name__ == "__main__":
    main()
