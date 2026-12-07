"""AutoTimer - desktop app for automatic osu! / StepMania timing.

Drop songs in, press Auto-time. Runs auto_osu_bpm.py (the engine) in the background and shows
the red lines, a tempo graph, a click-track preview and one-click export to osu! / ArrowVortex.
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import webbrowser
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except ImportError:
    HAS_DND = False

APP = Path(__file__).resolve().parent
ENGINE = APP / "auto_osu_bpm.py"
PY = APP / ".venv" / "Scripts" / "python.exe"
CFG = APP / "settings.json"
AUDIO_EXT = {".ogg", ".mp3", ".wav", ".flac", ".m4a", ".opus", ".aac", ".wma", ".webm", ".mp4", ".mkv"}
AV_RELEASES = "https://github.com/uvcat7/ArrowVortex/releases"
DEFAULT_OUT = Path(os.path.expandvars(r"%USERPROFILE%")) / "Documents" / "AutoTimer Output"

BG, PANEL, PANEL2, LINE = "#14151b", "#1d1f29", "#252836", "#323647"
TEXT, MUTED, ACCENT, ACCENT2, GOOD, BAD = "#e9e9f2", "#8b90a6", "#ff66aa", "#66ccff", "#7be0a0", "#ff7b7b"
FONT = "Segoe UI"


def load_cfg() -> dict:
    try:
        return json.loads(CFG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_cfg(c: dict) -> None:
    try:
        CFG.write_text(json.dumps(c, indent=1), encoding="utf-8")
    except Exception:
        pass


def fmt_time(ms: float) -> str:
    ms = max(0, int(round(ms)))
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


class AutoTimer:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.cfg = load_cfg()
        self.files: list[Path] = []
        self.results: dict[str, dict] = {}  # source path -> result json
        self.current: dict | None = None
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue = queue.Queue()
        self.running = False
        self.stage_base = 0.0

        root.title("AutoTimer - automatic osu! timing")
        root.geometry("1200x820")
        root.minsize(1000, 760)
        root.configure(bg=BG)
        self._style()
        self._build()
        root.after(60, self._poll)
        root.protocol("WM_DELETE_WINDOW", self._close)

    # ------------------------------------------------------------------ look
    def _style(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".", background=PANEL, foreground=TEXT, fieldbackground=PANEL2, bordercolor=LINE,
                    lightcolor=PANEL, darkcolor=PANEL, font=(FONT, 10))
        s.configure("TFrame", background=PANEL)
        s.configure("Bg.TFrame", background=BG)
        s.configure("TLabel", background=PANEL, foreground=TEXT)
        s.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=(FONT, 9))
        s.configure("H.TLabel", background=PANEL, foreground=TEXT, font=(FONT, 11, "bold"))
        s.configure("Title.TLabel", background=BG, foreground=TEXT, font=(FONT, 20, "bold"))
        s.configure("Sub.TLabel", background=BG, foreground=MUTED, font=(FONT, 10))
        s.configure("Stage.TLabel", background=BG, foreground=TEXT, font=(FONT, 10))
        s.configure("TCheckbutton", background=PANEL, foreground=TEXT)
        s.configure("TRadiobutton", background=PANEL, foreground=TEXT)
        s.map("TRadiobutton", background=[("active", PANEL)])
        s.map("TCheckbutton", background=[("active", PANEL)])
        s.configure("TCombobox", arrowcolor=TEXT, foreground=TEXT, selectbackground=PANEL2)
        s.map("TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", TEXT)])
        self.root.option_add("*TCombobox*Listbox.background", PANEL2)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        s.configure("TButton", background=PANEL2, foreground=TEXT, padding=(12, 7), borderwidth=0)
        s.map("TButton", background=[("disabled", PANEL), ("active", LINE)], foreground=[("disabled", "#555a6e")])
        s.configure("Accent.TButton", background=ACCENT, foreground="#1a0010", font=(FONT, 12, "bold"), padding=(16, 11))
        s.map("Accent.TButton", background=[("disabled", "#5a3347"), ("active", "#ff85bb")])
        s.configure("Horizontal.TProgressbar", troughcolor=PANEL2, background=ACCENT, bordercolor=PANEL2,
                    lightcolor=ACCENT, darkcolor=ACCENT, thickness=10)
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(16, 7), borderwidth=0)
        s.map("TNotebook.Tab", background=[("selected", PANEL2)], foreground=[("selected", TEXT)])
        s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT, rowheight=24, borderwidth=0)
        s.configure("Treeview.Heading", background=PANEL2, foreground=MUTED, borderwidth=0, font=(FONT, 9, "bold"))
        s.map("Treeview", background=[("selected", "#4a2a3c")])
        s.configure("Horizontal.TScale", background=PANEL, troughcolor=PANEL2)

    def _card(self, parent, title=None, pad=14):
        f = ttk.Frame(parent, padding=pad)
        if title:
            ttk.Label(f, text=title, style="H.TLabel").pack(anchor="w", pady=(0, 8))
        return f

    # ------------------------------------------------------------------ layout
    def _build(self):
        r = self.root
        top = ttk.Frame(r, style="Bg.TFrame", padding=(20, 14, 20, 6))
        top.pack(fill="x")
        ttk.Label(top, text="AutoTimer", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="   variable-tempo auto timing for osu! & ArrowVortex", style="Sub.TLabel").pack(side="left", pady=(8, 0))

        body = ttk.Frame(r, style="Bg.TFrame", padding=(20, 6, 20, 16))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # ---------------- left: input + settings
        left = ttk.Frame(body, style="Bg.TFrame", width=360)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, 14))

        songs = self._card(left, "1. Songs")
        songs.pack(fill="x")
        self.drop = tk.Label(songs, text="Drop audio files here\nor click to browse", bg=PANEL2, fg=MUTED,
                             font=(FONT, 11), height=3, width=34, cursor="hand2", relief="flat",
                             highlightthickness=2, highlightbackground=LINE, highlightcolor=ACCENT)
        self.drop.pack(fill="x")
        # open the file dialog on a full click (press + release on the box), never on a stray
        # release: a double-click in the dialog leaks its last click onto whatever is underneath
        self._pressed = False
        self._dialog_closed = 0.0
        self.drop.bind("<ButtonPress-1>", self._drop_press)
        self.drop.bind("<ButtonRelease-1>", self._drop_release)
        if HAS_DND:
            for w in (self.drop, r):
                w.drop_target_register(DND_FILES)
                w.dnd_bind("<<Drop>>", self._on_drop)
                w.dnd_bind("<<DropEnter>>", lambda e: (self.drop.config(highlightbackground=ACCENT), e.action)[1])
                w.dnd_bind("<<DropLeave>>", lambda e: (self.drop.config(highlightbackground=LINE), e.action)[1])
        self.listbox = tk.Listbox(songs, height=4, bg=PANEL, fg=TEXT, selectbackground="#4a2a3c", borderwidth=0,
                                  highlightthickness=0, activestyle="none", font=(FONT, 10))
        self.listbox.pack(fill="x", pady=(8, 0))
        self.listbox.bind("<<ListboxSelect>>", self._on_select)
        lb = ttk.Frame(songs)
        lb.pack(fill="x", pady=(6, 0))
        ttk.Button(lb, text="Remove", command=self.remove_selected).pack(side="left")
        ttk.Button(lb, text="Clear", command=self.clear_files).pack(side="left", padx=6)

        osu = self._card(left, "2. Beatmap (optional)")
        osu.pack(fill="x", pady=(12, 0))
        self.osu_var = tk.StringVar(value="")
        row = ttk.Frame(osu)
        row.pack(fill="x")
        self.osu_label = ttk.Label(row, text="No .osu selected", style="Muted.TLabel", width=30)
        self.osu_label.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Choose .osu", command=self.browse_osu).pack(side="right")
        self.write_osu = tk.BooleanVar(value=False)
        ttk.Checkbutton(osu, text="Write red lines into it (keeps green lines)",
                        variable=self.write_osu).pack(anchor="w", pady=(8, 0))

        card = self._card(left, "3. Settings")
        card.pack(fill="x", pady=(12, 0))
        st = ttk.Frame(card)
        st.pack(fill="x")
        st.columnconfigure(1, weight=1)
        c = self.cfg
        self.mode = tk.StringVar(value=c.get("mode", "Auto detect"))
        self.drift = tk.DoubleVar(value=c.get("drift", 6.0))
        self.offset = tk.IntVar(value=c.get("offset", 0))
        self.meter = tk.StringVar(value=c.get("meter", "Auto"))
        self.mult = tk.StringVar(value=c.get("mult", "Normal"))
        self.octave = tk.BooleanVar(value=c.get("octave", True))
        self.demucs = tk.BooleanVar(value=c.get("demucs", True))
        self.preview = tk.BooleanVar(value=c.get("preview", True))
        self.half = tk.BooleanVar(value=c.get("half_speed_auto", True))
        self.winsel = tk.BooleanVar(value=c.get("window_select", False))
        bm = c.get("beat_model", "")
        self.beat_model = tk.StringVar(value=bm if bm and Path(bm).is_file() else "")

        def row_(i, label, widget, hint=None):
            ttk.Label(st, text=label).grid(row=i, column=0, sticky="w", pady=4)
            widget.grid(row=i, column=1, sticky="ew", pady=4, padx=(10, 0))
            if hint:
                ttk.Label(st, text=hint, style="Muted.TLabel").grid(row=i + 1, column=0, columnspan=2, sticky="w")

        row_(0, "Tempo", ttk.Combobox(st, textvariable=self.mode, state="readonly",
                                      values=["Auto detect", "Live / variable", "Steady (one BPM)"]))
        dframe = ttk.Frame(st)
        self.drift_lbl = ttk.Label(dframe, text="", width=6)
        ttk.Scale(dframe, from_=2, to=15, variable=self.drift, command=lambda v: self._drift_text()).pack(side="left", fill="x", expand=True)
        self.drift_lbl.pack(side="right")
        self._drift_text()
        row_(1, "Drift limit", dframe, "lower = tighter sync, more red lines")
        row_(3, "Offset (ms)", ttk.Spinbox(st, from_=-200, to=200, textvariable=self.offset, width=8))
        row_(4, "Meter", ttk.Combobox(st, textvariable=self.meter, state="readonly",
                                      values=["Auto", "2", "3", "4", "5", "6", "7", "8", "9"]))
        row_(5, "BPM fix", ttk.Combobox(st, textvariable=self.mult, state="readonly",
                                        values=["Normal", "Double (x2)", "Half (x0.5)", "x1.5 (3 beats per 2)", "x0.75 (3 beats per 4)"]))
        ttk.Checkbutton(st, text="Octave-jump protection", variable=self.octave).grid(row=6, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Checkbutton(st, text="Drum separation (Demucs) - slower, much better", variable=self.demucs).grid(row=7, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(st, text="Make click-track preview", variable=self.preview).grid(row=8, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(st, text="Also try half-speed beat tracking and keep the better one (fast metal) - recommended", variable=self.half).grid(row=9, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(st, text="Experimental: pick the best tracking per 4 s (normal / half / double speed) - "
                                 "helps some songs, worse on average", variable=self.winsel).grid(row=10, column=0, columnspan=2, sticky="w")
        mframe = ttk.Frame(st)
        self.model_lbl = ttk.Label(mframe, text="", width=22)
        self.model_lbl.pack(side="left", fill="x", expand=True)
        ttk.Button(mframe, text="Built-in", command=lambda: self._set_model("")).pack(side="right")
        ttk.Button(mframe, text="Choose...", command=self.browse_model).pack(side="right", padx=(0, 4))
        row_(11, "Beat model", mframe, "a .ckpt fine-tuned on osu! maps (training/ folder), or the built-in one")
        self._set_model(self.beat_model.get())


        # ---------------- right: progress + results
        right = ttk.Frame(body, style="Bg.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(2, weight=1)
        right.columnconfigure(0, weight=1)

        runrow = ttk.Frame(right, style="Bg.TFrame")
        runrow.grid(row=0, column=0, rowspan=2, sticky="ew", pady=(0, 10))
        runrow.columnconfigure(0, weight=1)
        self.stage = ttk.Label(runrow, text="Ready. Add a song to start.", style="Stage.TLabel")
        self.stage.grid(row=0, column=0, sticky="w")
        self.pbar = ttk.Progressbar(runrow, maximum=100)
        self.pbar.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.run_btn = ttk.Button(runrow, text="Auto-time", style="Accent.TButton", command=self.start, width=12)
        self.run_btn.grid(row=0, column=1, rowspan=2, padx=(14, 0))
        self.stop_btn = ttk.Button(runrow, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.grid(row=0, column=2, rowspan=2, padx=(6, 0))

        nb = ttk.Notebook(right)
        nb.grid(row=2, column=0, sticky="nsew")
        self.nb = nb

        # red lines tab
        tab1 = ttk.Frame(nb, padding=10)
        nb.add(tab1, text="Red lines")
        self.summary = ttk.Label(tab1, text="", style="H.TLabel")
        self.summary.pack(anchor="w", pady=(0, 8))
        cols = ("n", "time", "bpm", "meter", "beats", "err", "bar")
        self.tree = ttk.Treeview(tab1, columns=cols, show="headings", height=12)
        for cid, txt, w in zip(cols, ("#", "Time", "BPM", "Meter", "Beats", "Max error", "Barline"),
                               (44, 110, 100, 60, 70, 90, 90)):
            self.tree.heading(cid, text=txt)
            self.tree.column(cid, width=w, anchor="center")
        ysb = ttk.Scrollbar(tab1, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ysb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        ysb.pack(side="right", fill="y")
        self.tree.tag_configure("warn", foreground="#ffcf66")

        # graph tab
        tab2 = ttk.Frame(nb, padding=10)
        nb.add(tab2, text="Tempo graph")
        self.canvas = tk.Canvas(tab2, bg=PANEL, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.draw_graph())
        self.canvas.bind("<Motion>", self._graph_hover)

        # log tab
        tab3 = ttk.Frame(nb, padding=10)
        nb.add(tab3, text="Log")
        self.log = tk.Text(tab3, bg=PANEL, fg=MUTED, insertbackground=TEXT, borderwidth=0, font=("Consolas", 9), wrap="none")
        self.log.pack(fill="both", expand=True)

        # actions
        act = ttk.Frame(right, style="Bg.TFrame")
        act.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        self.btns = {}
        for key, txt, cmd in (("copy", "Copy [TimingPoints]", self.copy_timing),
                              ("play", "Play click preview", self.play_preview),
                              ("osu", "Write into .osu", self.write_into_osu),
                              ("newmap", "New beatmap…", self.new_beatmap),
                              ("av", "Open in ArrowVortex", self.open_av),
                              ("folder", "Open folder", self.open_folder)):
            b = ttk.Button(act, text=txt, command=cmd, state="disabled")
            b.pack(side="left", padx=(0, 6))
            self.btns[key] = b
        self.note = ttk.Label(right, text="", style="Sub.TLabel")
        self.note.grid(row=4, column=0, sticky="w", pady=(8, 0))

        # output folder: everything AutoTimer makes goes here; song folders stay clean
        outc = ttk.Frame(right, padding=(12, 8))
        outc.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        self.out_root = tk.StringVar(value=self.cfg.get("out_root", str(DEFAULT_OUT)))
        ttk.Button(outc, text="Open", command=self.open_out_root).pack(side="right")
        ttk.Button(outc, text="Change", command=self.browse_out).pack(side="right", padx=(0, 6))
        self.retime = tk.BooleanVar(value=False)
        ttk.Checkbutton(outc, text="Re-time (ignore saved timings)", variable=self.retime).pack(side="right", padx=(0, 14))
        ttk.Label(outc, text="Output folder", style="H.TLabel").pack(side="left")
        self.out_label = ttk.Label(outc, text="", style="Muted.TLabel")
        self.out_label.pack(side="left", padx=(12, 0), fill="x", expand=True)
        self._out_text()
        if not HAS_DND:
            self.drop.config(text="Click to add audio files\n(drag & drop unavailable)")

    # ------------------------------------------------------------------ files
    def _drift_text(self):
        self.drift_lbl.config(text=f"{self.drift.get():.1f} ms")

    def _on_drop(self, e):
        self.drop.config(highlightbackground=LINE)
        paths = self.root.tk.splitlist(e.data)
        osu = [p for p in paths if p.lower().endswith(".osu")]
        if osu:
            self.set_osu(osu[0])
        self.add_files([p for p in paths if not p.lower().endswith(".osu")])
        return e.action

    def _drop_press(self, e):
        self._pressed = time.monotonic() - self._dialog_closed > 0.5

    def _drop_release(self, e):
        inside = 0 <= e.x < self.drop.winfo_width() and 0 <= e.y < self.drop.winfo_height()
        if self._pressed and inside:
            self.root.after(1, self.browse_audio)
        self._pressed = False

    def _ask(self, fn, **kw):
        """Run a file dialog once at a time; remember when it closed (see _drop_press)."""
        if getattr(self, "_dialog_open", False):
            return ""
        self._dialog_open = True
        try:
            return fn(parent=self.root, **kw)
        finally:
            self._dialog_open = False
            self._dialog_closed = time.monotonic()

    def browse_audio(self):
        start = self.cfg.get("last_dir") or str(Path.home())
        ps = self._ask(filedialog.askopenfilenames, title="Choose songs", initialdir=start, filetypes=[
            ("Audio", " ".join(f"*{x}" for x in sorted(AUDIO_EXT))), ("All files", "*.*")])
        if isinstance(ps, str):  # some Tk builds return one space-separated string
            ps = self.root.tk.splitlist(ps)
        if ps:
            self.cfg["last_dir"] = str(Path(ps[0]).parent)
            save_cfg(self.cfg)
        self.add_files(ps)

    def add_files(self, paths):
        for p in paths:
            p = Path(p)
            if p.is_dir():
                self.add_files([q for q in p.iterdir() if q.suffix.lower() in AUDIO_EXT])
                continue
            if p.suffix.lower() in AUDIO_EXT and p not in self.files:
                self.files.append(p)
                self.listbox.insert("end", "  " + p.name)
        if self.files and not self.running:
            self.stage.config(text=f"{len(self.files)} song(s) queued. Press Auto-time.")

    def remove_selected(self):
        for i in reversed(self.listbox.curselection()):
            self.listbox.delete(i)
            del self.files[i]

    def clear_files(self):
        if self.running:
            return
        self.listbox.delete(0, "end")
        self.files.clear()

    def browse_osu(self):
        p = self._ask(filedialog.askopenfilename, title="Choose beatmap", filetypes=[("osu! beatmap", "*.osu")],
                      initialdir=self.cfg.get("last_dir") or str(Path.home()))
        if p:
            self.set_osu(p)

    def set_osu(self, p):
        self.osu_var.set(p)
        self.osu_label.config(text=Path(p).name, style="TLabel")
        self.write_osu.set(True)
        if not self.files:  # pick up the song the beatmap uses
            try:
                for line in Path(p).read_text(encoding="utf-8-sig").splitlines():
                    if line.startswith("AudioFilename:"):
                        audio = Path(p).parent / line.split(":", 1)[1].strip()
                        if audio.exists():
                            self.add_files([audio])
                        break
            except Exception:
                pass

    def _on_select(self, _):
        sel = self.listbox.curselection()
        if sel:
            res = self.results.get(str(self.files[sel[0]]))
            if res:
                self.show_result(res)

    # ------------------------------------------------------------------ run
    def _args(self, f: Path) -> list[str]:
        a = [str(PY), "-u", str(ENGINE), str(f), "--drift", f"{self.drift.get():.1f}", "--offset", str(self.offset.get()),
             "--out-root", self.out_root.get()]
        a += ["--mode", {"Live / variable": "live", "Steady (one BPM)": "steady"}.get(self.mode.get(), "auto")]
        if self.meter.get() != "Auto":
            a += ["--meter", self.meter.get()]
        a += {"Double (x2)": ["--tempo-mult", "2"], "Half (x0.5)": ["--tempo-mult", "0.5"],
              "x1.5 (3 beats per 2)": ["--tempo-mult", "1.5"], "x0.75 (3 beats per 4)": ["--tempo-mult", "0.75"]}.get(self.mult.get(), [])
        if not self.octave.get():
            a.append("--no-octave-fix")
        if not self.demucs.get():
            a.append("--no-demucs")
        if not self.preview.get():
            a.append("--no-preview")
        a += ["--speed", "auto" if self.half.get() else "normal"]
        if self.winsel.get() and self.half.get():
            a += ["--select", "window"]
        if self.beat_model.get():
            a += ["--checkpoint", self.beat_model.get()]
        if self.retime.get():
            a.append("--retime")
        if self.write_osu.get() and self.osu_var.get() and len(self.files) == 1:
            a += ["--osu", self.osu_var.get()]
        return a

    def start(self):
        if self.running:
            return
        if not self.files:
            self.browse_audio()
            if not self.files:
                return
        if not PY.exists():
            messagebox.showerror("AutoTimer", f"Python environment missing:\n{PY}\n\nRun setup.ps1 first.")
            return
        if self.write_osu.get() and self.osu_var.get() and len(self.files) > 1:
            if not messagebox.askyesno("AutoTimer", "Several songs are queued, so nothing will be written into the .osu.\n"
                                                    "Use 'Write into .osu' after picking a song's result. Continue?"):
                return
        self.cfg.update(half_speed_auto=self.half.get(), window_select=self.winsel.get(), beat_model=self.beat_model.get(), out_root=self.out_root.get(), mode=self.mode.get(), drift=round(self.drift.get(), 1), offset=self.offset.get(),
                        meter=self.meter.get(), mult=self.mult.get(), octave=self.octave.get(),
                        demucs=self.demucs.get(), preview=self.preview.get())
        save_cfg(self.cfg)
        self.running = True
        self.run_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.log.delete("1.0", "end")
        jobs = [(f, self._args(f)) for f in self.files]  # read Tk settings on the UI thread
        threading.Thread(target=self._worker, args=(jobs,), daemon=True).start()

    def stop(self):
        self.running = False
        if self.proc and self.proc.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)

    def _worker(self, jobs):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        for i, (f, args) in enumerate(jobs):
            if not self.running:
                break
            self.q.put(("song", i, len(jobs), f))
            try:
                self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             cwd=str(APP), env=env,
                                             # below-normal priority (inherited by Demucs): the PC stays usable on 4-core CPUs
                                             creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            except Exception as ex:
                self.q.put(("error", f, str(ex)))
                continue
            buf, result = b"", None
            while True:
                ch = self.proc.stdout.read1(4096) if hasattr(self.proc.stdout, "read1") else self.proc.stdout.read(1)
                if not ch:
                    break
                buf += ch
                parts = re.split(rb"[\r\n]", buf)
                buf = parts.pop()
                for p in parts:
                    line = p.decode("utf-8", "replace").rstrip()
                    if line.startswith("@@result "):
                        result = line[9:].strip()
                    elif line:
                        self.q.put(("line", line))
            rc = self.proc.wait()
            if result and rc == 0:
                self.q.put(("result", f, result))
            elif self.running:
                self.q.put(("error", f, f"engine exited with code {rc} - see the Log tab"))
        self.q.put(("finished",))

    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                kind = m[0]
                if kind == "line":
                    self._handle_line(m[1])
                elif kind == "song":
                    _, i, n, f = m
                    self.song_txt = f"[{i + 1}/{n}] {f.name}"
                    self.stage.config(text=f"{self.song_txt} - starting")
                    self.pbar["value"] = 0
                    self._mark(f, "…")
                elif kind == "result":
                    _, f, path = m
                    try:
                        res = json.loads(Path(path).read_text(encoding="utf-8"))
                        self.results[str(f)] = res
                        self._mark(f, "✓")
                        self.show_result(res)
                    except Exception as ex:
                        self._log(f"could not read result: {ex}")
                elif kind == "error":
                    _, f, msg = m
                    self._mark(f, "✗")
                    self.stage.config(text=f"{Path(f).name}: {msg}")
                    self.nb.select(2)
                elif kind == "finished":
                    was = self.running
                    self.running = False
                    self.run_btn.config(state="normal")
                    self.stop_btn.config(state="disabled")
                    if was and self.current:
                        self.stage.config(text="Done. Check the click preview, then copy or write the timing.")
                        self.pbar["value"] = 100
                    elif not was:
                        self.stage.config(text="Stopped.")
        except queue.Empty:
            pass
        self.root.after(60, self._poll)

    def _mark(self, f, sym):
        try:
            i = self.files.index(Path(f))
        except ValueError:
            return
        self.listbox.delete(i)
        self.listbox.insert(i, f"{sym} {Path(f).name}")
        self.listbox.itemconfig(i, fg={"✓": GOOD, "✗": BAD}.get(sym, TEXT))

    def _log(self, line):
        self.log.insert("end", line + "\n")
        self.log.see("end")

    def _handle_line(self, line):
        if line.startswith("@@progress "):
            _, pct, msg = line.split(" ", 2)
            self.stage_base = float(pct)
            self.pbar["value"] = self.stage_base
            self.stage.config(text=f"{getattr(self, 'song_txt', '')} - {msg}")
            return
        m = re.search(r"(\d+)%\|", line)  # demucs / download progress bars
        if m:
            if 5 <= self.stage_base < 55:
                self.pbar["value"] = 5 + 0.5 * int(m.group(1))
            return
        self._log(line)

    # ------------------------------------------------------------------ results
    def show_result(self, res):
        self.current = res
        segs = res["segments"]
        self.tree.delete(*self.tree.get_children())
        for i, g in enumerate(segs):
            warn = g["max_err_ms"] > res["drift_ms"] + 0.5
            self.tree.insert("", "end", values=(
                i + 1, fmt_time(g["time_ms"] + res["offset_ms"] + res.get("osu_sync_ms", 0)), f"{g['bpm']:.3f}".rstrip("0").rstrip("."),
                f"{g['meter']}/4", g["n"], f"{g['max_err_ms']:.1f} ms", "on" if g["on_downbeat"] else "omitted"),
                tags=("warn",) if warn else ())
        bpms = [g["bpm"] for g in segs]
        kind = "steady" if all(k == "steady" for k in res.get("sections", [])) else "variable"
        snapped = res.get("snapped", [])
        conf = 100 * sum(snapped) / max(1, len(snapped))
        lo, hi = min(bpms), max(bpms)
        bpm_txt = f"{lo:.2f}" if abs(hi - lo) < 0.01 else f"{lo:.1f}–{hi:.1f}"
        main_txt = f"main {res['main_bpm']:.1f} BPM ({bpm_txt})" if res.get("main_bpm") else f"{bpm_txt} BPM"
        self.summary.config(text=f"{Path(res['audio']).name}  ·  {len(segs)} red line(s)  ·  {main_txt}  ·  "
                                 f"{kind} tempo  ·  {conf:.0f}% of beats confirmed by a hit")
        notes = []
        if res.get("reused_saved_timing"):
            notes.append("Saved timing reused (tick Re-time to time it again).")
        if Path(res["audio"]).resolve() != Path(res.get("source", res["audio"])).resolve():
            notes.append(f"Timed on the OGG copy {Path(res['audio']).name}.")
        if res.get("osu_written"):
            notes.append(f"Written into {Path(res['osu_written']).name} (backup saved).")
        if conf < 70:
            notes.append("Few beats confirmed by a hit (quiet/drumless song?) - check the preview carefully.")
        spots = res.get("check_spots", [])
        if spots:
            notes.append(f"{len(spots)} spot(s) to check in the editor (yellow on the tempo graph, listed in the Log tab).")
            self._log("\n--- Spots to check in the osu! editor (osu! times) ---")
            for sp in spots:
                self._log(f"  {fmt_time(sp['time_ms'])}  {sp['reason']}")
        self.note.config(text="   ".join(notes))
        for k in self.btns:
            self.btns[k].config(state="normal")
        if not res["files"].get("preview"):
            self.btns["play"].config(state="disabled")
        self.draw_graph()

    def draw_graph(self):
        c = self.canvas
        c.delete("all")
        res = self.current
        w, h = c.winfo_width(), c.winfo_height()
        if not res or w < 50:
            c.create_text(w / 2, h / 2, text="Tempo over time appears here", fill=MUTED, font=(FONT, 11))
            return
        segs = res["segments"]
        dur = res.get("duration_s", 0) * 1000 or segs[-1]["time_ms"] + 10000
        bpms = [g["bpm"] for g in segs]
        lo, hi = min(bpms), max(bpms)
        pad = max(2.0, (hi - lo) * 0.15)
        lo, hi = lo - pad, hi + pad
        L, R, T, B = 56, w - 16, 16, h - 30
        X = lambda ms: L + (R - L) * ms / dur
        Y = lambda b: B - (B - T) * (b - lo) / (hi - lo)
        for i in range(5):
            b = lo + (hi - lo) * i / 4
            c.create_line(L, Y(b), R, Y(b), fill=LINE)
            c.create_text(L - 8, Y(b), text=f"{b:.0f}", fill=MUTED, anchor="e", font=(FONT, 8))
        step = max(10, int(dur / 1000 / 8 / 10) * 10)
        for s in range(0, int(dur / 1000) + 1, step):
            c.create_text(X(s * 1000), B + 14, text=f"{s // 60}:{s % 60:02d}", fill=MUTED, font=(FONT, 8))
        self._gx = []
        for i, g in enumerate(segs):
            x0 = X(g["time_ms"])
            x1 = X(segs[i + 1]["time_ms"] if i + 1 < len(segs) else dur)
            y = Y(g["bpm"])
            if i:
                c.create_line(x0, Y(segs[i - 1]["bpm"]), x0, y, fill="#7a3a5c")
            c.create_line(x0, y, x1, y, fill=ACCENT, width=2)
            c.create_line(x0, B, x0, B - 6, fill=BAD)
            self._gx.append((x0, x1, g))
        sync = res.get("offset_ms", 0) + res.get("osu_sync_ms", 0)
        for sp in res.get("check_spots", []):  # uncertainty radar: spots to check by ear
            xs = X(sp["time_ms"] - sync)
            c.create_line(xs, T, xs, B, fill="#ffcf66", dash=(2, 3))
        c.create_text(L, T - 4, text="BPM", fill=MUTED, anchor="w", font=(FONT, 8))
        self._hover = c.create_text(0, 0, text="", fill=TEXT, anchor="sw", font=(FONT, 9, "bold"))

    def _graph_hover(self, e):
        for x0, x1, g in getattr(self, "_gx", []):
            if x0 <= e.x <= x1:
                self.canvas.itemconfig(self._hover, text=f"{fmt_time(g['time_ms'])}  {g['bpm']:.2f} BPM")
                self.canvas.coords(self._hover, min(e.x + 8, self.canvas.winfo_width() - 160), e.y - 6)
                return

    # ------------------------------------------------------------------ actions
    def copy_timing(self):
        if not self.current:
            return
        txt = "[TimingPoints]\n" + "\n".join(self.current["timing_points"]) + "\n"
        self.root.clipboard_clear()
        self.root.clipboard_append(txt)
        self.stage.config(text=f"Copied {len(self.current['timing_points'])} red line(s) to the clipboard.")

    def play_preview(self):
        p = self.current and self.current["files"].get("preview")
        if p and Path(p).exists():
            os.startfile(p)

    def open_folder(self):
        if self.current:
            subprocess.Popen(["explorer", "/select,", self.current["files"]["timing"]])

    def _out_text(self):
        p = self.out_root.get()
        self.out_label.config(text=p if len(p) < 60 else "…" + p[-58:])

    def _set_model(self, path: str):
        self.beat_model.set(path)
        self.model_lbl.config(text=Path(path).name if path else "Built-in (Beat This! final0)")

    def browse_model(self):
        p = self._ask(filedialog.askopenfilename, title="Choose a Beat This! model", filetypes=[("Beat model", "*.onnx *.ckpt")],
                      initialdir=str(Path(self.beat_model.get()).parent) if self.beat_model.get() else str(APP))
        if p:
            self._set_model(p)

    def browse_out(self):
        p = filedialog.askdirectory(title="Where should AutoTimer put its files?", initialdir=self.out_root.get())
        if p:
            self.out_root.set(str(Path(p)))
            self._out_text()
            self.cfg["out_root"] = self.out_root.get()
            save_cfg(self.cfg)

    def open_out_root(self):
        Path(self.out_root.get()).mkdir(parents=True, exist_ok=True)
        os.startfile(self.out_root.get())

    def write_into_osu(self):
        if not self.current:
            return
        p = self.osu_var.get() or filedialog.askopenfilename(title="Write timing into which beatmap?",
                                                             filetypes=[("osu! beatmap", "*.osu")])
        if not p:
            return
        if not messagebox.askyesno("Write into .osu", f"Replace all red lines in\n{Path(p).name}\n\n"
                                                      "A backup is saved in the output folder first and green lines are kept."):
            return
        try:
            sys.path.insert(0, str(APP))
            import auto_osu_bpm as eng
            out_dir = Path(self.current.get("out_dir") or Path(self.current["files"]["timing"]).parent)
            dst = eng.write_into_osu(Path(p), self.current["timing_points"], inplace=True,
                                     backup_dir=out_dir / "backups")
            self.stage.config(text=f"Wrote {len(self.current['timing_points'])} red line(s) into {dst.name}. "
                                   "Press Ctrl+L in the osu! editor to reload.")
        except Exception as ex:
            messagebox.showerror("AutoTimer", f"Could not write the .osu:\n{ex}")

    # ------------------------------------------------------------------ new beatmap
    def new_beatmap(self):
        """Make a beatmap folder + .osu (or a new difficulty in the song's folder) with this timing."""
        if not self.current:
            return
        sys.path.insert(0, str(APP))
        import auto_osu_bpm as eng
        res = self.current
        audio = Path(res["audio"])
        meta = eng.guess_metadata(Path(res.get("source", res["audio"])))
        c = self.cfg
        d = tk.Toplevel(self.root)
        d.title("New beatmap")
        d.configure(bg=PANEL)
        d.transient(self.root)
        d.resizable(False, False)
        f = ttk.Frame(d, padding=18)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)
        ttk.Label(f, text="New beatmap with this timing", style="H.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        v = {
            "Artist": tk.StringVar(value=meta["Artist"]),
            "Title": tk.StringVar(value=meta["Title"]),
            "Creator": tk.StringVar(value=meta["Creator"] or c.get("creator", "")),
            "Version": tk.StringVar(value=c.get("last_version", "")),
            "Source": tk.StringVar(value=meta["Source"]),
            "Tags": tk.StringVar(value=meta["Tags"]),
        }
        mode0 = c.get("map_mode")
        if not mode0 and meta.get("Mode") == "3" and meta.get("CircleSize"):
            mode0 = f"osu!mania {int(float(meta['CircleSize']))}K"
        modes = [f"osu!mania {k}K" for k in range(1, 11)] + ["osu!", "osu!taiko", "osu!catch"]
        mode = tk.StringVar(value=mode0 or "osu!mania 4K")
        hp = tk.StringVar(value=str(c.get("map_hp", meta.get("HPDrainRate") or 8)))
        od = tk.StringVar(value=str(c.get("map_od", meta.get("OverallDifficulty") or 8)))
        bg = tk.StringVar(value=meta["bg"] or "")
        songs = tk.StringVar(value=c.get("songs_dir") or str(eng.default_songs_dir() or ""))
        where = tk.StringVar(value="existing" if meta["folder"] else "new")

        r = 1
        for key, label in (("Artist", "Artist"), ("Title", "Title"), ("Creator", "Creator"),
                           ("Version", "Difficulty name"), ("Source", "Source"), ("Tags", "Tags")):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Entry(f, textvariable=v[key], width=44).grid(row=r, column=1, columnspan=2, sticky="ew", pady=3, padx=(10, 0))
            r += 1
        ttk.Label(f, text="Mode").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Combobox(f, textvariable=mode, values=modes, state="readonly", width=18).grid(row=r, column=1, sticky="w", pady=3, padx=(10, 0))
        r += 1
        hpod = ttk.Frame(f)
        hpod.grid(row=r, column=1, sticky="w", pady=3, padx=(10, 0))
        ttk.Label(f, text="HP / OD").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Spinbox(hpod, from_=0, to=10, increment=0.5, textvariable=hp, width=6).pack(side="left")
        ttk.Spinbox(hpod, from_=0, to=10, increment=0.5, textvariable=od, width=6).pack(side="left", padx=(8, 0))
        r += 1
        ttk.Label(f, text="Background").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=bg, width=34).grid(row=r, column=1, sticky="ew", pady=3, padx=(10, 6))
        ttk.Button(f, text="Browse", command=lambda: bg.set(filedialog.askopenfilename(
            parent=d, title="Background image", filetypes=[("Images", "*.jpg *.jpeg *.png")]) or bg.get())).grid(row=r, column=2, pady=3)
        r += 1
        ttk.Label(f, text="Create in").grid(row=r, column=0, sticky="nw", pady=(10, 3))
        wf = ttk.Frame(f)
        wf.grid(row=r, column=1, columnspan=2, sticky="w", pady=(10, 3), padx=(10, 0))
        ttk.Radiobutton(wf, text="a new beatmap folder in osu! Songs", value="new", variable=where).pack(anchor="w")
        ex = ttk.Radiobutton(wf, text=f"this song's folder as a new difficulty ({Path(meta['folder']).name[:40]})"
                             if meta["folder"] else "this song's folder (not a beatmap folder)", value="existing", variable=where)
        ex.pack(anchor="w")
        if not meta["folder"]:
            ex.config(state="disabled")
        r += 1
        ttk.Label(f, text="osu! Songs folder").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=songs, width=34).grid(row=r, column=1, sticky="ew", pady=3, padx=(10, 6))
        ttk.Button(f, text="Browse", command=lambda: songs.set(filedialog.askdirectory(
            parent=d, title="osu! Songs folder", initialdir=songs.get() or None) or songs.get())).grid(row=r, column=2, pady=3)
        r += 1

        def create():
            meta_out = {k: x.get().strip() for k, x in v.items()}
            missing = [n for n, k in (("Title", "Title"), ("Creator", "Creator"), ("Difficulty name", "Version")) if not meta_out[k]]
            if missing:
                messagebox.showerror("New beatmap", "Please fill in: " + ", ".join(missing), parent=d)
                return
            m = mode.get()
            gm, keys = (3, int(m.split()[-1][:-1])) if m.startswith("osu!mania") else ({"osu!": 0, "osu!taiko": 1, "osu!catch": 2}[m], 4)
            try:
                hpv, odv = float(hp.get()), float(od.get())
            except ValueError:
                messagebox.showerror("New beatmap", "HP and OD must be numbers.", parent=d)
                return
            try:
                osu = eng.create_beatmap(
                    audio, res["timing_points"], meta_out,
                    songs_dir=Path(songs.get()) if where.get() == "new" else None,
                    folder=Path(meta["folder"]) if where.get() == "existing" else None,
                    bg=Path(bg.get()) if bg.get().strip() else None, mode=gm, keys=keys, hp=hpv, od=odv)
            except Exception as ex_:
                messagebox.showerror("New beatmap", f"Could not create the beatmap:\n{ex_}", parent=d)
                return
            c.update(creator=meta_out["Creator"], last_version=meta_out["Version"], map_mode=m, map_hp=hpv,
                     map_od=odv, songs_dir=songs.get())
            save_cfg(c)
            d.destroy()
            self.osu_var.set(str(osu))
            self.osu_label.config(text=osu.name, style="TLabel")
            self.stage.config(text=f"Created {osu.name} - press F5 in osu! song select (or restart osu!) to see it.")
            if messagebox.askyesno("New beatmap", f"Created:\n{osu}\n\nOpen its folder?"):
                subprocess.Popen(["explorer", "/select,", str(osu)])

        bf = ttk.Frame(f)
        bf.grid(row=r, column=0, columnspan=3, sticky="e", pady=(14, 0))
        ttk.Button(bf, text="Cancel", command=d.destroy).pack(side="right")
        ttk.Button(bf, text="Create beatmap", style="Accent.TButton", command=create).pack(side="right", padx=(0, 8))
        d.grab_set()

    def open_av(self):
        if not self.current:
            return
        av = self.cfg.get("arrowvortex")
        if not av or not Path(av).exists():
            if messagebox.askyesno("ArrowVortex", "Where is ArrowVortex.exe?\n\nYes = locate it\n"
                                                  "No = open the download page"):
                av = filedialog.askopenfilename(title="Locate ArrowVortex.exe", filetypes=[("ArrowVortex", "*.exe")])
                if not av:
                    return
                self.cfg["arrowvortex"] = av
                save_cfg(self.cfg)
            else:
                webbrowser.open(AV_RELEASES)
                return
        sm = self.current["files"]["sm"]
        subprocess.Popen([av, sm], cwd=str(Path(sm).parent))

    def _close(self):
        self.stop()
        self.root.destroy()


LOG = APP / "autotimer.log"


def _log_error(text: str) -> None:
    import time
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}\n{text}\n")
    except Exception:
        pass


def main():
    import traceback
    if sys.stderr is None:  # pythonw: no console, so keep errors in a log instead of losing them
        sys.stderr = sys.stdout = open(LOG, "a", encoding="utf-8", buffering=1)
    try:  # crisp text on high-DPI screens (must happen before the window exists)
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    try:
        root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    except Exception:  # drag-and-drop library failed to load: still open, just without drop
        _log_error(traceback.format_exc())
        root = tk.Tk()
        globals()["HAS_DND"] = False

    def on_error(*exc):
        _log_error("".join(traceback.format_exception(*exc)))
        messagebox.showerror("AutoTimer error", f"{exc[1]}\n\nDetails saved to:\n{LOG}")

    root.report_callback_exception = on_error
    try:
        AutoTimer(root)
    except Exception:
        _log_error(traceback.format_exc())
        messagebox.showerror("AutoTimer", f"AutoTimer failed to start.\n\nDetails saved to:\n{LOG}")
        raise
    root.mainloop()


if __name__ == "__main__":
    main()
