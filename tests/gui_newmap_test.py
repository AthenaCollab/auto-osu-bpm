"""Drive the app: time a song, open New beatmap, create into a temp Songs folder, re-run (saved timing).
  python tests/gui_newmap_test.py <song> <temp_songs_dir> <screenshot_dir>"""
import importlib.util, sys, time
from pathlib import Path
APP = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("autotimer", APP / "AutoTimer.pyw")
at = importlib.util.module_from_spec(spec)
spec.loader.exec_module(at)
from PIL import ImageGrab

song, songs_dir, shots = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
at.messagebox.askyesno = lambda *a, **k: False
at.messagebox.showerror = lambda t, m, **k: print("ERROR DIALOG:", m)
root = at.TkinterDnD.Tk()
app = at.AutoTimer(root)


def pump(cond, limit=900):
    t0 = time.time()
    while not cond() and time.time() - t0 < limit:
        root.update(); time.sleep(0.05)
    for _ in range(10):
        root.update(); time.sleep(0.03)


def run_once():
    app.current = None
    app.add_files([song])
    app.start()
    pump(lambda: not app.running and app.current is not None)
    return app.current


def shot(win, name):
    win.update(); time.sleep(0.4); win.update()
    x, y = win.winfo_rootx(), win.winfo_rooty()
    ImageGrab.grab((x, y, x + win.winfo_width(), y + win.winfo_height())).save(shots / name)


app.retime.set(True)
r1 = run_once()
print("run1 reused:", r1.get("reused_saved_timing"), "lines:", len(r1["segments"]))
app.new_beatmap()
pump(lambda: False, 1.5)
dlg = [w for w in root.winfo_children() if isinstance(w, at.tk.Toplevel)][-1]
shot(dlg, "newmap_dialog.png")


def find(w, cls, text=None):
    for ch in w.winfo_children():
        if isinstance(ch, cls) and (text is None or str(ch.cget("text")).startswith(text)):
            return ch
        hit = find(ch, cls, text)
        if hit:
            return hit


# point the dialog at the temp Songs folder and the "new folder" option, then press Create
for ch in dlg.winfo_children()[0].winfo_children():
    if isinstance(ch, at.ttk.Entry) and "Songs" in str(ch.cget("textvariable")) or False:
        pass
entries = [e for e in dlg.winfo_children()[0].winfo_children() if isinstance(e, at.ttk.Entry)]
entries[-1].delete(0, "end"); entries[-1].insert(0, str(songs_dir))          # osu! Songs folder
entries[3].delete(0, "end"); entries[3].insert(0, "AutoTimer Test")         # difficulty name
entries[2].delete(0, "end"); entries[2].insert(0, "tester")                 # creator
find(dlg, at.ttk.Radiobutton, "a new beatmap").invoke()
find(dlg, at.ttk.Button, "Create beatmap").invoke()
pump(lambda: False, 1.0)
print("stage:", app.stage.cget("text"))
app.retime.set(False)
r2 = run_once()
print("run2 reused:", r2.get("reused_saved_timing"), "lines:", len(r2["segments"]),
      "same timing:", r1["timing_points"] == r2["timing_points"])
shot(root, "main_after.png")
root.destroy()
