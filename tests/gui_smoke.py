"""Drive the GUI end to end: queue a song, press Auto-time, wait, screenshot each tab."""
import importlib.util, sys, time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("autotimer", APP / "AutoTimer.pyw")
at = importlib.util.module_from_spec(spec)
spec.loader.exec_module(at)
from PIL import ImageGrab

song = Path(sys.argv[1])
outdir = Path(sys.argv[2])
root = at.TkinterDnD.Tk() if at.HAS_DND else at.tk.Tk()
app = at.AutoTimer(root)
app.add_files([song])
root.update()
app.start()
t0 = time.time()
while (app.running or app.current is None) and time.time() - t0 < 900:
    root.update()
    time.sleep(0.05)
for _ in range(20):
    root.update(); time.sleep(0.05)


def shot(name):
    root.update(); time.sleep(0.4); root.update()
    x, y = root.winfo_rootx(), root.winfo_rooty()
    ImageGrab.grab((x, y, x + root.winfo_width(), y + root.winfo_height())).save(outdir / name)


root.lift(); root.attributes("-topmost", True)
shot("gui_redlines.png")
app.nb.select(1); shot("gui_graph.png")
app.nb.select(2); shot("gui_log.png")
print("stage:", app.stage.cget("text"))
print("summary:", app.summary.cget("text"))
print("rows:", len(app.tree.get_children()))
app.copy_timing(); print("clipboard first line:", root.clipboard_get().splitlines()[1])
root.destroy()
