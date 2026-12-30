import os
import queue
import tempfile
import threading
import webbrowser
from tkinter import filedialog

import customtkinter as ctk
import tqdm.std
from PIL import Image, ImageGrab, ImageOps
from tkinterdnd2 import DND_FILES, TkinterDnD

EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
events = queue.Queue()

# Przekazuje postęp pobierania (tqdm z Hugging Face) do okna
_update = tqdm.std.tqdm.update


def _hooked_update(bar, n=1):
    result = _update(bar, n)
    if getattr(bar, "unit", "") == "B" and bar.total and bar.total > 1_000_000:
        events.put(("download", bar.n / bar.total, bar.n, bar.total))
    return result


tqdm.std.tqdm.update = _hooked_update


class App(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self):
        super().__init__()
        self.TkdndVersion = TkinterDnD._require(self)
        self.title("GeoCLIP")
        self.geometry("640x760")
        self.minsize(520, 680)
        self.model = None
        self.busy = False

        self.drop = ctk.CTkButton(
            self, text="Przeciągnij zdjęcie, wklej (Ctrl+V)\nalbo kliknij i wybierz",
            height=360, fg_color="transparent", border_width=2,
            text_color=("gray10", "gray90"), compound="top", command=self.choose)
        self.drop.pack(fill="both", expand=True, padx=16, pady=(16, 8))

        self.status = ctk.CTkLabel(self, text="Gotowe na zdjęcie")
        self.status.pack(padx=16)
        self.bar = ctk.CTkProgressBar(self)
        self.bar.set(0)
        self.bar.pack(fill="x", padx=16, pady=8)

        self.results = ctk.CTkFrame(self, height=220)
        self.results.pack(fill="x", padx=16, pady=(8, 16))

        self.drop_target_register(DND_FILES)
        self.dnd_bind("<<Drop>>", self.on_drop)
        self.bind_all("<Control-v>", self.paste)
        self.bind_all("<Control-V>", self.paste)
        self.after(100, self.poll)

    def choose(self):
        path = filedialog.askopenfilename(
            filetypes=[("Zdjęcia", " ".join("*" + e for e in EXTS))])
        if path:
            self.start(path)

    def on_drop(self, event):
        files = self.tk.splitlist(event.data)
        if files:
            self.start(files[0])

    def paste(self, _event=None):
        data = ImageGrab.grabclipboard()
        if isinstance(data, Image.Image):
            path = os.path.join(tempfile.gettempdir(), "geoclip_paste.png")
            if not self.busy:
                data.convert("RGB").save(path)
                self.start(path)
        elif isinstance(data, list) and data:
            self.start(data[0])
        else:
            self.status.configure(text="W schowku nie ma zdjęcia")

    def start(self, path):
        if self.busy:
            self.status.configure(text="Poczekaj, trwa analiza poprzedniego")
            return
        if not path.lower().endswith(EXTS):
            self.status.configure(text="To nie jest obsługiwane zdjęcie")
            return
        try:
            img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as e:
            self.status.configure(text=f"Nie da się otworzyć pliku: {e}")
            return
        preview = img.copy()
        preview.thumbnail((560, 320))
        self.preview = ctk.CTkImage(preview, size=preview.size)
        self.drop.configure(image=self.preview, text=os.path.basename(path))
        for widget in self.results.winfo_children():
            widget.destroy()
        self.busy = True
        self.bar.configure(mode="indeterminate")
        self.bar.start()
        self.status.configure(text="Analizuję..." if self.model else "Ładuję model...")
        threading.Thread(target=self.work, args=(path,), daemon=True).start()

    def work(self, path):
        try:
            if self.model is None:
                from geoclip import GeoCLIP
                self.model = GeoCLIP()
            events.put(("stage", "Analizuję zdjęcie..."))
            gps, probs = self.model.predict(path, top_k=5)
            events.put(("done", [(float(a), float(b), float(p))
                                 for (a, b), p in zip(gps, probs)]))
        except Exception as e:
            events.put(("error", f"{type(e).__name__}: {e}"))

    def stop_bar(self, value):
        self.bar.stop()
        self.bar.configure(mode="determinate")
        self.bar.set(value)

    def poll(self):
        while not events.empty():
            kind, *data = events.get()
            if kind == "download":
                part, done, total = data
                self.stop_bar(part)
                self.status.configure(
                    text=f"Pobieram model: {part:.0%} "
                         f"({done / 1e6:.0f} z {total / 1e6:.0f} MB)")
            elif kind == "stage":
                self.bar.configure(mode="indeterminate")
                self.bar.start()
                self.status.configure(text=data[0])
            elif kind == "done":
                self.busy = False
                self.stop_bar(1)
                self.status.configure(text="Gotowe. Kliknij wynik, aby otworzyć mapę")
                for lat, lon, p in data[0]:
                    url = f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}"
                    ctk.CTkButton(
                        self.results, text=f"{lat:.6f}, {lon:.6f}    {p:.1%}",
                        command=lambda u=url: webbrowser.open(u)
                    ).pack(fill="x", padx=8, pady=4)
            elif kind == "error":
                self.busy = False
                self.stop_bar(0)
                self.status.configure(text=data[0], wraplength=600)
        self.after(100, self.poll)


if __name__ == "__main__":
    App().mainloop()
