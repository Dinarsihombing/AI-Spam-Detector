import tkinter as tk
from tkinter import messagebox
import joblib
import os
import csv
from datetime import datetime

MODEL_PATH = "models/best_model.joblib"
HISTORY_PATH = "riwayat_spam.csv"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model belum tersedia. Jalankan train_model.py terlebih dahulu."
    )

model = joblib.load(MODEL_PATH)

root = tk.Tk()
root.title("AI SPAM DETECTOR")
root.geometry("650x600")
root.configure(bg="#101827")
root.resizable(False, False)

BG = "#101827"
CARD = "#1e293b"
BLUE = "#5865f2"
WHITE = "#ffffff"

title = tk.Label(
    root, text="AI SPAM DETECTOR",
    font=("Arial", 24, "bold"), bg=BG, fg=WHITE
)
title.pack(pady=25)

subtitle = tk.Label(
    root,
    text="Deteksi pesan spam menggunakan Machine Learning",
    font=("Arial", 11), bg=BG, fg="#94a3b8"
)
subtitle.pack(pady=5)

card = tk.Frame(root, bg=CARD, padx=20, pady=20)
card.pack(padx=30, pady=25, fill="x")

label = tk.Label(
    card, text="MASUKKAN PESAN",
    font=("Arial", 12, "bold"), bg=CARD, fg=WHITE
)
label.pack(anchor="w", pady=10)

text_input = tk.Text(
    card, height=6, font=("Arial", 12),
    bg="#334155", fg=WHITE,
    insertbackground=WHITE, relief="flat", wrap="word"
)
text_input.pack(fill="x", pady=10)

result_label = tk.Label(
    root, text="HASIL DETEKSI AKAN MUNCUL DI SINI",
    font=("Arial", 14, "bold"), bg=BG, fg="#94a3b8"
)
result_label.pack(pady=15)


def simpan_riwayat(pesan, hasil):
    file_baru = not os.path.exists(HISTORY_PATH)

    with open(HISTORY_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if file_baru:
            writer.writerow(["Waktu", "Pesan", "Hasil"])

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            pesan,
            hasil
        ])


def deteksi_spam():
    pesan = text_input.get("1.0", tk.END).strip()

    if not pesan:
        messagebox.showwarning(
            "Peringatan", "Masukkan pesan terlebih dahulu!"
        )
        return

    hasil = model.predict([pesan])[0]

    if hasil == "spam":
        result_label.config(
            text="PESAN TERDETEKSI SPAM", fg="#ef4444"
        )
        hasil_teks = "SPAM"
    else:
        result_label.config(
            text="PESAN BUKAN SPAM", fg="#22c55e"
        )
        hasil_teks = "BUKAN SPAM"

    simpan_riwayat(pesan, hasil_teks)


def reset():
    text_input.delete("1.0", tk.END)
    result_label.config(
        text="HASIL DETEKSI AKAN MUNCUL DI SINI",
        fg="#94a3b8"
    )



def lihat_statistik():
    if not os.path.exists(HISTORY_PATH):
        messagebox.showinfo(
            "Statistik", "Belum ada data deteksi."
        )
        return

    total = 0
    jumlah_spam = 0
    jumlah_aman = 0

    with open(HISTORY_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for baris in reader:
            total += 1

            if baris["Hasil"] == "SPAM":
                jumlah_spam += 1
            elif baris["Hasil"] == "BUKAN SPAM":
                jumlah_aman += 1

    messagebox.showinfo(
        "STATISTIK DETEKSI",
        f"Total Pesan: {total}\n"
        f"SPAM: {jumlah_spam}\n"
        f"BUKAN SPAM: {jumlah_aman}"
    )


def lihat_riwayat():
    if not os.path.exists(HISTORY_PATH):
        messagebox.showinfo(
            "Riwayat", "Belum ada riwayat deteksi."
        )
        return

    window = tk.Toplevel(root)
    window.title("RIWAYAT DETEKSI")
    window.geometry("600x400")
    window.configure(bg=BG)

    output = tk.Text(
        window, font=("Consolas", 10),
        bg=CARD, fg=WHITE, wrap="word"
    )
    output.pack(fill="both", expand=True, padx=10, pady=10)

    with open(HISTORY_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        for baris in reader:
            output.insert(tk.END, " | ".join(baris) + "\n")

    output.config(state="disabled")


button_frame = tk.Frame(root, bg=BG)
button_frame.pack(pady=15)


tk.Button(
    button_frame, text="STATISTIK",
    command=lihat_statistik,
    font=("Arial", 11, "bold"),
    bg="#7c3aed", fg=WHITE,
    width=12, height=2,
    relief="flat", cursor="hand2"
).pack(side="left", padx=5)

tk.Button(
    button_frame, text="DETEKSI PESAN",
    command=deteksi_spam, font=("Arial", 11, "bold"),
    bg=BLUE, fg=WHITE, width=18, height=2,
    relief="flat", cursor="hand2"
).pack(side="left", padx=5)

tk.Button(
    button_frame, text="RESET",
    command=reset, font=("Arial", 11, "bold"),
    bg="#475569", fg=WHITE, width=10, height=2,
    relief="flat", cursor="hand2"
).pack(side="left", padx=5)

tk.Button(
    button_frame, text="RIWAYAT",
    command=lihat_riwayat, font=("Arial", 11, "bold"),
    bg="#0f766e", fg=WHITE, width=10, height=2,
    relief="flat", cursor="hand2"
).pack(side="left", padx=5)

root.mainloop()
