import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# DATA
data = pd.DataFrame({
    "ID Pasien": ["P-001", "P-002", "P-003", "P-004", "P-005"],
    "Usia": [22, 35, 48, 61, 74],
    "TD": [115, 128, 140, 155, 170],
    "Berat Badan (x)": [52, 68, 75, 82, 90]
})

# TUGAS 1 - MIN MAX
scaler = MinMaxScaler()
data["Usia_norm"] = scaler.fit_transform(data[["Usia"]])
data["TD_norm"] = scaler.fit_transform(data[["TD"]])

tugas1 = data[["ID Pasien", "Usia", "Usia_norm", "TD", "TD_norm"]].copy()

# TUGAS 2 - Z SCORE
mean = data["Berat Badan (x)"].mean()

data["Deviasi (x - μ)"] = data["Berat Badan (x)"] - mean
data["Deviasi² (x - μ)²"] = data["Deviasi (x - μ)"] ** 2

z = StandardScaler()
data["Nilai z"] = z.fit_transform(data[["Berat Badan (x)"]])

# bulatkan
data = data.round(2)

tugas2 = data[[
    "ID Pasien",
    "Berat Badan (x)",
    "Deviasi (x - μ)",
    "Deviasi² (x - μ)²",
    "Nilai z"
]].copy()

# tambah baris jumlah
jumlah = pd.DataFrame({
    "ID Pasien": ["Jumlah"],
    "Berat Badan (x)": [tugas2["Berat Badan (x)"].sum()],
    "Deviasi (x - μ)": [tugas2["Deviasi (x - μ)"].sum()],
    "Deviasi² (x - μ)²": [tugas2["Deviasi² (x - μ)²"].sum()],
    "Nilai z": ["—"]
})

tugas2 = pd.concat([tugas2, jumlah], ignore_index=True)


# VISUALISASI
fig, axs = plt.subplots(2, 1, figsize=(10, 8))

# tabel tugas 1
axs[0].axis('off')
t1 = axs[0].table(cellText=tugas1.values,
                  colLabels=tugas1.columns,
                  loc='center')
t1.auto_set_font_size(False)
t1.set_fontsize(10)
t1.scale(1, 1.5)
axs[0].set_title("Tugas (1) - Min-Max Scaling")

# tabel tugas 2
axs[1].axis('off')
t2 = axs[1].table(cellText=tugas2.values,
                  colLabels=tugas2.columns,
                  loc='center')
t2.auto_set_font_size(False)
t2.set_fontsize(10)
t2.scale(1, 1.5)
axs[1].set_title("Tugas (2) - Z-Score")

plt.tight_layout()
plt.show()