"""Figure: byte-value distribution of plaintext payloads and Ascon ciphertexts seen by an eavesdropper.

Usage: python plot_security.py <work folder> <figures folder>
"""
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

work, figs = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e3e6ea", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#5b616b", "xtick.color": "#5b616b", "ytick.color": "#5b616b",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
hp = np.load(f"{work}/byte_hist_plain.npy"); hc = np.load(f"{work}/byte_hist_cipher.npy")
ent = json.load(open(f"{work}/results_security_cost.json"))["entropy"]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=False)
for ax, h, col, title in [(axes[0], hp, "#f47230", f"Plaintext payloads ({ent['plaintext_bits_per_byte']:.2f} bits/byte)"),
                          (axes[1], hc, "#257de0", f"Ascon-AEAD128 ciphertext ({ent['ciphertext_bits_per_byte']:.2f} bits/byte)")]:
    ax.bar(np.arange(256), h / h.sum() * 100, width=1.0, color=col)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlim(0, 255); ax.set_xlabel("Byte value"); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Share of bytes (%)")
axes[1].axhline(100 / 256, color="#1f2328", linewidth=0.8, linestyle="--")
axes[1].text(250, 100 / 256 * 1.08, "uniform", ha="right", va="bottom", fontsize=8)
fig.tight_layout()
fig.savefig(f"{figs}/fig8_byte_distribution.png")
print("saved")
