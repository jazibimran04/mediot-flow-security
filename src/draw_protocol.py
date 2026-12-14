"""Draw the device-gateway handshake and record format used in secure_channel.py.

Usage: python draw_protocol.py <figures folder>
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 9})
fig, ax = plt.subplots(figsize=(6.3, 4.3))
ax.set_xlim(0, 10); ax.set_ylim(0, 10.1); ax.axis("off")
INK, BLUE, ORANGE, GREEN = "#1f2328", "#1f5fa8", "#b4531c", "#0b5e4b"
for x, name, sub in [(1.6, "Medical device", "long-term ECDSA key sk_D\ngateway public key pk_G"),
                     (8.4, "Hospital gateway", "long-term ECDSA key sk_G\nregistry of device keys pk_D")]:
    ax.add_patch(plt.Rectangle((x - 1.5, 8.6), 3.0, 1.4, fc="#eef3fb", ec=BLUE, lw=1.1))
    ax.text(x, 9.68, name, ha="center", va="center", fontsize=10, weight="bold", color=INK)
    ax.text(x, 9.0, sub, ha="center", va="center", fontsize=7.5, color=INK)
    ax.plot([x, x], [0.3, 8.6], color="#8a8f98", lw=1, ls="--")

def arrow(y, left_to_right, text, color):
    x0, x1 = (1.6, 8.4) if left_to_right else (8.4, 1.6)
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))
    ax.text(5, y + 0.15, text, ha="center", va="bottom", fontsize=8, color=INK)

def note(x, y, text, color=INK):
    ax.text(x, y, text, ha="center", va="center", fontsize=7.6, color=color,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#c9ced6", lw=0.8))

note(1.6, 8.15, "new X25519 pair (e_D, E_D), nonce n_D")
arrow(7.45, True, "M1 = ID_D | E_D | n_D | Sig_D(\"M1\" | ID_D | E_D | n_D)", ORANGE)
note(8.4, 6.75, "ID_D registered?  verify Sig_D\nnew X25519 pair (e_G, E_G), nonce n_G")
arrow(5.85, False, "M2 = ID_G | E_G | n_G | Sig_G(\"M2\" | H(M1) | ID_G | E_G | n_G)", ORANGE)
note(1.6, 5.15, "verify Sig_G")
ax.text(5, 4.45, "both sides:  S = X25519(e, E′),  (k_DG, k_GD) = HKDF-SHA256(S, salt = n_D | n_G, info = H(transcript))\n"
        "ephemeral keys e_D and e_G are deleted", ha="center", va="center", fontsize=7.8, color=GREEN,
        bbox=dict(boxstyle="round,pad=0.35", fc="#e8f7f2", ec=GREEN, lw=0.9))
arrow(3.35, True, "record:  ID_D | type | ctr | Ascon-AEAD128(k_DG, N, AD, reading)  (+16-byte tag)", BLUE)
arrow(2.35, False, "record:  ID_D | type | ctr | Ascon-AEAD128(k_GD, N, AD, command)", BLUE)
ax.text(5, 1.1, "N = direction | 0⁷ | ctr (16 bytes),   AD = ID_D | type | ctr\n"
        "accept only if tag verifies and ctr > last accepted ctr; a gap in ctr signals deleted records",
        ha="center", va="center", fontsize=7.8, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f6f7f9", ec="#c9ced6", lw=0.8))
fig.savefig(f"{sys.argv[1]}/fig_protocol.png", dpi=300, bbox_inches="tight")
print("saved")
