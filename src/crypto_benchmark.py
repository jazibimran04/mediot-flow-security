"""Measure the cost of protecting MedIoT-Flow payloads with Ascon-AEAD128 and ECC.

Ascon-AEAD128 comes from the reference Python code by the Ascon designers (pyascon, ascon.py).
AES-128-GCM, ChaCha20-Poly1305, X25519, ECDH P-256, ECDSA P-256 and Ed25519 come from the
Python 'cryptography' package. Pure Python Ascon is far slower than C code, so its absolute
times are an upper bound; the comparison of message sizes and the tamper test still hold.

Usage: python crypto_benchmark.py <packet csv> <path to folder with ascon.py> <output folder>
"""
import sys
import os
import time
import json
import random
import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[2])
import ascon  # noqa: E402
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec, x25519, ed25519  # noqa: E402
from cryptography.hazmat.primitives import hashes  # noqa: E402
from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: E402

random.seed(42)
out = sys.argv[3]
VARIANT = "Ascon-AEAD128"


def timeit(fn, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1e6  # microseconds per call


# 1. Real payloads: a sample of 2000 non-empty packets
df = pd.read_csv(sys.argv[1], usecols=["payload", "device_type", "attack_stage"], nrows=300000, low_memory=False)
df = df.dropna(subset=["payload"]).sample(2000, random_state=42)
payloads = [p.encode() for p in df["payload"]]
key, nonce = os.urandom(16), os.urandom(16)
ad = b"device=ecg;seq=1"

# 2. Speed by payload size
rows = []
aes, chacha = AESGCM(os.urandom(16)), ChaCha20Poly1305(os.urandom(32))
for size in [16, 64, 128, 256, 512, 1024]:
    msg = os.urandom(size)
    reps_py = max(20, 2000 // size)
    ct = ascon.ascon_encrypt(key, nonce, ad, msg, variant=VARIANT)
    rows.append({"cipher": "Ascon-AEAD128 (pure Python)", "payload_bytes": size,
                 "encrypt_us": timeit(lambda: ascon.ascon_encrypt(key, nonce, ad, msg, variant=VARIANT), reps_py),
                 "decrypt_us": timeit(lambda: ascon.ascon_decrypt(key, nonce, ad, ct, variant=VARIANT), reps_py),
                 "overhead_bytes": len(ct) - size})
    n12 = os.urandom(12)
    c2 = aes.encrypt(n12, msg, ad)
    rows.append({"cipher": "AES-128-GCM (OpenSSL)", "payload_bytes": size,
                 "encrypt_us": timeit(lambda: aes.encrypt(n12, msg, ad), 5000),
                 "decrypt_us": timeit(lambda: aes.decrypt(n12, c2, ad), 5000), "overhead_bytes": len(c2) - size})
    c3 = chacha.encrypt(n12, msg, ad)
    rows.append({"cipher": "ChaCha20-Poly1305 (OpenSSL)", "payload_bytes": size,
                 "encrypt_us": timeit(lambda: chacha.encrypt(n12, msg, ad), 5000),
                 "decrypt_us": timeit(lambda: chacha.decrypt(n12, c3, ad), 5000), "overhead_bytes": len(c3) - size})
    print(rows[-3:], flush=True)
pd.DataFrame(rows).to_csv(f"{out}/crypto_speed_by_size.csv", index=False)

# 3. Ascon on the real payload sample, with round trip and tamper checks
ok = 0
tamper = {"ciphertext_bit": 0, "tag_bit": 0, "associated_data": 0, "wrong_nonce": 0}
enc_times = []
for p in payloads:
    n = os.urandom(16)
    t0 = time.perf_counter()
    c = ascon.ascon_encrypt(key, n, ad, p, variant=VARIANT)
    enc_times.append((time.perf_counter() - t0) * 1e6)
    ok += ascon.ascon_decrypt(key, n, ad, c, variant=VARIANT) == p
    b = bytearray(c); b[random.randrange(len(p))] ^= 1 << random.randrange(8) if len(p) else 1
    tamper["ciphertext_bit"] += ascon.ascon_decrypt(key, n, ad, bytes(b), variant=VARIANT) is None
    b = bytearray(c); b[-1 - random.randrange(16)] ^= 1 << random.randrange(8)
    tamper["tag_bit"] += ascon.ascon_decrypt(key, n, ad, bytes(b), variant=VARIANT) is None
    tamper["associated_data"] += ascon.ascon_decrypt(key, n, b"device=ecg;seq=2", c, variant=VARIANT) is None
    tamper["wrong_nonce"] += ascon.ascon_decrypt(key, os.urandom(16), ad, c, variant=VARIANT) is None
lens = np.array([len(p) for p in payloads])
real = {"n_packets": len(payloads), "mean_payload_bytes": float(lens.mean()), "median_payload_bytes": float(np.median(lens)),
        "max_payload_bytes": int(lens.max()), "round_trip_ok": int(ok),
        "mean_encrypt_us": float(np.mean(enc_times)), "median_encrypt_us": float(np.median(enc_times)),
        "tamper_rejected": tamper, "tag_bytes": 16}
print(real, flush=True)

# 4. Public key operations
pk = []
def bench(name, fn, reps=300):
    pk.append({"operation": name, "us_per_op": timeit(fn, reps)}); print(pk[-1], flush=True)

a, b2 = x25519.X25519PrivateKey.generate(), x25519.X25519PrivateKey.generate()
bench("X25519 key generation", x25519.X25519PrivateKey.generate)
bench("X25519 shared secret", lambda: a.exchange(b2.public_key()))
pa, pb = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
bench("P-256 key generation", lambda: ec.generate_private_key(ec.SECP256R1()))
bench("ECDH P-256 shared secret", lambda: pa.exchange(ec.ECDH(), pb.public_key()))
shared = a.exchange(b2.public_key())
bench("HKDF-SHA256 session key", lambda: HKDF(hashes.SHA256(), 16, None, b"mediot session").derive(shared))
msg = payloads[0]
sig = pa.sign(msg, ec.ECDSA(hashes.SHA256()))
bench("ECDSA P-256 sign", lambda: pa.sign(msg, ec.ECDSA(hashes.SHA256())))
bench("ECDSA P-256 verify", lambda: pa.public_key().verify(sig, msg, ec.ECDSA(hashes.SHA256())))
ed = ed25519.Ed25519PrivateKey.generate(); s2 = ed.sign(msg)
bench("Ed25519 sign", lambda: ed.sign(msg))
bench("Ed25519 verify", lambda: ed.public_key().verify(s2, msg))
pd.DataFrame(pk).to_csv(f"{out}/crypto_public_key.csv", index=False)
json.dump(real, open(f"{out}/crypto_real_payloads.json", "w"), indent=1)
