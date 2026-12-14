"""Secure device-to-gateway channel for MedIoT-Flow traffic, and attack tests against it.

Design
  1. Provisioning: every device and the gateway hold a long-term ECDSA P-256 key pair.
     The gateway stores the public keys of registered devices; devices store the gateway key.
  2. Handshake (2 messages):
       M1  device  -> gateway : ID_D | eph_D (X25519) | n_D | Sig_D("M1" | ID_D | eph_D | n_D)
       M2  gateway -> device  : ID_G | eph_G (X25519) | n_G | Sig_G("M2" | H(M1) | ID_G | eph_G | n_G)
     Both sides compute S = X25519(eph, eph') and derive two 128-bit keys with HKDF-SHA256
     (one per direction), salted with n_D | n_G and bound to the full transcript.
     Ephemeral private keys are deleted after the handshake (forward secrecy).
  3. Records: Ascon-AEAD128 (NIST SP 800-232).
       nonce = direction byte | 7 zero bytes | 64-bit counter
       associated data = ID_D | message type | counter
     The receiver accepts a record only if the tag verifies and the counter is larger than
     the last accepted one (replay protection); counter gaps are reported (deletion detection).

Usage: python secure_channel.py <packet csv> <folder with ascon.py> <output folder>
"""
import sys
import os
import json
import time
import math
import random
import hashlib
import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[2])
import ascon  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec, x25519  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: E402
from cryptography.exceptions import InvalidSignature  # noqa: E402

V = "Ascon-AEAD128"
RAW = serialization.Encoding.Raw, serialization.PublicFormat.Raw
random.seed(7)


def sign(sk, data):
    return sk.sign(data, ec.ECDSA(hashes.SHA256()))


def verify(pk, sig, data):
    try:
        pk.verify(sig, data, ec.ECDSA(hashes.SHA256()))
        return True
    except InvalidSignature:
        return False


def derive(shared, n_d, n_g, transcript):
    okm = HKDF(hashes.SHA256(), 32, n_d + n_g, b"MedIoT-Flow v1|" + hashlib.sha256(transcript).digest()).derive(shared)
    return okm[:16], okm[16:]  # device->gateway key, gateway->device key


class Gateway:
    def __init__(self):
        self.id = b"GW-01"
        self.ltk = ec.generate_private_key(ec.SECP256R1())
        self.registry = {}  # device id -> long-term public key

    def register(self, dev):
        self.registry[dev.id] = dev.ltk.public_key()

    def respond(self, m1):
        """Check M1 and answer with M2. Returns (M2, session) or (None, reason)."""
        dev_id, eph_d, n_d, sig = m1["id"], m1["eph"], m1["n"], m1["sig"]
        if dev_id not in self.registry:
            return None, "unknown device"
        if not verify(self.registry[dev_id], sig, b"M1" + dev_id + eph_d + n_d):
            return None, "bad device signature"
        eph = x25519.X25519PrivateKey.generate()
        eph_g, n_g = eph.public_key().public_bytes(*RAW), os.urandom(16)
        h1 = hashlib.sha256(dev_id + eph_d + n_d + sig).digest()
        m2 = {"id": self.id, "eph": eph_g, "n": n_g, "sig": sign(self.ltk, b"M2" + h1 + self.id + eph_g + n_g)}
        k_dg, k_gd = derive(eph.exchange(x25519.X25519PublicKey.from_public_bytes(eph_d)), n_d, n_g,
                            h1 + eph_g + n_g + m2["sig"])
        del eph  # ephemeral key is not kept
        return m2, Session(dev_id, send_key=k_gd, recv_key=k_dg, send_dir=b"\x02", recv_dir=b"\x01")


class Device:
    def __init__(self, name, gw_pub):
        self.id = name.encode()
        self.ltk = ec.generate_private_key(ec.SECP256R1())
        self.gw_pub = gw_pub

    def hello(self):
        self._eph = x25519.X25519PrivateKey.generate()
        eph_d, n_d = self._eph.public_key().public_bytes(*RAW), os.urandom(16)
        self._m1 = {"id": self.id, "eph": eph_d, "n": n_d, "sig": sign(self.ltk, b"M1" + self.id + eph_d + n_d)}
        return self._m1

    def finish(self, m2):
        m1 = self._m1
        h1 = hashlib.sha256(m1["id"] + m1["eph"] + m1["n"] + m1["sig"]).digest()
        if not verify(self.gw_pub, m2["sig"], b"M2" + h1 + m2["id"] + m2["eph"] + m2["n"]):
            return None, "bad gateway signature"
        k_dg, k_gd = derive(self._eph.exchange(x25519.X25519PublicKey.from_public_bytes(m2["eph"])), m1["n"], m2["n"],
                            h1 + m2["eph"] + m2["n"] + m2["sig"])
        del self._eph
        return Session(self.id, send_key=k_dg, recv_key=k_gd, send_dir=b"\x01", recv_dir=b"\x02"), "ok"


class Session:
    def __init__(self, dev_id, send_key, recv_key, send_dir, recv_dir):
        self.dev_id, self.sk, self.rk, self.sd, self.rd = dev_id, send_key, recv_key, send_dir, recv_dir
        self.ctr_out, self.last_in, self.gaps = 0, 0, 0

    @staticmethod
    def ad(dev_id, mtype, ctr):
        return dev_id + b"|" + mtype + b"|" + ctr.to_bytes(8, "big")

    def seal(self, mtype, payload):
        self.ctr_out += 1
        nonce = self.sd + bytes(7) + self.ctr_out.to_bytes(8, "big")
        ct = ascon.ascon_encrypt(self.sk, nonce, self.ad(self.dev_id, mtype, self.ctr_out), payload, variant=V)
        return {"dev": self.dev_id, "type": mtype, "ctr": self.ctr_out, "ct": ct}

    def open(self, rec):
        """Return (plaintext, None) or (None, reason)."""
        if rec["dev"] != self.dev_id:
            return None, "wrong session"
        if rec["ctr"] <= self.last_in:
            return None, "replayed or old counter"
        nonce = self.rd + bytes(7) + rec["ctr"].to_bytes(8, "big")
        pt = ascon.ascon_decrypt(self.rk, nonce, self.ad(rec["dev"], rec["type"], rec["ctr"]), rec["ct"], variant=V)
        if pt is None:
            return None, "tag check failed"
        self.gaps += rec["ctr"] - self.last_in - 1
        self.last_in = rec["ctr"]
        return pt, None


def handshake(dev, gw):
    m2, gs = gw.respond(dev.hello())
    ds, _ = dev.finish(m2)
    return ds, gs


def entropy(b):
    c = np.bincount(np.frombuffer(b, dtype=np.uint8), minlength=256) / len(b)
    c = c[c > 0]
    return float(-(c * np.log2(c)).sum())


# ---------------------------------------------------------------- data
df = pd.read_csv(sys.argv[1], usecols=["day", "device_name", "device_type", "attack_stage", "payload"], low_memory=False)
out = sys.argv[3]
N = 1000
normal = df[(df.attack_stage.isna()) & (df.day == 5) & df.payload.notna()]
pump = normal[normal.device_type == "infusion_pump"]
legit_payloads = [p.encode() for p in pump.payload.head(N)]
inject_payloads = [p.encode() for p in df[df.attack_stage == "inject"].payload.dropna().sample(N, random_state=1)]
exfil_payloads = [p.encode() for p in df[df.attack_stage == "exfil"].payload.dropna().sample(N, random_state=2)]
pump_name = pump.device_name.iloc[0]

gw = Gateway()
devices = {n: Device(n, gw.ltk.public_key()) for n in sorted(df.device_name.unique())}
for d in devices.values():
    gw.register(d)
pump_dev = devices[pump_name]

rows = []
def record(attack, mitre, how, accepted, total, stopped_by):
    rows.append({"attack": attack, "dataset_class": mitre, "simulation": how, "attempts": total,
                 "accepted": accepted, "rejected": total - accepted, "stopped_by": stopped_by})
    print(rows[-1], flush=True)

# 0. Legitimate traffic: all records must pass
ds, gs = handshake(pump_dev, gw)
recs = [ds.seal(b"DATA", p) for p in legit_payloads]
ok = sum(gs.open(r)[0] == p for r, p in zip(recs, legit_payloads))
record("Legitimate pump traffic", "normal", f"{N} real day 5 infusion pump payloads", ok, N, "none (all should pass)")

# 1. Eavesdropping / exfiltration: passive attacker records every byte on the wire
sniffed = b"".join(r["ct"] for r in recs)
plain = b"".join(legit_payloads)
leaks = sum(any(k in r["ct"] for k in (b"heart_rate", b"blood_pressure", b"temperature", b"oxygen")) for r in recs)
ex_ds, ex_gs = handshake(pump_dev, gw)
ex_recs = [ex_ds.seal(b"DATA", p) for p in exfil_payloads]
leaks += sum(any(k in r["ct"] for k in (b"heart_rate", b"blood_pressure")) for r in ex_recs)
record("Eavesdropping on readings", "exfil", f"search {2 * N} captured records for vital-sign field names",
       leaks, 2 * N, "Ascon encryption")
ent = {"plaintext_bits_per_byte": entropy(plain), "ciphertext_bits_per_byte": entropy(sniffed),
       "plaintext_distinct_bytes": int(len(set(plain))), "ciphertext_distinct_bytes": int(len(set(sniffed)))}
np.save(f"{out}/byte_hist_plain.npy", np.bincount(np.frombuffer(plain, dtype=np.uint8), minlength=256))
np.save(f"{out}/byte_hist_cipher.npy", np.bincount(np.frombuffer(sniffed, dtype=np.uint8), minlength=256))

# 2. Passive attacker who also captured the handshake tries the obvious key guesses
hits = 0
for _ in range(N):
    m1 = pump_dev.hello(); m2, _ = gw.respond(m1); dsx, _ = pump_dev.finish(m2)
    rec = dsx.seal(b"DATA", legit_payloads[0])
    # attacker knows both public ephemeral keys and nonces; tries HKDF over their concatenation
    for guess in (m1["eph"] + m2["eph"], hashlib.sha256(m1["eph"] + m2["eph"]).digest()):
        k = derive(guess, m1["n"], m2["n"], b"")[0]
        n = b"\x01" + bytes(7) + (1).to_bytes(8, "big")
        hits += ascon.ascon_decrypt(k, n, Session.ad(pump_dev.id, b"DATA", 1), rec["ct"], variant=V) is not None
record("Key recovery from captured handshake", "exfil", f"{N} recorded handshakes, 2 key guesses each",
       hits, N, "X25519 secret never sent")

# 3. ARP-spoofing man in the middle: swap the device's ephemeral key for the attacker's
mitm_ok = 0
for _ in range(N):
    m1 = dict(pump_dev.hello())
    m1["eph"] = x25519.X25519PrivateKey.generate().public_key().public_bytes(*RAW)
    mitm_ok += gw.respond(m1)[0] is not None
record("Man in the middle, key swap toward gateway", "spoof", f"{N} handshakes with M1 key replaced", mitm_ok, N,
       "device signature over M1")

mitm_ok = 0
fake_gw = ec.generate_private_key(ec.SECP256R1())
for _ in range(N):
    m1 = pump_dev.hello(); m2, _ = gw.respond(m1); m2 = dict(m2)
    eph_a = x25519.X25519PrivateKey.generate()
    m2["eph"] = eph_a.public_key().public_bytes(*RAW)
    h1 = hashlib.sha256(m1["id"] + m1["eph"] + m1["n"] + m1["sig"]).digest()
    m2["sig"] = sign(fake_gw, b"M2" + h1 + m2["id"] + m2["eph"] + m2["n"])  # attacker re-signs with own key
    mitm_ok += pump_dev.finish(m2)[0] is not None
record("Man in the middle, fake gateway", "spoof", f"{N} handshakes with M2 re-signed by attacker", mitm_ok, N,
       "gateway signature over M2")

# 4. Device impersonation: attacker claims a registered device ID with its own key pair
imp = 0
for _ in range(N):
    fake = Device(pump_name, gw.ltk.public_key())
    imp += gw.respond(fake.hello())[0] is not None
record("Device impersonation", "spoof", f"{N} handshakes signed with attacker key under real pump ID", imp, N,
       "registered public key")

# 5. Rogue device / reconnaissance probe: unknown ID or random bytes
probe = 0
for i in range(N):
    m1 = {"id": f"SCANNER_{i}".encode(), "eph": os.urandom(32), "n": os.urandom(16), "sig": os.urandom(70)}
    probe += gw.respond(m1)[0] is not None
record("Unauthenticated probe", "recon", f"{N} handshake requests from unregistered IDs", probe, N,
       "device registry")

# 6. Command injection: forged records carrying real injection payloads
ds, gs = handshake(pump_dev, gw)
inj = 0
for i, p in enumerate(inject_payloads, start=1):
    fake_ct = os.urandom(len(p) + 16)
    inj += gs.open({"dev": pump_dev.id, "type": b"CMD", "ctr": i, "ct": fake_ct})[0] is not None
record("Command injection, forged record", "inject", f"{N} real injection payloads with random ciphertext and tag",
       inj, N, "Ascon tag")

# 6b. Injection with a key stolen from another device (ECG), aimed at the pump session
ecg = next(d for n, d in devices.items() if n.startswith("ECG"))
ecg_s, _ = handshake(ecg, gw)
inj = 0
for p in inject_payloads:
    r = ecg_s.seal(b"CMD", p); r = dict(r, dev=pump_dev.id)
    inj += gs.open(r)[0] is not None
record("Command injection with another device's key", "inject", f"{N} records sealed under a compromised ECG session",
       inj, N, "per-session keys")

# 7. Replay of captured legitimate records
ds, gs = handshake(pump_dev, gw)
captured = [ds.seal(b"CMD", p) for p in legit_payloads[:N]]
for r in captured:
    gs.open(r)
rep = sum(gs.open(r)[0] is not None for r in captured)
record("Replay in same session", "inject", f"{N} captured records sent again", rep, N, "counter check")
ds2, gs2 = handshake(pump_dev, gw)
rep = sum(gs2.open(r)[0] is not None for r in captured)
record("Replay into a new session", "inject", f"{N} old records sent to a fresh session", rep, N,
       "fresh session keys")

# 8. Tampering in transit
ds, gs = handshake(pump_dev, gw)
kinds = {"ciphertext bit": 0, "tag bit": 0, "message type": 0, "counter": 0}
for p in legit_payloads[:N // 4]:
    for kind in kinds:
        r = ds.seal(b"DATA", p)
        if kind == "ciphertext bit":
            b = bytearray(r["ct"]); b[random.randrange(len(p))] ^= 1 << random.randrange(8); r["ct"] = bytes(b)
        elif kind == "tag bit":
            b = bytearray(r["ct"]); b[-1 - random.randrange(16)] ^= 1 << random.randrange(8); r["ct"] = bytes(b)
        elif kind == "message type":
            r["type"] = b"CMD"
        else:
            r["ctr"] += 1000000
        kinds[kind] += gs.open(r)[0] is not None
record("Tampering in transit", "inject", f"{N} records: {N // 4} each with flipped ciphertext bit, tag bit, type, counter",
       sum(kinds.values()), N, "Ascon tag over ciphertext and header")

# 9. Deletion: attacker drops 10% of records; receiver must notice
ds, gs = handshake(pump_dev, gw)
dropped = 0
for p in legit_payloads:
    r = ds.seal(b"DATA", p)
    if random.random() < 0.1:
        dropped += 1
        continue
    gs.open(r)
rows.append({"attack": "Selective deletion", "dataset_class": "exfil/spoof", "simulation": f"{N} records, {dropped} dropped",
             "attempts": dropped, "accepted": dropped - gs.gaps, "rejected": gs.gaps,
             "stopped_by": "counter gap detection (detected, not prevented)"})
print(rows[-1])

# 10. Stolen long-term key: an honest limitation
fake = Device(pump_name, gw.ltk.public_key()); fake.ltk = pump_dev.ltk
stolen = sum(gw.respond(fake.hello())[0] is not None for _ in range(100))
record("Stolen long-term device key", "spoof", "100 handshakes with the real pump's stolen key", stolen, 100,
       "not stopped; needs key revocation")

# ---------------------------------------------------------------- costs
def t(fn, reps=200):
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1e3

m1 = pump_dev.hello(); m2, _ = gw.respond(m1)
size = lambda m: sum(len(v) for v in m.values())
cost = {"handshake_ms_total": t(lambda: handshake(pump_dev, gw)),
        "m1_bytes": size(m1), "m2_bytes": size(m2),
        "record_header_bytes": len(pump_dev.id) + 4 + 8, "tag_bytes": 16,
        "entropy": ent, "tamper_breakdown_accepted": kinds}
ds, gs = handshake(pump_dev, gw)
t0 = time.perf_counter()
for p in legit_payloads:
    gs.open(ds.seal(b"DATA", p))
cost["seal_open_ms_per_record"] = (time.perf_counter() - t0) / N * 1e3
print(cost)
pd.DataFrame(rows).to_csv(f"{out}/results_security_tests.csv", index=False)
json.dump(cost, open(f"{out}/results_security_cost.json", "w"), indent=1)
