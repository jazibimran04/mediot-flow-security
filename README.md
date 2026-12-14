# MedIoT-Flow: attack detection with leakage control and lightweight cryptographic defence

Code and results for our NS312 (Information Security) research paper at the University of Central Punjab.
We train Logistic Regression, Random Forest and XGBoost on the MedIoT-Flow medical IoT traffic dataset,
check how much of their accuracy comes from simulator shortcuts, and build a secure device-to-gateway
channel (ECDSA-signed X25519 handshake, HKDF keys, Ascon-AEAD128 records with counters) that we attack
with the dataset's own attacks.

**Notebook:** [`notebooks/MedIoT_Flow_study.ipynb`](notebooks/MedIoT_Flow_study.ipynb) runs the whole study and shows every output.

Authors: Muhammad Jazib Imran, Umar Farooq, Ubaid ur Rehman.

## Data

The dataset is not stored in this repository. Download it from Kaggle:
https://www.kaggle.com/datasets/shahin121212/medical-iot-traffic-with-cyber-attacks
and unzip it so that `data/MedIoT_Flow_packet_level.csv` exists.

Ascon-AEAD128 comes from the designers' reference code. Clone it next to the code:

```
git clone https://github.com/meichlseder/pyascon third_party/pyascon
```

We used commit ed24e54 (18 November 2025).

## Run

```
pip install -r requirements.txt
mkdir -p work
python src/prepare_data.py data/MedIoT_Flow_packet_level.csv work
python src/train_models.py work
python src/analyse_and_plot.py work results/figures
python src/threshold_analysis.py work
python src/error_analysis.py work
python src/crypto_benchmark.py data/MedIoT_Flow_packet_level.csv third_party/pyascon work
python src/secure_channel.py data/MedIoT_Flow_packet_level.csv third_party/pyascon work
python src/plot_security.py work results/figures
python src/draw_protocol.py results/figures
```

Or open the notebook and run all cells. The whole run takes about 25 minutes on a 2-core laptop. Timing numbers will differ on other hardware.

## What each script does

| Script | Output |
|---|---|
| `src/prepare_data.py` | removes label and identifier columns, builds the full (27) and reduced (16) feature sets, class counts per day |
| `src/train_models.py` | trains 3 models x 2 tasks x 2 feature sets on days 1-3, validates on day 4, tests on day 5, counts false alarms on days 6-7; class weights vs SMOTE |
| `src/analyse_and_plot.py` | one-field shortcut audit, SHAP for the reduced 5-class XGBoost, Figures 1 and 3 to 7 (Figure 2 is drawn from fig2_pipeline.dot with Graphviz) |
| `src/threshold_analysis.py` | tunes the alarm threshold of the reduced binary XGBoost on day 4 for a target false alarm rate |
| `src/error_analysis.py` | false alarms of the reduced 5-class XGBoost broken down by device type |
| `src/secure_channel.py` | the secure channel and 13 attack tests with real dataset payloads (eavesdropping, man in the middle, impersonation, probing, injection, replay, tampering, deletion, stolen key) |
| `src/plot_security.py` | byte distribution of plaintext vs ciphertext |
| `src/draw_protocol.py` | handshake diagram |
| `src/crypto_benchmark.py` | Ascon-AEAD128, AES-128-GCM and ChaCha20-Poly1305 timing by size; Ascon on 2,000 real payloads with tamper tests; X25519, ECDH P-256, ECDSA P-256, Ed25519 timing |

## Results

All numbers in the paper come from the files in `results/tables`. Figures are in `results/figures`.

| Setting | Best day 5 macro-F1 |
|---|---|
| Binary, full features | 1.000 (all three models) |
| Binary, reduced features | 0.904 (Random Forest) |
| 5-class, full features | 1.000 (all three models) |
| 5-class, reduced features | 0.731 (Random Forest and XGBoost) |

| Secure channel test | Result |
|---|---|
| Legitimate records accepted | 1,000 / 1,000 |
| Malicious attempts stopped or detected | 12,101 / 12,101 |
| Stolen long-term key | accepted (needs revocation) |
| Handshake | 0.40 ms, 258 bytes |
| Ciphertext entropy | 8.00 bits/byte (plaintext 3.66) |

## Licence

Code: MIT. The dataset keeps the licence given by its author on Kaggle.
