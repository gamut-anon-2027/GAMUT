# GAMUT: Class-Conditional Conformal Forecast Bands Under Latent Type Uncertainty

<p align="center">
  <img src="paper/figures/gamut_framework.png" alt="GAMUT Framework Overview" width="98%">
</p>

Anonymous reproducibility artifact for **GAMUT** (*Guarantees for All Members Under Type uncertainty*), a conformal calibration framework for multi-horizon forecast bands that targets finite-sample and empirical coverage **for every latent class** when ground-truth classes are observed in calibration data (e.g., via spectroscopy) but remain latent at test time.

- **Anonymous Repository:** `https://github.com/gamut-anon-2027/GAMUT`

---

## 1. Quickstart (`< 25s` Pure-CPU Verification)

Run the standalone CPU verification suite (zero GPU, zero external repository checkouts, and zero raw astronomical downloads required):

```bash
python verify_artifact.py
```

`verify_artifact.py` performs:
1. **Integrity & Syntax Audit**: Verifies every SHA-256 entry in `SHA256SUMS.txt`, compiles all `.py` modules via `py_compile`, checks `GAMUT_Technical_Report.pdf`, and asserts zero de-anonymizing tokens.
2. **Controlled Synthetic Suite (`kappa in {0.5, 1.0, 2.0}`)**: Generates the latent-class synthetic benchmark on the fly and executes `gamut.methods.gamut` (both default cross-conformal and `crc=True` disjoint half-split Theorem 1 certification) alongside `Split CP`, `Two-step CP`, and `Max-class CP` on CPU, verifying empirical per-class validity (`>= 1 - alpha`), temperature invariance across `kappa`, and `>= 25%` band-width reduction relative to `Max-class CP`.
3. **Theoretical Identity & C3 Fixed-Point Audit**: Checks Proposition 1's exact coverage-gap decomposition against empirical miscoverage and verifies C3 multiplicative threshold equalization (`max_c |log(t_c / t_bar)| < 0.005`).
4. **Paper Evidence Reconciliation**: Recomputes aggregate validity, worst-class coverage, class-coverage gap (CCG), and width ratios across all 20 main benchmark--origin settings and both held-out `PLAsTiCC-WFD-02` / `PLAsTiCC-WFD-03` cohorts directly from `results/summary.json`, `results/macros.json`, and `results/bootstrap.json`.

---

## 2. Architecture Summary

GAMUT approximates the population-optimal class-valid superlevel set (**Proposition 2**) and certifies finite-sample per-class coverage under disjoint splits (**Theorem 1**) through three modules codified in `configs/gamut_frozen_protocol.yaml`:

| Module | Implementation (`gamut/methods.py`) | Role |
| :--- | :--- | :--- |
| **C1 — Hypothesis-Conditional Forecaster** | Shared quantile ensemble queried across all $K$ class hypotheses + per-$(c, b)$ Gaussian-smoothed standardized residual densities ($[-60, 60]$, $2\times$ Silverman bandwidth, $<150$-point bin pooling) scored **leave-one-object-out**. | Estimates $\hat f_c(y \mid x)$ across all $K$ hypotheses while preventing rare-class variance collapse and self-density inflation. |
| **C2 — Calibrated Membership Posterior** | Cross-entropy temperature scaling $\hat p_c(x_0) \propto \tilde p_c(x_0)^{1/T}$ on calibration labels. | Aligns classifier probabilities with Bayes likelihood-ratio weights and guarantees invariance to multiplicative power distortions. |
| **C3 — Dual-Weighted Level-Set Calibration** | Damped multiplicative fixed point ($\tau = 0.005$, $I_{\max} = 100$) equalizing per-class object-level conformal risk-control thresholds $t_c(v)$ across adaptive horizon cells, certifying $\hat t_b = \min_c t_c(v)$ over classes with $n_{c,b} \ge 1/\alpha - 1$. | Approximates complementary slackness and enforces per-class coverage without worst-case union bloat (`crc=True` activates strict Half-A / Half-B Theorem 1 certification). |

---

## 3. Repository Structure

```text
GAMUT-Anonymous-Artifact/
├── GAMUT_Technical_Report.pdf        # Standalone anonymous technical report & Appendices A-M (proofs + full tables)
├── README.md                         # Double-blind artifact documentation & reproduction guide
├── RESEARCH_BRIEF.md                 # Concise problem, scope, and evaluation brief
├── SHA256SUMS.txt                    # Cryptographic SHA-256 manifest of all packaged files
├── configs/
│   └── gamut_frozen_protocol.yaml    # Frozen LightGBM, KDE, and C1-C3 calibration hyperparameters
├── gamut/
│   ├── __init__.py
│   ├── data.py                       # Point-level & object-level Task container and lead-time bin edges
│   ├── methods.py                    # GAMUT (default & crc=True), 12 ablations, and 8 conformal baselines
│   ├── latent_baselines.py           # Two-step CP, Max-class CP, CPTC, Kandinsky CP, MDCP, and +C1 variants
│   ├── metrics.py                    # Point-pooled & object-level per-class coverage, CCG, width, interval score
│   └── variants.py                   # Controlled calibration & pooling sensitivity variants
├── benchmarks/
│   ├── registry.py                   # Uniform benchmark loader & out-of-fold classifier interface
│   ├── synthetic.py                  # Controlled 3-class latent-uncertainty synthetic generator (kappa in {0.5, 1, 2})
│   ├── ucr.py                        # UCR Time Series Archive builder (StarLightCurves, ECG5000, ElectricDevices, Wafer)
│   ├── plasticc.py                   # Unblinded LSST PLAsTiCC builder (train, DDF, held-out WFD-02 & WFD-03)
│   └── ztf.py                        # Public ZTF Bright Transient Survey (ZTF-BTS) prefix-causal builder
├── scripts/                          # End-to-end cross-fitting, evaluation, strict-split, closure, and table scripts
├── paper/figures/                    # Publication framework diagram and vector diagnostic figures
├── results/                          # Complete per-benchmark, strict-split, bootstrap, oracle, and closure JSON records
├── requirements.txt                  # Pinned Python CPU dependencies
└── verify_artifact.py                # Fast (<25s) self-contained CPU verification entrypoint
```

---

## 4. Full Benchmark Reproduction from Public Datasets

All empirical benchmarks draw exclusively on public datasets: the ZTF Bright Transient Survey (`ZTF-BTS`, following the published FLARE prefix-feature specification of Sasli et al., 2026), the unblinded LSST `PLAsTiCC` archive (Kessler et al., 2019; Zenodo `doi:10.5281/zenodo.2539456`), and the `UCR Time Series Archive` (Dau et al., 2019).

```bash
pip install -r requirements.txt

# 1. Controlled synthetic suite (runs standalone without external downloads)
python -m benchmarks.synthetic --kappa 0.5 1 2
python scripts/evaluate.py --bench synthetic_k1 --h 0 --ablations
python scripts/synthetic_oracle.py

# 2. Build empirical benchmark arrays once public raw archives are placed under external/
python -m benchmarks.ucr --dataset StarLightCurves   # also ECG5000, ElectricDevices, Wafer
python -m benchmarks.plasticc --which train          # also ddf, wfd, wfd03
python -m benchmarks.ztf --paper-data external/paper_data

# 3. Cross-fit base models, run GAMUT + all 13 external baselines (+C1 controls) + ablations, strict 3-way split, and regenerate tables
python scripts/run_all.py
python scripts/bootstrap.py
python scripts/make_tables.py
```

---

## 5. Double-Blind Citation

```bibtex
@inproceedings{anonymous2027gamut,
  title     = {{GAMUT}: Class-Conditional Conformal Forecast Bands Under Latent Type Uncertainty},
  author    = {Anonymous Authors},
  booktitle = {Double-Blind Conference Submission},
  year      = {2027}
}
```
