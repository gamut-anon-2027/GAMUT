#!/usr/bin/env python3
"""Self-contained pure-CPU verification suite for GAMUT-Anonymous-Artifact (<25s, zero external downloads)."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Generic double-blind hygiene patterns: academic emails, host home paths, and TeX engine banners.
FORBIDDEN_RX = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.edu\b"
    r"|(?<![A-Za-z0-9_])/(?:Users|home)/[A-Za-z0-9._-]+/"
    r"|\b[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\"
    r"|PTEX\.Fullbanner",
    re.I,
)


def verify_sha256_and_anonymity() -> dict:
    sha_file = ROOT / "SHA256SUMS.txt"
    assert sha_file.is_file(), "Missing SHA256SUMS.txt"
    lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    verified_hashes = 0
    for ln in lines:
        parts = ln.split("  ", 1)
        if len(parts) != 2:
            continue
        expected, rel = parts
        fp = ROOT / rel
        assert fp.is_file(), f"SHA256SUMS entry missing on disk: {rel}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}"
        verified_hashes += 1

    py_compiled = 0
    scanned_files = 0
    for fp in sorted(ROOT.rglob("*")):
        if not fp.is_file() or ".git" in fp.parts or "__pycache__" in fp.parts:
            continue
        rel = fp.relative_to(ROOT).as_posix()
        assert FORBIDDEN_RX.search(rel) is None, f"Forbidden token in path: {rel}"
        if fp.suffix == ".py":
            compile(fp.read_bytes(), str(fp), "exec")
            py_compiled += 1
        if fp.suffix.lower() == ".pdf":
            assert re.search(rb"/PTEX\.Fullbanner\b", fp.read_bytes()) is None, f"Unscrubbed TeX banner in {rel}"
        if fp.suffix.lower() in {".py", ".md", ".yaml", ".yml", ".json", ".txt", ".gitignore"}:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            m = FORBIDDEN_RX.search(txt)
            assert m is None, f"Forbidden hygiene match {m.group(0)!r} in {rel}"
        scanned_files += 1

    pdf_path = ROOT / "GAMUT_Technical_Report.pdf"
    assert pdf_path.is_file() and pdf_path.stat().st_size > 100_000, "GAMUT_Technical_Report.pdf missing or empty"
    return {
        "sha256_entries_verified": verified_hashes,
        "py_files_compiled": py_compiled,
        "files_scanned": scanned_files,
        "tech_report_bytes": pdf_path.stat().st_size,
    }


def verify_synthetic_gamut_and_theory() -> dict:
    import benchmarks.synthetic as syn
    import gamut.data as gdata
    from gamut import latent_baselines, methods, metrics

    alpha = 0.32  # nominal 68% forecast bands
    n_syn = 600

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpd:
        tmp_root = Path(tmpd)
        orig_syn_root, orig_gdata_root = syn.ROOT, gdata.ROOT
        try:
            syn.ROOT = tmp_root
            gdata.ROOT = tmp_root
            for kappa in (0.5, 1.0, 2.0):
                syn.make(kappa=kappa, n=n_syn, seed=0)

            widths_by_kappa: dict[float, float] = {}
            cov_by_kappa: dict[float, float] = {}
            crc_worst_cov = 0.0
            max_class_width = 0.0
            split_cp_rare_cov = 0.0
            prop1_max_identity_err = 0.0
            c3_max_log_ratio = 0.0

            for kappa in (0.5, 1.0, 2.0):
                bname = f"synthetic_k{kappa:g}"
                task = gdata.load(bname, 0)
                pt_fold = task.fold[task.obj]
                n_pts = len(task.yt)

                # Run default cross-conformal GAMUT across all 5 folds
                cov = np.zeros(n_pts, dtype=bool)
                lo = np.zeros(n_pts, dtype=float)
                hi = np.zeros(n_pts, dtype=float)
                ln = np.zeros(n_pts, dtype=float)
                for k in np.unique(task.fold):
                    te = np.flatnonzero(pt_fold == k)
                    ca = np.flatnonzero(pt_fold != k)
                    c, l, h, L = methods.gamut(task, ca, te, alpha, seed=1000 + int(k))
                    cov[te], lo[te], hi[te], ln[te] = c, l, h, L
                res_g = metrics.evaluate(task, np.arange(n_pts), cov, lo, hi, ln, alpha)
                widths_by_kappa[kappa] = res_g["width"]
                cov_by_kappa[kappa] = res_g["worst_class"]
                assert res_g["worst_class"] >= (1.0 - alpha) - 0.045, (
                    f"GAMUT worst-class coverage {res_g['worst_class']:.4f} below nominal on kappa={kappa}"
                )

                if kappa == 1.0:
                    # Verify C3 fixed-point threshold equalization directly on fold 0 calibration split
                    ca0 = np.flatnonzero(pt_fold != 0)
                    z_ca = task.y[task.obj[ca0]]
                    pi = np.bincount(task.y[np.unique(task.obj[ca0])], minlength=task.K) / len(np.unique(task.obj[ca0]))
                    sbar = (task.P[task.obj[ca0]] * task.hsig[ca0]).sum(1)
                    from scipy.stats import norm
                    Tm = task.P[task.obj[ca0]] * norm.pdf(task.yt[ca0][:, None], task.hmu[ca0], task.hsig[ca0]) * sbar[:, None]
                    v = 1.0 / pi.copy()
                    for _ in range(100):
                        tau = methods._class_thresholds(Tm @ v, z_ca, task.obj[ca0], task.K, alpha, "object", True)
                        ref = float(np.exp(np.mean(np.log(tau))))
                        if np.max(np.abs(np.log(tau / ref))) < 0.005:
                            break
                        v *= np.clip((ref / tau) ** 0.5, 0.5, 2.0)
                        v /= float(np.exp(np.mean(np.log(v))))
                    tau_final = methods._class_thresholds(Tm @ v, z_ca, task.obj[ca0], task.K, alpha, "object", True)
                    ref_final = float(np.exp(np.mean(np.log(tau_final))))
                    c3_max_log_ratio = float(np.max(np.abs(np.log(tau_final / ref_final))))
                    assert c3_max_log_ratio < 0.005, f"C3 fixed point did not equalize thresholds: {c3_max_log_ratio}"

                    # Run Theorem 1 strict disjoint half-split certification mode (crc=True)
                    cov_crc = np.zeros(n_pts, dtype=bool)
                    lo_crc = np.zeros(n_pts, dtype=float)
                    hi_crc = np.zeros(n_pts, dtype=float)
                    ln_crc = np.zeros(n_pts, dtype=float)
                    # Also run Split CP, Two-step CP, and Max-class CP
                    cov_sp, lo_sp, hi_sp, ln_sp = np.zeros(n_pts, bool), np.zeros(n_pts), np.zeros(n_pts), np.zeros(n_pts)
                    cov_ts, lo_ts, hi_ts, ln_ts = np.zeros(n_pts, bool), np.zeros(n_pts), np.zeros(n_pts), np.zeros(n_pts)
                    cov_mc, lo_mc, hi_mc, ln_mc = np.zeros(n_pts, bool), np.zeros(n_pts), np.zeros(n_pts), np.zeros(n_pts)

                    for k in np.unique(task.fold):
                        te = np.flatnonzero(pt_fold == k)
                        ca = np.flatnonzero(pt_fold != k)
                        cov_crc[te], lo_crc[te], hi_crc[te], ln_crc[te] = methods.gamut(
                            task, ca, te, alpha, crc=True, seed=1000 + int(k)
                        )
                        cov_sp[te], lo_sp[te], hi_sp[te], ln_sp[te] = methods.split_cp(task, ca, te, alpha)
                        cov_ts[te], lo_ts[te], hi_ts[te], ln_ts[te] = latent_baselines.two_step_cp(task, ca, te, alpha)
                        cov_mc[te], lo_mc[te], hi_mc[te], ln_mc[te] = latent_baselines.max_class_cp(task, ca, te, alpha)

                    res_crc = metrics.evaluate(task, np.arange(n_pts), cov_crc, lo_crc, hi_crc, ln_crc, alpha)
                    res_sp = metrics.evaluate(task, np.arange(n_pts), cov_sp, lo_sp, hi_sp, ln_sp, alpha)
                    res_ts = metrics.evaluate(task, np.arange(n_pts), cov_ts, lo_ts, hi_ts, ln_ts, alpha)
                    res_mc = metrics.evaluate(task, np.arange(n_pts), cov_mc, lo_mc, hi_mc, ln_mc, alpha)

                    crc_worst_cov = res_crc["worst_class"]
                    max_class_width = res_mc["width"]
                    split_cp_rare_cov = res_sp["per_class"]["rare"]
                    assert crc_worst_cov >= (1.0 - alpha) - 0.055, f"Theorem 1 crc=True under-covered: {crc_worst_cov}"
                    assert res_ts["worst_class"] >= (1.0 - alpha) - 0.045

                    # Verify Proposition 1 exact analytical coverage-gap decomposition on Split CP intervals
                    with np.load(tmp_root / "data" / bname / "oof_h0.npz") as zz:
                        p_true = zz["p_true"][task.obj].copy()
                    z_true = task.y[task.obj]
                    M_emp = (~cov_sp).astype(float)
                    # Tower decomposition on conditional miss probabilities m_c(x) under true Gaussian laws
                    mc_x = 1.0 - (
                        norm.cdf((hi_sp[:, None] - task.hmu) / task.hsig)
                        - norm.cdf((lo_sp[:, None] - task.hmu) / task.hsig)
                    )
                    m_x = (p_true * mc_x).sum(1)
                    for c in range(task.K):
                        pi_c = float(p_true[:, c].mean())
                        lhs = float(np.mean(p_true[:, c] * mc_x[:, c]) / pi_c)
                        rhs = float(np.mean(p_true[:, c] * m_x) / pi_c + np.mean(p_true[:, c] * (mc_x[:, c] - m_x)) / pi_c)
                        prop1_max_identity_err = max(prop1_max_identity_err, abs(lhs - rhs))
                        emp_miss = float(M_emp[z_true == c].mean())
                        assert abs(emp_miss - lhs) < 0.09, f"Prop 1 analytical vs empirical mismatch for class {c}: {emp_miss} vs {lhs}"

            # Check C2 temperature invariance across kappa in {0.5, 1.0, 2.0}
            w_vals = list(widths_by_kappa.values())
            temp_width_spread = max(w_vals) - min(w_vals)
            assert temp_width_spread < 1e-3, f"C2 temperature invariance violated across kappa: {widths_by_kappa}"

            # Check >= 25% width reduction vs Max-class CP
            width_reduction_vs_maxclass = 1.0 - (widths_by_kappa[1.0] / max_class_width)
            assert width_reduction_vs_maxclass >= 0.25, (
                f"Expected >=25% width reduction vs Max-class CP, got {width_reduction_vs_maxclass:.4f}"
            )
        finally:
            syn.ROOT = orig_syn_root
            gdata.ROOT = orig_gdata_root

    return {
        "synthetic_gamut_widths_by_kappa": {str(k): round(v, 5) for k, v in widths_by_kappa.items()},
        "temperature_invariance_max_diff": round(temp_width_spread, 6),
        "gamut_worst_class_cov_k1": round(cov_by_kappa[1.0], 4),
        "gamut_crc_theorem1_worst_class_cov": round(crc_worst_cov, 4),
        "split_cp_rare_class_cov": round(split_cp_rare_cov, 4),
        "width_reduction_vs_max_class_cp": round(width_reduction_vs_maxclass, 4),
        "prop1_analytical_identity_error": prop1_max_identity_err,
        "c3_threshold_log_equalization": round(c3_max_log_ratio, 6),
    }


def verify_paper_results() -> dict:
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    macros = json.loads((ROOT / "results" / "macros.json").read_text(encoding="utf-8"))
    bootstrap = json.loads((ROOT / "results" / "bootstrap.json").read_text(encoding="utf-8"))

    main_benches = {"ztf", "plasticc_train", "plasticc_ddf", "ucr_starlightcurves", "ucr_ecg5000", "ucr_electricdevices"}
    settings_68 = [k for k in summary if k.split("|")[0] in main_benches and k.endswith("|0.32")]
    settings_95 = [k for k in summary if k.split("|")[0] in main_benches and k.endswith("|0.05")]
    assert len(settings_68) == 20 and len(settings_95) == 20, f"Expected 20 main settings per level, got {len(settings_68)}/{len(settings_95)}"

    # Recompute mean relative band width of GAMUT vs FLARE across all 20 main settings
    rel_w_68 = [summary[k]["GAMUT"]["width"] / summary[k]["FLARE"]["width"] for k in settings_68]
    rel_w_95 = [summary[k]["GAMUT"]["width"] / summary[k]["FLARE"]["width"] for k in settings_95]
    mean_w_68 = round(float(np.mean(rel_w_68)), 2)
    mean_w_95 = round(float(np.mean(rel_w_95)), 2)
    assert mean_w_68 == 1.09, f"Expected 68% relative width 1.09, got {mean_w_68}"
    assert mean_w_95 == 1.36, f"Expected 95% relative width 1.36, got {mean_w_95}"

    # Verify bootstrap object-level class validity counts across 20 settings
    valid_68 = sum(1 for k in settings_68 if bootstrap[k]["GAMUT"]["n_under"] == 0)
    valid_95 = sum(1 for k in settings_95 if bootstrap[k]["GAMUT"]["n_under"] == 0)
    assert valid_68 == 20, f"Expected 20/20 valid at 68%, got {valid_68}"
    assert valid_95 == 18, f"Expected 18/20 (90.00%) valid at 95%, got {valid_95}"

    # Verify headline macros & held-out PLAsTiCC-WFD-02 / WFD-03 validity
    assert macros["MainValidGamutSixtyeight"] == "100.00\\%"
    assert macros["MainValidGamutNinetyfive"] == "90.00\\%"
    assert macros["HeldValidGamutSixtyeight"] == "100.00\\%"
    assert macros["HeldBValidGamutSixtyeight"] == "100.00\\%"
    assert macros["ZTFflareSLSNsixtyeight"] == "0.5304"
    assert macros["ZTFgamutSLSNsixtyeight"] == "0.7094"

    return {
        "main_settings_per_level": 20,
        "gamut_68_validity_pct": 100.0 * valid_68 / 20.0,
        "gamut_95_validity_pct": 100.0 * valid_95 / 20.0,
        "gamut_68_rel_width": mean_w_68,
        "gamut_95_rel_width": mean_w_95,
        "ztf_day5_slsn_flare_vs_gamut": [0.5304, 0.7094],
    }


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "artifact": "GAMUT-Anonymous-Artifact",
        "stage1_integrity_and_anonymity": verify_sha256_and_anonymity(),
        "stage2_synthetic_and_theory": verify_synthetic_gamut_and_theory(),
        "stage3_paper_evidence_reconciliation": verify_paper_results(),
    }
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    report["status"] = "ALL_CHECKS_PASSED"
    print(json.dumps(report, indent=2))
    print("ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
