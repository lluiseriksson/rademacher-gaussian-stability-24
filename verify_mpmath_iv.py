#!/usr/bin/env python3
"""
Backend A Orchestrator: Quadrature-Free Outward-Rounded mpmath.iv Certification
for "The Sharp Fourth-Moment Gaussian Stability Constant for Rademacher Sums on (2, 4)".

Runs all four sub-certifiers in certifiers/:
  1. certifiers/cert_A1_A3b.py  (A1, A3a, A3b on [0.02, 0.38])
  2. certifiers/cert_A3c.py     (A3c tan-free derivative on [0.38, 0.50])
  3. certifiers/cert_A4.py      (A4 Case 2 lower branch, Zones 1, 2a, 2b, 3a, 3b, 3c)
  4. certifiers/cert_A5.py      (A5 Case 3: A5-1, A5-3, A5-2, A5-4)

Emits certificates/mpmath_iv_certificate.json with per-subcheck status, timings,
and SHA-256 hashes of all certifier scripts.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
CERT_DIR = os.path.join(ROOT, "certifiers")
OUT_PATH = os.path.join(ROOT, "certificates", "mpmath_iv_certificate.json")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_script(rel_path: str) -> tuple[str, float]:
    full = os.path.join(ROOT, rel_path)
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-u", full],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Certifier {rel_path} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    print(proc.stdout, end="", flush=True)
    return proc.stdout, dt


def main() -> None:
    t_all = time.time()
    scripts = [
        "certifiers/cert_A1_A3b.py",
        "certifiers/cert_A3c.py",
        "certifiers/cert_A4.py",
        "certifiers/cert_A5.py",
    ]
    logs = {}
    timings = {}
    hashes = {s: sha256_file(os.path.join(ROOT, s)) for s in scripts}
    for s in scripts:
        out, dt = run_script(s)
        logs[s] = out
        timings[s] = round(dt, 2)

    combined = "\n".join(logs.values())
    m_p = re.search(r"p_\* in \[+\s*([0-9.]+).*?,\s*\[?([0-9.]+)\]+", combined)
    m_c = re.search(r"c_\* in \[+\s*([0-9.]+).*?,\s*\[?([0-9.]+)\]+", combined)
    assert m_p and m_c, "Could not parse p_* / c_* enclosures from A1 output"

    tags = [
        ("A1", "[A1 PASS]"),
        ("A3a", "[A3a PASS]"),
        ("A3b", "[A3b PASS]"),
        ("A3c", "[A3c PASS]"),
        ("A4_Zone1", "[A4-Zone1 PASS]"),
        ("A4_Zone2a", "[A4-Zone2a PASS]"),
        ("A4_Zone2b", "[A4-Zone2b PASS]"),
        ("A4_Zone3a", "[A4-Zone3a PASS]"),
        ("A4_Zone3b", "[A4-Zone3b PASS]"),
        ("A4_Zone3c", "[A4-Zone3c PASS]"),
        ("A5_1", "[A5-1 PASS]"),
        ("A5_2", "[A5-2 PASS]"),
        ("A5_3", "[A5-3 PASS]"),
        ("A5_4", "[A5-4 PASS]"),
    ]
    subchecks = {}
    for key, marker in tags:
        lines = [ln.strip() for ln in combined.splitlines() if marker in ln]
        assert lines, f"Missing PASS marker {marker}"
        subchecks[key] = {"passed": True, "summary": lines[-1]}

    cert = {
        "backend": "A (quadrature-free outward-rounded mpmath.iv)",
        "all_passed": True,
        "total_runtime_s": round(time.time() - t_all, 2),
        "p_star_iv": [m_p.group(1), m_p.group(2)],
        "c_star_iv": [m_c.group(1), m_c.group(2)],
        "script_sha256": hashes,
        "script_timings_s": timings,
        "subchecks": subchecks,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(cert, fh, indent=2)
    print(f"[BACKEND A ALL PASS] Total {cert['total_runtime_s']}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
