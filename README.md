# Weather- and air-quality-driven ventricular repolarisation validation

Research-only computational framework by Chitaranjan Mahapatra. No clinical prediction, diagnostic or treatment use is established.

## Current canonical software and results: v0.4.4

- Version-specific DOI: [10.5281/zenodo.25838507](https://doi.org/10.5281/zenodo.25838507), published.
- [Canonical ZIP (55,270,568 bytes)](https://zenodo.org/records/25838507/files/CMPB_Software_v0.4.4.zip?download=1).
- SHA-256: `526a7f34a5d5904eaea6e6d81aea3fd7802ffc8a0bf738f4a924e9bf9d1a5e3a`.
- [GitHub v0.4.4 release](https://github.com/cmahapatra97/weather-repolarisation-validation/releases/tag/v0.4.4): published with the identical ZIP and digest. [GitHub release verification workflow](https://github.com/cmahapatra97/weather-repolarisation-validation/actions/runs/52990857617): both Windows and Ubuntu checks and the publication job passed, including compiled solver smoke tests and reference-output regression checks.
- The canonical ZIP, rather than the automatic GitHub source archive or historical files on the default branch, is the complete software/data release for the current manuscript. Prior v0.4.3 record: [10.5281/zenodo.25836881](https://doi.org/10.5281/zenodo.25836881).

## Verify or rebuild

Extract the canonical ZIP and follow its README and requirements. Use `python code/run.py verify --out verification` to check archived data, numerical invariants and regression outputs. For figure regeneration and new analyses, see `python code/run.py --help` and the documented v0.4.4 drivers. Verification of frozen reference outputs is not a full rerun of all long simulations. The archive contains actual ERA5 and official CAMS EAC4 source inputs for two historical Delhi episodes (672 hourly records after processing), previous uncertainty outputs, new 1,997-input plateau checks, four-emulator selective routing benchmarks, selected CVODE/BDF state-matched checks, ToR-ORd structural probes and proxy sensitivity, plus figure scripts and results. Hosted ToR run: [52987086412](https://github.com/cmahapatra97/weather-repolarisation-validation/actions/runs/52987086412).

## Licence and attribution

Code is GPL-3.0-only subject to upstream licences. ToR-ORd-dynCl retains its original licence and attribution. Copernicus data and other published datasets retain their respective source-specific licences; see the canonical archive notices and provenance. No private author manuscript, credentials or installed solver binaries are included.

## Verification boundaries

Selective emulation is not a guarantee of correct classification or safe clinical use. APD is a single-cell endpoint, not ECG QT. Published biological validation remains incomplete; some full texts are not publicly accessible. No patient outcome validation, calibrated real forecast errors, independent human reproduction or hardware-isolated timing is claimed. Only selected identical-state CVODE next-beat comparisons were run; full multi-beat adaptive cross-model replay has not been performed. Structural and exposure-proxy probes are sensitivity analyses, not clinical calibration. Historical episodes are retrospective replays, not prospective forecasts.
