# Phase 2 computational rebuild

Run in an isolated copy of this directory within the project archive, preserving original input files in ../original. Outputs can overwrite the included reference CSV/NPZ files: keep a clean copy for comparison. No internet access is needed to reproduce the executed model analyses (assuming dependencies and compiler installed). No real climate data are included.

1. Run from archive root: python rebuild_reanalysis.py; python test_revision.py (phase 1).
2. cd phase2 and run python generate_cs.py. On Windows with .NET Framework compiler, use csc /optimize+ /out:TP06.exe TP06.cs (or the absolute path to csc.exe). Then python sim_runner.py.
3. python generate_rhs.py; python adaptive_verification.py; python adaptive_selected.py.
4. python global_uq_primary.py (long; 768 60-beat cases); optional pilot: python global_uq.py.
5. python tp06_matched_cells.py; python drug_control_tp06.py.
6. Use Python with Numba, NumPy and SciPy installed: python compile_cellml.py; python tor_cross_model.py; python tor_matched_cells.py; python drug_control_tor.py. The author CellML is GPL-3.0, see ToRORd_LICENSE.txt. This step can take hours. The supplied generated code is modified for the sensitivity analysis; retain the licence and original source.
7. python sbc_reduced.py; python decision_gates.py; python make_phase2_figures.py; python test_phase2.py.
8. cd .. and python build_phase2_docx.py. Figures are separate PDF/SVG/PNG files; not embedded in Word. 
9. Optional pending CVODE: install compatible scikit-sundae and run python cvode_verification_pending.py inside phase2. No CVODE results are included.
10. Optional pending Copernicus: inspect environment_data/requests.json and official CDS/ADS request forms, accept terms, set local CDS_API_KEY and ADS_API_KEY environment variables (do not put credentials in the repository or chat), then python prepare_climate_requests.py --download. Validate returned filenames and contents before analysis. No data or forecast-error results are included.

This is a private research checkpoint, not a released or independently validated software product. See CMPB_phase2_audit.md in the parent folder. Timing depends on hardware; do not compare measured wall times across unlike workloads.
