"""One-command reconstruction of new analyses only (from archived simulator arrays)."""
import subprocess,sys
from pathlib import Path
root=Path(__file__).parent
for file in ("run_revision.py","run_extensions.py","run_validation_audit.py","make_figures.py","test_revision.py"):
    subprocess.run([sys.executable,str(root/file)],cwd=root,check=True)
