from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
for name in ["test_revision.py","phase2/test_phase2.py","phase3/test_phase3.py"]:
    subprocess.run([sys.executable,str(root/name)],cwd=root,check=True)
