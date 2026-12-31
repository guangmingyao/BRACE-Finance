"""Run this manuscript example with the frozen solver."""
import os
from pathlib import Path
import sys
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from brace_finance.__main__ import main
if __name__=="__main__":
    sys.argv.insert(1,"F5")
    main()
