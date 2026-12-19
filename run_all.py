"""Usage: python run_all.py  (re-executes the notebook end to end, about 10-15 min)"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                "--inplace", "--ExecutePreprocessor.timeout=3600",
                "Credit_Default_Capstone.ipynb"], check=True)
print("Done. See reports/ and models/.")
