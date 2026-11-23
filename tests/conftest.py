"""pytest setup: import paths (src/ for vn, checks/ for the canary) and the pandas 3 guard."""
import os, sys, warnings
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'checks'), os.path.join(ROOT, 'jobs')]
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
