"""Own-headline shares of the focal-firm markers left by the frozen short-ticker rule (decisions.md
Section C, 2026-11-24: disclosed, not masked): bare two-letter tickers MU and WM and the initials HJ.

  python jobs/marker_shares.py

For each marker: headlines whose masked text still holds it (capital first letter, vn.diagnose.
name_leftovers, the Phase 6 audit's measure) and the share that are the marked firm's own news.
Writes results/p6_marker_shares.csv (aggregates: one row per marker, no headline, no permno).
"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from vn.diagnose import name_leftovers

# (label, firm, permno, marker word). Micron and Heinz as in config MASK['check_names']; Waste Management
# is permno 11955 (aliases 'WASTE MANAGEMENT INC DEL', ticker WMI; the other two permnos carrying a WM
# alias, Western Maryland Railway and Washington Mutual, own none of the headlines holding WM).
MARKERS = [('MU', 'Micron', 53613, 'MU'), ('WM', 'Waste Management', 11955, 'WM'), ('HJ', 'H.J. Heinz', 23077, 'HJ')]


def main():
    docs = pd.read_parquet(os.path.join(ROOT, 'data', 'clean', 'docs.parquet'), columns=['permno', 'headline_masked'])
    pairs = [(label, permno, word) for label, _, permno, word in MARKERS]
    out = name_leftovers(docs, pairs).rename_axis('marker').reset_index()
    out.insert(1, 'firm', [firm for _, firm, _, _ in MARKERS])
    out = out.rename(columns={'headlines': 'headlines_with_marker', 'own_firm': 'own_firm_headlines'})
    print(out.to_string(index=False))
    out.to_csv(os.path.join(ROOT, 'results', 'p6_marker_shares.csv'), index=False)


if __name__ == '__main__':
    main()
