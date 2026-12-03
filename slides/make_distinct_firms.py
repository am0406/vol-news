"""results/p1_distinct_firms.csv: the number of distinct firms (permnos; one permno per permco) in the
panel, 2010-2023. One aggregate count for the paper's data section (paper v3 brief, 2026-12-02).
Reads data/clean/panel.parquet (built by jobs/build_features.py). Run from the repo root:

  .venv/bin/python slides/make_distinct_firms.py
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
panel = pd.read_parquet(os.path.join(ROOT, 'data', 'clean', 'panel.parquet'), columns=['permno', 'week_start'])
out = pd.DataFrame({'firm_weeks': [len(panel)], 'distinct_firms': [panel['permno'].nunique()],
                    'first_week': [panel['week_start'].min().date()], 'last_week': [panel['week_start'].max().date()]})
print(out.to_string(index=False))
out.to_csv(os.path.join(ROOT, 'results', 'p1_distinct_firms.csv'), index=False)
