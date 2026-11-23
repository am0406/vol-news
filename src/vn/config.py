"""Every setting of the study, in one place, copied from notes/decisions.md Section B.

STATUS: PROPOSED. Not frozen yet. The design freeze (Phase 2) edits only this file, then tags
`design-freeze`. This is the only module allowed to hold dates (checks/audit_prep.py enforces it).
Pipeline functions never import this module; vol.ipynb (or a test) passes SPEC to them.
"""

SEED = 35137

# Sample and test window (decisions.md: "Sample and test window", "Tuning and refits")
SAMPLE_FIRST = '2010-01-04'          # first week_start (a Monday)
SAMPLE_LAST = '2023-12-25'           # last week_start (a Monday)
TEST_YEARS = [2019, 2020, 2021, 2022, 2023]
VAL_YEARS = 2                        # for test year Y: validate on Y-2..Y-1, train on years <= Y-3
TEXT_FIT_YEARS = (2010, 2018)        # tf-idf vocabulary/IDF, CountVectorizer, LDA fit here only

# Benchmark features (decisions.md: "Benchmark (R1)", "News volume (R2)")
FF12 = [f'ff12_{k}' for k in range(1, 12)]           # 11 dummies; industry 12 is the omitted base
R1_COLS = ['rv_w', 'rv_m', 'rv_y', 'ret_w', 'ret_w_neg', 'log_mcap', *FF12,
           'log_vix', 'earn_next', 'earn_last']
R2_COLS = R1_COLS + ['log1p_n_news', 'no_news']

# Ridge penalty grid (decisions.md: "Ridge penalty grid"): alpha = c * mean(diag(X'X)),
# c = 10**k for k = log10_lo..log10_hi; one widening of widen_decades at an edge.
C_GRID = {'log10_lo': -4, 'log10_hi': 4, 'widen_decades': 2}

# Rungs. base = OLS columns (never penalized); block = text block fit to the base residuals;
# scale = standardize the block on the news rows of the fit window (dense blocks) or not (tf-idf).
RUNGS = {
    'R1':  {'base': R1_COLS, 'block': None},
    'R2':  {'base': R2_COLS, 'block': None},
    'R3':  {'base': R2_COLS, 'block': 'lm', 'scale': True},
    'R4':  {'base': R2_COLS, 'block': 'tfidf', 'scale': False},
    'R6':  {'base': R2_COLS, 'block': 'emb', 'scale': True},
    'R7':  {'base': R2_COLS, 'block': 'llm_m', 'scale': True},
    'R7u': {'base': R2_COLS, 'block': 'llm_u', 'scale': True},
    # R8 (all blocks together) and the R4 elastic net are added in Phases 4-5.
}

# Evaluation (decisions.md: "Benchmark R0 and metrics", "Significance")
R0_MIN_WEEKS = 26                    # firm's own expanding mean once it has 26 earlier weeks of y
DM_PAIRS = [('R4', 'R7')]            # Diebold-Mariano (not nested): Q3

# Placebo (decisions.md: "Placebo"): permute within firm among news weeks, inside each period
PLACEBO_PERIODS = [(2010, 2018), (2019, 2023)]
N_PLACEBO = 20

# Look-ahead canary (CLAUDE.md: "Automatic and required checks")
CANARY_CUTOFFS = ['2020-06-01', '2022-03-07']
CANARY_N_FIRMS = 60

SPEC = {
    'seed': SEED, 'sample_first': SAMPLE_FIRST, 'sample_last': SAMPLE_LAST,
    'test_years': TEST_YEARS, 'val_years': VAL_YEARS, 'text_fit_years': TEXT_FIT_YEARS,
    'r1_cols': R1_COLS, 'r2_cols': R2_COLS, 'c_grid': C_GRID, 'rungs': RUNGS,
    'r0_min_weeks': R0_MIN_WEEKS, 'dm_pairs': DM_PAIRS,
    'placebo_periods': PLACEBO_PERIODS, 'n_placebo': N_PLACEBO,
    'canary_cutoffs': CANARY_CUTOFFS, 'canary_n_firms': CANARY_N_FIRMS,
}
