"""Every setting of the study, in one place, copied from notes/decisions.md Section B.

STATUS: FROZEN at the design freeze (2026-11-23, git tag `design-freeze`): every value below is copied
from the CONFIRMED Section B. Any later change is a Section C entry in decisions.md. This is the only
module allowed to hold dates (checks/audit_prep.py enforces it).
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
R1_COLS = ['rv_w', 'rv_m', 'rv_y', 'ret_w', 'ret_w_neg', 'log_mcap', 'log_turn_w', 'log_turn_m', *FF12,
           'log_vix', 'earn_next', 'earn_last']
R2_COLS = R1_COLS + ['news_rel', 'no_news']     # news_rel: log1p(n_headlines) minus the week's cross-firm mean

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
    # R8 (R3 + R4 + R6 + R7; R3 + R4 + R6 under the API fallback), the R4 elastic net and the Tier 3
    # rungs (R5, R9, R10, R10b) are added in Phases 4-6.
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

# ---- Phase 1a: link (S&P 500 members with any membership day in this window; news starts 7 days
# before the first week_start)
LINK_WINDOW = ('2009-12-28', '2023-12-31')
# ---- Phase 1b: pull windows (data checklist items 4-8)
PULL = {'crsp_daily': ('2009-01-01', '2023-12-31'), 'news': ('2009-12-28', '2023-12-31'),
        'earn': ('2009-06-01', '2024-03-31'), 'vix': ('2009-01-01', '2023-12-31'),
        'news_min_relevance': 75}            # 75 kept in the pull so the 90-vs-75 check stays possible

# ---- Panel and documents (decisions.md Section B) ----
PRICES_FIRST = '2009-01-02'          # first CRSP daily date (rv_y needs 252 trading days before W)
SHARE_CODES = (10, 11, 12, 18)       # "Universe": 12 foreign-incorporated, 18 REITs; 48 and 72 out
TARGET = {'min_days': 3, 'floor': 1e-8}               # y: at least 3 returns in W; mean 0 -> 1e-8
RV_WINDOWS = {'rv_w': (5, 3), 'rv_m': (21, 15), 'rv_y': (252, 200)}   # (trading days, min returns)
# Turnover ("Benchmark (R1)"): log of the average of vol / (shrout * 1000) over the window
TURNOVER = {'windows': {'log_turn_w': (5, 3), 'log_turn_m': (21, 15)}, 'shrout_unit': 1000}
EARN = {'lead_days': 4,             # earn_next: effective date in [W, W + 4 days]
        'after_hour': 16}           # announced at or after 16:00 Eastern -> next trading day
NEWS_FILTERS = {'min_relevance': 90, 'entity_type': 'COMP',
                'novelty': {'drop_esd_below_days': 1}}   # rule R1; missing (no event) kept
# Masking (decisions.md "Masking: short tickers and common-word names"): tickers this short or on
# this list are masked only as $TICK, (TICK) or NYSE:/NASDAQ: TICK; suffix-stripped names on the list
# only with a capitalized first letter. The list is short on purpose; extend it after the spot check.
# Years masked 1990-2039 ("Years and dates in documents"; the regex lives in vn.masking and a test
# checks that it matches this range).
MASK = {'short_ticker_len': 2, 'year_range': (1990, 2039),
        'common_words': ['A', 'ALL', 'ARE', 'BALL', 'BIG', 'CAN', 'CAT', 'COST', 'DAY', 'DISH', 'FAST',
                         'FOR', 'GAP', 'GOOD', 'HAS', 'HOT', 'IT', 'KEY', 'LIFE', 'LOW', 'MAIN', 'MAN',
                         'NEW', 'NOW', 'ON', 'ONE', 'OUT', 'PLAY', 'REAL', 'RUN', 'SEE', 'SO', 'TAP',
                         'TARGET', 'TEAM', 'TWO', 'UP', 'VISA', 'WELL', 'WIN', 'APPLE', 'ORACLE',
                         'SOUTHERN', 'PROGRESSIVE', 'DISCOVERY', 'CITIZENS']}

# ---- LLM labels (notes/llm_prompt_v1.md with its two 2026-11-23 amendments; "LLM design",
# "LLM escalation", "API fallback") ----
LLM = {
    'version': 'v1', 'max_headlines': 40,
    'arms': {   # thinking None = send no thinking field (the model's default, adaptive)
        'H0': {'model': 'claude-haiku-5-5', 'max_tokens': 200, 'thinking': {'type': 'disabled'},
               'effort': 'low'},
        'H1': {'model': 'claude-haiku-5-5', 'max_tokens': 1024, 'thinking': None, 'effort': 'low'},
        'S':  {'model': 'claude-sonnet-5-5', 'max_tokens': 4096, 'thinking': None, 'effort': None},
    },
    # Batch prices, $ per million tokens (input, output): 50% of the standard rate; Haiku 5.5's rate
    # is for prompts up to 100K tokens. Thinking tokens are billed as output.
    'batch_price': {'claude-haiku-5-5': (0.05, 0.25), 'claude-sonnet-5-5': (1.00, 5.00)},
    'max_batch_requests': 100_000, 'max_batch_bytes': 200_000_000,   # API limit 256 MB; margin
    'max_queued': 200_000,
    # Cost cap (decisions.md "LLM design"): $100 over the pilot and every full run. Each batch is
    # projected before it is sent: requests x mean tokens per request of that arm in the ledger
    # (the pilot's), or before any pilot data, the prior below (output at max_tokens: an upper bound).
    'cost_cap_usd': 100.0, 'prior_input_tokens': 2_500,
    'pilot': {'n': 1000, 'n_sonnet': 300, 'n_hand': 100, 'years': (2010, 2018),
              'h1_margin_pp': 5.0, 'h0_max_bad_share': 0.01,
              'sonnet_escalation_pp': 10.0},      # Sonnet +10 pp micro-F1 -> the student decides
    'api_fallback_deadline': '2026-11-28',        # no full run started by then -> R7, R7u not run
}

# ---- Embeddings (R6) ----
EMBED = {'model': 'sentence-transformers/all-MiniLM-L6-v2',
         'revision': '1110a243fdf4706b3f48f1d95db1a4f5529b4d41',   # downloaded 2026-11-23
         'batch_size': 256}

SPEC = {
    'seed': SEED, 'sample_first': SAMPLE_FIRST, 'sample_last': SAMPLE_LAST,
    'test_years': TEST_YEARS, 'val_years': VAL_YEARS, 'text_fit_years': TEXT_FIT_YEARS,
    'r1_cols': R1_COLS, 'r2_cols': R2_COLS, 'c_grid': C_GRID, 'rungs': RUNGS,
    'r0_min_weeks': R0_MIN_WEEKS, 'dm_pairs': DM_PAIRS,
    'placebo_periods': PLACEBO_PERIODS, 'n_placebo': N_PLACEBO,
    'canary_cutoffs': CANARY_CUTOFFS, 'canary_n_firms': CANARY_N_FIRMS,
    'prices_first': PRICES_FIRST, 'share_codes': SHARE_CODES, 'target': TARGET,
    'rv_windows': RV_WINDOWS, 'turnover': TURNOVER, 'earn': EARN, 'news_filters': NEWS_FILTERS,
    'mask': MASK, 'llm': LLM, 'embed': EMBED, 'link_window': LINK_WINDOW, 'pull': PULL,
}
