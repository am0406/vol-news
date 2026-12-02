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
HAR_COLS = ['rv_w', 'rv_m', 'rv_y']                  # HAR (Corsi 2009): daily, weekly, monthly -> here week, month, year

# GARCH(1,1) benchmark (vn.garch; Section C, 2026-11-25): zero mean, normal errors, fit on percent returns
# through Dec 31 of Y-1 for rows in year Y; at least min_obs returns, else the median of the pool;
# recursion started at the mean squared return of the first backcast_n returns (arch's backcast length).
GARCH = {'min_obs': 500, 'scale': 100.0, 'backcast_n': 75}
# Diebold-Mariano pairs for the benchmark rows (non-nested; HAR is nested in R1: descriptive)
BENCH_DM_PAIRS = [('R1', 'GARCH'), ('R1', 'GARCHcal'), ('R1', 'HAR')]

# Ridge penalty grid (decisions.md: "Ridge penalty grid"): alpha = c * mean(diag(X'X)),
# c = 10**k for k = log10_lo..log10_hi; one widening of widen_decades at an edge.
C_GRID = {'log10_lo': -4, 'log10_hi': 4, 'widen_decades': 2}

# Text blocks R3, R4 (decisions.md "Text blocks"; cleaning: Section C, 2026-11-24). Vocabulary and idf
# are fit on the TEXT_FIT_YEARS news firm-weeks only.
TFIDF = {'min_df': 20, 'max_df': 0.5, 'max_features': 30_000}
LM_FILE = 'Loughran-McDonald_MasterDictionary_1993-2025.csv'   # data/raw/, SRAF; downloaded 2026-11-24,
# sha256 e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d

# Elastic net for R4 as robustness (decisions.md "Estimation"): alpha in logspace(-5, 1), l1_ratio in
# {0.1, 0.5, 0.9}; a fixed grid (no widening; an edge choice is flagged). scikit-learn's ElasticNet
# penalizes the MEAN squared error: (1 / 2n) ||r - Xb||^2 + alpha * l1 ||b||_1 + alpha (1 - l1) / 2 ||b||^2.
ENET = {'alphas': [10.0 ** k for k in range(-5, 2)], 'l1_ratios': [0.1, 0.5, 0.9]}

# Neural network R10 / R10b (decisions.md "Tier 3 neural network", promoted to Tier 2 in Section C on
# 2026-11-24): scikit-learn MLPRegressor (adam, relu) on y, a 5-seed ensemble, hidden layers and L2
# penalty chosen by validation MSE of the ensemble mean, a FIXED number of passes over the training
# rows (no early stopping), no refit. Inputs standardized on the train rows (blocks: news rows only).
MLP = {'hidden': [(64, 32), (128, 64, 32)], 'alphas': [1e-4, 1e-3, 1e-2], 'passes': 20, 'n_seeds': 5,
       'batch_size': 512, 'learning_rate_init': 1e-3,
       'widen_decades': 2}   # edge rule as for the ridge grid: widen 2 decades once (Section C, 2026-11-24)

# Rungs. base = OLS columns (never penalized); block = text block fit to the base residuals;
# scale = standardize the block on the news rows of the fit window (dense blocks) or not (tf-idf).
RUNGS = {
    'R1':  {'base': R1_COLS, 'block': None},
    'R2':  {'base': R2_COLS, 'block': None},
    'R3':  {'base': R2_COLS, 'block': 'lm', 'scale': True},
    'R4':  {'base': R2_COLS, 'block': 'tfidf', 'scale': False},
    'R4en': {'base': R2_COLS, 'block': 'tfidf', 'scale': False, 'model': 'enet'},   # robustness (spec 6)
    # R8 without the LLM (Section C, 2026-11-24): R3 + R4 + R6 stacked, each block rescaled to the same
    # average squared column size on the train rows, one c (walk.design). The LLM version comes later or
    # falls back per the frozen "API fallback" rule.
    'R8noLLM': {'base': R2_COLS, 'block': ('lm', 'tfidf', 'emb'), 'scale': {'lm': True, 'tfidf': False, 'emb': True}},
    'R10b': {'base': R2_COLS, 'block': None, 'model': 'mlp'},                 # network control (spec 15)
    'R10':  {'base': R2_COLS, 'block': 'emb', 'scale': True, 'model': 'mlp'},  # + embeddings (spec 14)
    'R6':  {'base': R2_COLS, 'block': 'emb', 'scale': True},
    'R7':  {'base': R2_COLS, 'block': 'llm_m', 'scale': True},
    'R7u': {'base': R2_COLS, 'block': 'llm_u', 'scale': True},
    # With the LLM (2026-11-24 overnight rules, step 4): R8 = R3 + R4 + R6 + R7 stacked as R8noLLM; R10llm =
    # the R10 network on R2 + the embedding and LLM blocks (decisions.md "Tier 3 neural network": "plus the
    # embedding and LLM blocks"); R10 (embeddings only) stays as run.
    'R8':  {'base': R2_COLS, 'block': ('lm', 'tfidf', 'emb', 'llm_m'),
            'scale': {'lm': True, 'tfidf': False, 'emb': True, 'llm_m': True}},
    'R10llm': {'base': R2_COLS, 'block': ('emb', 'llm_m'), 'scale': {'emb': True, 'llm_m': True}, 'model': 'mlp'},
    # Established volatility benchmarks (TA request, Section C 2026-11-25; reported in results/p8_*, the
    # headline specifications unchanged). HAR (Corsi 2009); GARCH calibrated = OLS of y on the GARCH(1,1)
    # forecast (vn.garch); R2g = R2 + the GARCH forecast; R4g / R7g = R4 / R7 on that base.
    'HAR': {'base': HAR_COLS, 'block': None},
    'GARCHcal': {'base': ['garch'], 'block': None},
    'R2g': {'base': R2_COLS + ['garch'], 'block': None},
    'R4g': {'base': R2_COLS + ['garch'], 'block': 'tfidf', 'scale': False},
    'R7g': {'base': R2_COLS + ['garch'], 'block': 'llm_m', 'scale': True},
    # R8 (R3 + R4 + R6 + R7; R3 + R4 + R6 under the API fallback) and the Tier 3 rungs (R5, R9) are
    # added in Phases 5-6; R10 / R10b after Phase 4.
}

# Evaluation (decisions.md: "Benchmark R0 and metrics", "Significance")
R0_MIN_WEEKS = 26                    # firm's own expanding mean once it has 26 earlier weeks of y
DM_PAIRS = [('R4', 'R7')]            # Diebold-Mariano (not nested): Q3

# Placebo (decisions.md: "Placebo"): permute within firm among news weeks, inside each period
PLACEBO_PERIODS = [(2010, 2018), (2019, 2023)]
N_PLACEBO = 20

# Pre-specified subsamples (decisions.md "Pre-specified subsamples"): the calendar-year ones
SUBSAMPLE_YEARS = {'excluding 2020': {'exclude': [2020]}, '2020': {'only': [2020]}, '2022': {'only': [2022]}}

# Shock weeks (EXPLORATORY, post hoc; decisions.md Section C, 2026-11-24): known at W, ranked within
# week W's panel firms. (a) ret_w in the bottom 5%; (b) abs(ret_w) in the top 5%. No other thresholds.
SHOCK_WEEKS = {'(a) ret_w bottom 5%': {'col': 'ret_w', 'abs': False, 'side': 'bottom', 'share': 0.05},
               '(b) abs(ret_w) top 5%': {'col': 'ret_w', 'abs': True, 'side': 'top', 'share': 0.05}}

# EXPLORATORY, post hoc, after the results freeze (decisions.md Section C, 2026-12-02): the saved
# test-period forecasts on two sets of test years. (a) is the pre-specified 'excluding 2020' subsample
# above; (b) also drops 2021 and is new. No other year sets.
EXCLUDING_COVID = {'excluding 2020': [2019, 2021, 2022, 2023],
                   'excluding 2020 and 2021': [2019, 2022, 2023]}

# MiniLM cutoff check (diagnostic, student's request 2026-11-24): all-MiniLM-L6-v2 was trained around
# 2021, so R6's gain is split into test years before and after that cutoff.
MINILM_SPLIT = {'2019-2021': [2019, 2020, 2021], '2022-2023': [2022, 2023]}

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
                         'SOUTHERN', 'PROGRESSIVE', 'DISCOVERY', 'CITIZENS'],
        # Derived fused and short name forms (decisions.md Section C, 2026-11-24; vn.masking
        # derived_aliases): fused forms need 5+ letters; a single name word needs 3+ letters and, in
        # the TEXT_FIT_YEARS documents, 20+ headlines still holding it of which 50%+ are the firm's
        # own (20 = the tf-idf min_df); rarer words are kept if not in the Loughran-McDonald list.
        'derived': {'min_fused_letters': 5, 'min_word_letters': 3, 'min_headlines': 20,
                    'min_share': 0.5},
        # Company-name words the Phase 6 audit found unmasked (label, permno, word), for the
        # before / after check of the derived aliases (vn.diagnose.masking_fix_tables)
        'check_names': [('Regeneron', 76614, 'REGENERON'), ('ExxonMobil', 11850, 'EXXONMOBIL'),
                        ('Alexion', 83111, 'ALEXION'), ('Heinz', 23077, 'HEINZ'), ('Micron', 53613, 'MICRON')]}

# ---- LLM labels (notes/llm_prompt_v1.md with its 2026-11-23 and 2026-11-24 amendments; "LLM design",
# "API fallback"). No Sonnet arm: removed 2026-11-24 (decisions.md Section C). ----
LLM = {
    # Prompt v2 since 2026-11-25 (Section C; notes/llm_prompt_v2.md). The pilot sample stays in v1's folder;
    # v2 reran H0 only (pilot_runs); H1 and the probe keep their v1 answers (carried_runs); prev_version is
    # the version the v2 pilot is compared with (H0 agreement) and whose spot check the new one avoids.
    'version': 'v2', 'sample_version': 'v1', 'prev_version': 'v1', 'pilot_runs': ['pilot_H0'],
    'carried_runs': {'pilot_H1': 'v1', 'pilot_probe': 'v1'}, 'max_headlines': 40,
    'arms': {   # thinking None = send no thinking field (the model's default, adaptive)
        'H0': {'model': 'claude-haiku-5-5', 'max_tokens': 200, 'thinking': {'type': 'disabled'},
               'effort': 'low'},
        'H1': {'model': 'claude-haiku-5-5', 'max_tokens': 1024, 'thinking': None, 'effort': 'low'},
        # Recognition probe (notes/llm_probe_v1.md; Section C 2026-11-24): H1's settings, its own name
        # so its tokens never enter H0 / H1 cost projections
        'P': {'model': 'claude-haiku-5-5', 'max_tokens': 1024, 'thinking': None, 'effort': 'low'},
    },
    'probe': {'n': 200, 'arm': 'P'},
    # Batch prices, $ per million tokens (input, output): 50% of the standard rate; Haiku 5.5's rate
    # is for prompts up to 100K tokens. Thinking tokens are billed as output.
    'batch_price': {'claude-haiku-5-5': (0.05, 0.25)},
    'max_batch_requests': 100_000, 'max_batch_bytes': 200_000_000,   # API limit 256 MB; margin
    'max_queued': 200_000,
    # Cost cap (decisions.md "LLM design"): $100 over the pilot and every full run. Each batch is
    # projected before it is sent: requests x mean tokens per request of that arm in the ledger
    # (the pilot's), or before any pilot data, the prior below (output at max_tokens: an upper bound).
    'cost_cap_usd': 100.0, 'prior_input_tokens': 2_500,
    'pilot': {'n': 1000, 'n_hand': 100, 'years': (2010, 2018),
              'h1_margin_pp': 5.0, 'h0_max_bad_share': 0.01,
              # agreement with the hand labels: 95% percentile bootstrap over the hand-labelled
              # firm-weeks (Section C, 2026-11-24)
              'n_boot': 2000, 'ci_level': 0.95,
              # hand labels deferred (Section C, 2026-11-24): none needed before the pilot; H001..H<n_hand>
              # stay reserved (no AI answer for them is shown); the spot check draws spot_n others
              'n_hand_default': 0, 'spot_n': 20},
    # Full runs use H0 whatever the pilot rule says (Section C, 2026-11-24): the H1 full run's upper
    # bound ($100.41) is over the $100 cap. The pilot still reports the rule; H1 beating H0 by at
    # least h1_margin_pp points of events micro-F1 is reported as a limitation. The full R7 run
    # reuses the pilot's cached H0 answers (jobs/llm_label.py submit --reuse pilot_H0).
    'full_run_arm': 'H0', 'full_run_reuse': ['pilot_H0'],
    # Gates for the pre-approved full run (Section C, 2026-11-24, overnight rules)
    # max_full_usd raised from 35 to 38 on 2026-11-25 (Section C)
    'gate': {'max_bad_share': 0.01, 'max_full_usd': 38.0, 'min_event_types': 5, 'min_uncertainty_values': 3,
             'max_top_label_share': 0.80, 'max_probe_share': 0.50},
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
    'tfidf': TFIDF, 'lm_file': LM_FILE, 'enet': ENET, 'mlp': MLP, 'minilm_split': MINILM_SPLIT, 'subsample_years': SUBSAMPLE_YEARS, 'shock_weeks': SHOCK_WEEKS, 'excluding_covid': EXCLUDING_COVID,
    'r0_min_weeks': R0_MIN_WEEKS, 'dm_pairs': DM_PAIRS,
    'placebo_periods': PLACEBO_PERIODS, 'n_placebo': N_PLACEBO,
    'canary_cutoffs': CANARY_CUTOFFS, 'canary_n_firms': CANARY_N_FIRMS,
    'prices_first': PRICES_FIRST, 'share_codes': SHARE_CODES, 'target': TARGET,
    'rv_windows': RV_WINDOWS, 'turnover': TURNOVER, 'earn': EARN, 'news_filters': NEWS_FILTERS,
    'mask': MASK, 'llm': LLM, 'embed': EMBED, 'link_window': LINK_WINDOW, 'pull': PULL,
    'garch': GARCH, 'bench_dm_pairs': BENCH_DM_PAIRS,
}
