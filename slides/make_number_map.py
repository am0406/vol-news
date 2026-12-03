"""notes/writeup_number_map.md: every number in paper/paper.tex, slides/slides.tex and slides/final.tex traced to
its source, and the rung display labels (vn.labels) next to the internal codes.
Result numbers are macros from slides/numbers.tex (slides/make_numbers.py, which reads results/*.csv);
this script lists each macro's current value, the results file and the selection that gives it, and
where it is used. Design constants written as plain text are listed with their source in decisions.md.
Rerun after make_numbers.py:

  .venv/bin/python slides/make_number_map.py
"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from vn.labels import DISPLAY
DOCS = {'paper': os.path.join(ROOT, 'paper', 'paper.tex'),
        'paper v3': os.path.join(ROOT, 'paper', 'paper_revised.tex'), 'slides': os.path.join(ROOT, 'slides', 'slides.tex'),
        'final deck': os.path.join(ROOT, 'slides', 'final.tex'),
        'presentation': os.path.join(ROOT, 'slides', 'presentation.tex')}
OUT = os.path.join(ROOT, 'notes', 'writeup_number_map.md')

POOLED = "metrics.csv, period == 'pooled'"
CW = "significance.csv, test == 'CW vs R2'"
SUB = "p6_subsamples.csv"
SHOCK = "p6_shock_weeks.csv"
SPR = "p6_shock_weeks_placebo_rank.csv"
RANK = "p4_placebo_R4_rank.csv (column value)"
FIX = "p6_masking_fix_rungs.csv"
PILOT = "p7_llm_pilot.csv (column value)"
BENCH = "p8_benchmarks.csv"
LLM = "placeholder: no LLM result yet (frozen API fallback: 'not run (no API access)')"

# macro (or prefix ending in *) -> (results file, selection)
SOURCES = {
    'NTest': (POOLED, "rung R2, n"),
    'NFirmWeeks': ("p1_panel_overview.csv", "sum of firm_weeks over 2010-2023"),
    'FirmsPerWeek': ("p1_panel_overview.csv", "sum firm_weeks / sum weeks"),
    'NHeadlinesM': ("p1_news_funnel.csv", "sum of headlines_after_dedup / 1e6"),
    'NNewsFirmWeeks': ("p7_llm_cost_estimate.csv", "max of requests (one request per firm-week with news)"),
    'NoNewsLo': ("p1_panel_overview.csv", "min of no_news_share, 2018-2021"),
    'NoNewsHi': ("p1_panel_overview.csv", "max of no_news_share, 2018-2021"),
    'NoNewsLate': ("p1_panel_overview.csv", "max of no_news_share, 2022-2023"),
    'SampleFirst': ("p1_panel_overview.csv", "first year"),
    'SampleLast': ("p1_panel_overview.csv", "last year"),
    'ROneOOS': (POOLED, "rung R1, r2_oos (3 decimals)"),
    'ROneOOSFour': (POOLED, "rung R1, r2_oos (4 decimals)"),
    'RTwoOOS': (POOLED, "rung R2, r2_oos"),
    'ROneCut': (POOLED, "rung R1, r2_oos x 100 (share of R0's squared error removed)"),
    'RTwoVsROne': ("p3_metrics.csv", "period pooled, gain_R2_vs_R1"),
    'RthreeGain': (POOLED, "rung R3, gain_vs_r2"), 'RthreeT': (CW, "rung R3, t"),
    'RfourGain': (POOLED, "rung R4, gain_vs_r2"), 'RfourT': (CW, "rung R4, t"),
    'RfourENGain': (POOLED, "rung R4en, gain_vs_r2"), 'RfourENT': (CW, "rung R4en, t"),
    'RsixGain': (POOLED, "rung R6, gain_vs_r2"), 'RsixT': (CW, "rung R6, t"),
    'ReightNoLLMGain': (POOLED, "rung R8noLLM, gain_vs_r2"), 'ReightNoLLMT': (CW, "rung R8noLLM, t"),
    'RtenGain': (POOLED, "rung R10, gain_vs_r2"), 'RtenT': (CW, "rung R10, t"),
    'RtenBGain': (POOLED, "rung R10b, gain_vs_r2"),
    'RtenBYearMin': ("metrics.csv", "rung R10b, smallest gain_vs_r2 over the test years"),
    'RtenBYearMax': ("metrics.csv", "rung R10b, largest gain_vs_r2 over the test years"),
    'RtenDM': ("p4_nn_tests.csv", "test 'DM vs R10b', t"),
    'PlaceboRankGain': (RANK, "rank_gain"), 'PlaceboRankT': (RANK, "rank_cw_t"),
    'PlaceboN': (RANK, "n_placebos"), 'PlaceboTotal': (RANK, "n_placebos + 1"),
    'PlaceboMean': (RANK, "placebo_gain_mean"), 'PlaceboMax': (RANK, "placebo_gain_max"),
    'PlaceboCWTMax': (RANK, "placebo_cw_t_max"),
    'RfourGainPre': (FIX, "rung R4, gain_vs_r2_before"), 'RfourTPre': (FIX, "rung R4, cw_t_before"),
    'RfourENGainPre': (FIX, "rung R4en, gain_vs_r2_before"), 'RsixGainPre': (FIX, "rung R6, gain_vs_r2_before"),
    'RtenGainPre': (FIX, "rung R10, gain_vs_r2_before"),
    'PlaceboRankGainPre': (FIX, "rung R4, placebo_rank_gain_before"),
    'PlaceboRankTPre': (FIX, "rung R4, placebo_rank_cw_t_before"),
    'LeftoverBefore': ("p6_masking_fix_leftovers.csv", "derived_rule all, before"),
    'LeftoverAfter': ("p6_masking_fix_leftovers.csv", "derived_rule all, after"),
    'RfourEarn': (SUB, "earnings weeks, R4, gain_vs_r2"), 'RfourTwentyTwenty': (SUB, "2020, R4, gain_vs_r2"),
    'RfourExTwenty': (SUB, "excluding 2020, R4, gain_vs_r2"), 'RtenBEarn': (SUB, "earnings weeks, R10b, gain_vs_r2"),
    'RfourNews': (SUB, "news weeks, R4, gain_vs_r2"), 'RfourOther': (SUB, "other weeks, R4, gain_vs_r2"),
    'RfourSmall': (SUB, "small third, R4"), 'RfourMid': (SUB, "middle third, R4"), 'RfourLarge': (SUB, "large third, R4"),
    'RtenBSubMin': (SUB, "min over subsamples of R10b's gain_vs_r2"),
    'ShockNA': (SHOCK, "(a) ret_w bottom 5%, R4, n"), 'ShockNB': (SHOCK, "(b) abs(ret_w) top 5%, R4, n"),
    'RfourShockA': (SHOCK, "(a), R4, gain_vs_r2"), 'RfourShockB': (SHOCK, "(b), R4, gain_vs_r2"),
    'RfourShockTA': (SHOCK, "(a), R4, cw_t"), 'RfourShockTB': (SHOCK, "(b), R4, cw_t"),
    'RsixShockA': (SHOCK, "(a), R6, gain_vs_r2"), 'RsixShockB': (SHOCK, "(b), R6, gain_vs_r2"),
    'RtenBShockA': (SHOCK, "(a), R10b, gain_vs_r2"), 'RtenBShockB': (SHOCK, "(b), R10b, gain_vs_r2"),
    'ShockMDGLoA': (SHOCK, "(a), R4, min of the min_gain_80 power columns"),
    'ShockMDGHiA': (SHOCK, "(a), R4, max of the min_gain_80 power columns"),
    'ShockMDGLoB': (SHOCK, "(b), R4, min of the min_gain_80 power columns"),
    'ShockMDGHiB': (SHOCK, "(b), R4, max of the min_gain_80 power columns"),
    'ShockPlaceboRankGainA': (SPR, "(a), rank_gain"), 'ShockPlaceboRankTA': (SPR, "(a), rank_cw_t"),
    'ShockPlaceboRankGainB': (SPR, "(b), rank_gain"), 'ShockPlaceboRankTB': (SPR, "(b), rank_cw_t"),
    'ShockPlaceboMaxA': (SPR, "(a), placebo_gain_max"), 'ShockPlaceboMaxB': (SPR, "(b), placebo_gain_max"),
    'ShockPlaceboMeanA': (SPR, "(a), placebo_gain_mean"), 'ShockPlaceboMeanB': (SPR, "(b), placebo_gain_mean"),
    'ShockPlaceboMaxTB': (SPR, "(b), placebo_cw_t_max"),
    'MDGIndep': ("p3_power_mdg.csv", "max of min_gain_power_80 where rho_s == 0 and phi_s == 0"),
    'MDGCommonLo': ("p3_power_mdg.csv", "min of min_gain_power_80 where rho_s > 0"),
    'MDGCommonHi': ("p3_power_mdg.csv", "max of min_gain_power_80 where rho_s > 0"),
    'NegSlopeEarly': ("p6_negative_return_slope.csv", "rung R2, mean of negative_return_slope over test years 2019-2022"),
    'NegSlopeLast': ("p6_negative_return_slope.csv", "rung R2, test year 2023"),
    'NTestYears': ("tuning_log.csv", "distinct test_year of rung R4"),
    'EnetEdges': ("tuning_log.csv", "rung R4en, rows with at_grid_edge != 'no'"),
    'RsixTopEdge': ("tuning_log.csv", "rung R6, rows with at_grid_edge == 'top' (maximum shrinkage)"),
    'DelistWeeks': ("p1_price_checks.csv", "sum of last_trading_week"),
    'MarkerMU': ("p6_marker_shares.csv (jobs/marker_shares.py)", "marker MU, own_share"),
    'MarkerWM': ("p6_marker_shares.csv (jobs/marker_shares.py)", "marker WM, own_share"),
    'MarkerHJ': ("p6_marker_shares.csv (jobs/marker_shares.py)", "marker HJ, own_share"),
    'ScorecardRows': ("metrics.csv + significance.csv", "pooled r2_oos and gain_vs_r2 per rung; CW vs R2 t ('--' when not nested)"),
    'ByYearRows': ("metrics.csv", "R2's r2_oos by period, then gain_vs_r2 by rung and period"),
    'SubsampleRows': (SUB, "n, R4 gain_vs_r2 and cw_t, R6 / R8noLLM / R10b gain_vs_r2, per subsample"),
    # recognition probe (v1 pilot; it stands under prompt v2, Section C 2026-11-25)
    'ProbeN': (PILOT, "probe_n"), 'ProbeShare': (PILOT, "probe_share_correct"),
    'ProbeUnknown': (PILOT, "probe_share_unknown"), 'ProbeWrong': (PILOT, "probe_share_wrong"),
    # LLM rungs (prompt v2, H0, names hidden; vol.ipynb 6.5)
    'RsevenGain': (POOLED, "rung R7, gain_vs_r2"), 'RsevenT': (CW, "rung R7, t"),
    'RsevenP': (CW, "rung R7, p"), 'RsevenOOS': (POOLED, "rung R7, r2_oos"),
    'RsevenVsRfourDM': ("significance.csv, test == 'DM vs R4'", "rung R7, t"),
    'ReightGain': (POOLED, "rung R8, gain_vs_r2"), 'ReightT': (CW, "rung R8, t"),
    'RtenLLMGain': (POOLED, "rung R10llm, gain_vs_r2"),
    'RtenLLMVsRtenBDM': ("p7_llm_tests.csv", "test 'DM vs R10b', rung R10llm, t"),
    'RtenLLMVsRtenDM': ("p7_llm_tests.csv", "test 'DM vs R10', rung R10llm, t"),
    'RsevenPlaceboRank': ("p7_placebo_R7_rank.csv (column value)", "rank_gain"),
    'RsevenPlaceboRankT': ("p7_placebo_R7_rank.csv (column value)", "rank_cw_t"),
    'RsevenMaxShrink': ("tuning_log.csv", "rung R7, rows with max_shrinkage True"),
    'PlaceboMeanT': ("p4_placebo_R4.csv", "mean pooled cw_t over the 20 R4 placebos"),
    'PlaceboNAbove': ("p4_placebo_R4.csv", "placebos with pooled cw_t > 1.645"),
    'RtenBVsRtwoDM': ("weekly_losses.csv", "rung R10b, dm_diff_mean (e2_R2 - e2_R10b), Newey-West 4 lags, two-sided"),
    'LlmMissing': ("p7_llm_missing_m.csv (jobs/llm_block.py)", "sum of llm_missing"),
    'LlmFirmWeeks': ("p7_llm_missing_m.csv (jobs/llm_block.py)", "sum of firm_weeks"),
    'LlmSpend': ("logs/llm_cost.csv", "sum of cost_usd (every batch)"),
    'LlmFullSpend': ("logs/llm_cost.csv", "run m, version v2, sum of cost_usd"),
    'RsevenUGain': ("-", "not run (2026-11-24 rule: R7 shows no gain)"),
    'RsevenUT': ("-", "not run (2026-11-24 rule: R7 shows no gain)"),
    'RsevenUVsRsevenDM': ("-", "not run (2026-11-24 rule: R7 shows no gain)"),
    # established volatility benchmarks (TA request, Section C 2026-11-25; vol.ipynb 6.4)
    'BenchRows': (BENCH, "per rung HAR, GARCH, GARCHcal, R2g, R4g: r2_oos, gain_vs_r2, t (marked by test)"),
    'BenchN': (BENCH, "n (common evaluation sample)"),
    **{f'{n}{k}': (BENCH, f"rung {r}, {c}") for r, n in [('HAR', 'Har'), ('GARCH', 'Garch'), ('GARCHcal', 'GarchCal'),
                                                       ('R2g', 'RtwoG'), ('R4g', 'RfourG')]
       for k, c in [('OOS', 'r2_oos'), ('Gain', 'gain_vs_r2'), ('T', 't (DM vs R1, CW vs R2 or CW vs R2g: column test)')]},
    'RfourGGainVsRtwoG': (BENCH, "rung R4g, gain_vs_r2g (from p8_vs_R2g_metrics.csv)"),
    'GarchCalSlopeLo': ("p8_garch_calibration.csv", "min of the garch slope over test years"),
    'GarchCalSlopeHi': ("p8_garch_calibration.csv", "max of the garch slope over test years"),
    'GarchMedianShortMax': ("p8_garch_params.csv", "max over years of n_median_short"),
    'GarchPersistMed': ("p8_garch_params.csv", "median over years of median_alpha + median_beta"),
    # paper v3 (notes/paper_v3_instructions.md, 2026-12-02; make_numbers.paper_v3_macros)
    'SampleRows': ("p1_panel_overview.csv", "by period: firm_weeks, firm_weeks / weeks, firm-week-weighted no_news_share and headlines_mean (Table 1, dropped from paper v3 for pages)"),
    'ByYearRowsOff': ("metrics.csv + tuning_log.csv", "ByYearRows, 'off' where max_shrinkage is True for that rung and test year"),
    'SubsampleRowsShort': (SUB, "n, R4 gain_vs_r2 and cw_t, R6 and R10b gain_vs_r2, per subsample"),
    'CovidRows': ("p9_excluding_covid.csv + metrics.csv + significance.csv + p4_nn_tests.csv + p7_llm_tests.csv", "gain_vs_r2 (t) per rung and set; all-years t from the frozen tests"),
    **{f'Covid{n}Ex{k}': ("p9_excluding_covid.csv", f"set '{s}', {sel}")
       for k, s in [('A', 'excluding 2020'), ('B', 'excluding 2020 and 2021')]
       for n, sel in [('RtwoOOS', 'rung R2, r2_oos'), ('N', 'rung R2, n'), ('Rfour', 'rung R4, gain_vs_r2'),
                      ('Rsix', 'rung R6, gain_vs_r2'), ('Rseven', 'rung R7, gain_vs_r2'), ('RtenB', 'rung R10b, gain_vs_r2'),
                      ('Rten', 'rung R10, gain_vs_r2'), ('RtenLLM', 'rung R10llm, gain_vs_r2'), ('RfourT', 'rung R4, cw_vs_r2_t'),
                      ('RtenvsRtenBDM', 'rung R10, dm_vs_r10b_t'), ('RtenLLMvsRtenBDM', 'rung R10llm, dm_vs_r10b_t'),
                      ('RtenvsRtenBP', 'rung R10, dm_vs_r10b_p')]},
    'RsevenShockA': (SHOCK, "(a), R7, gain_vs_r2"), 'RsevenVsRfourShockDMA': (SHOCK, "(a), R7, dm_t (vs R4)"),
    'RtenShockA': (SHOCK, "(a), R10, gain_vs_r2"), 'RtenVsRtenBShockDMA': (SHOCK, "(a), R10, dm_t (vs R10b)"),
    'RtwoSSEShareTwenty': ("weekly_losses.csv", "rung R1 rows, sum of sse_R2 in 2020 / sum over the test years"),
    'RatioNNTfidf': (POOLED, "gain_vs_r2 of R10b / gain_vs_r2 of R4"),
    'NDistinctFirms': ("p1_distinct_firms.csv (slides/make_distinct_firms.py)", "distinct_firms"),
    'EarnEffMove': ("p1_earnings_timing.csv", "share_effective_week_differs x 100"),
    'NoveltyHeadShare': ("p1_novelty_options.csv", "headlines, frozen rule / rule R0"),
    'NoveltyFWShare': ("p1_novelty_options.csv", "news_firm_weeks, frozen rule / rule R0"),
    'NegEffectPre': ("p6_negative_return_slope.csv", "rung R2, -0.01 x mean slope over test years 2019-2022"),
    'NegEffectPost': ("p6_negative_return_slope.csv", "rung R2, -0.01 x slope in test year 2023"),
    'RfourYrNineteen': ("metrics.csv", "rung R4, period 2019, gain_vs_r2"),
    'RtenBYrNineteen': ("metrics.csv", "rung R10b, period 2019, gain_vs_r2"),
    'RtenBYrTwenty': ("metrics.csv", "rung R10b, period 2020, gain_vs_r2"),
    'RTwoOOSTwenty': ("metrics.csv", "rung R2, period 2020, r2_oos"),
    'RTwoOOSCalmLo': ("metrics.csv", "rung R2, min r2_oos over 2019, 2021, 2023"),
    'RTwoOOSCalmHi': ("metrics.csv", "rung R2, max r2_oos over 2019, 2021, 2023"),
    'RtenBNoNews': (SUB, "no-news weeks, R10b, gain_vs_r2"),
    'RfourEarnT': (SUB, "earnings weeks, R4, cw_t"),
    'RthreeMaxShrink': ("tuning_log.csv", "rung R3, rows with max_shrinkage True"),
}
LLM_MACROS = []

# Plain-text numbers in the paper and slides that are design constants, not results.
CONSTANTS = [
    ('2010-2023 sample; 2019-2023 test years; train through Y-3, validate Y-2..Y-1', 'decisions.md B "Sample and test window", "Tuning and refits"; config.py SAMPLE_FIRST/LAST, TEST_YEARS'),
    ('S&P 500; one permno per permco', 'decisions.md B "Universe"'),
    ('Monday 00:00 New York time; news in [W - 7 days, W)', 'decisions.md B "Week and timing"'),
    ('at least three (3) returns in W; at most five returns', 'decisions.md B "Target"'),
    ('relevance >= 90; 40-headline LLM cap', 'decisions.md B "News filters"'),
    ('5, 21, 252 trading days; Fama-French 12 industries', 'decisions.md B "Benchmark (R1)"'),
    ('R0: pooled until 26 weeks', 'decisions.md B "Benchmark R0 and metrics"; config.py R0_MIN_WEEKS'),
    ('tf-idf fit on 2010-2018; tf = 1 + log c, idf = log N / (1 + df)', 'decisions.md B "Text blocks"; Section C 2026-11-24 (R4 cleaning); config.py TEXT_FIT_YEARS'),
    ('c in 10^-4 .. 10^4, widened once by two decades', 'decisions.md B "Ridge penalty grid"; config.py C_GRID'),
    ('Newey-West 4 lags; one-sided Clark-West', 'decisions.md B "Significance"'),
    ('20 placebos (also \\PlaceboN), within 2010-2018 and 2019-2023', 'decisions.md B "Placebo"'),
    ('power: 80%, one-sided 5%, calibrated on 2017-2018 validation errors; a quarter common (rho_s 0.25)', 'decisions.md C 2026-11-24 (power check); p3_power_mdg.csv rho_s'),
    ('canary cutoffs 2020-06-01 and 2022-03-07; 60-firm subsample; max change 0', 'CLAUDE.md checks; config.py CANARY_CUTOFFS; the result "max change = 0" is the canary output in vol.ipynb section 3 and data/interim/nn/canary.txt'),
    ('5-seed MLP ensemble', 'decisions.md C 2026-11-24 (R10 / R10b); config.py MLP'),
    ('shock weeks: bottom 5% / top 5% of the week', 'decisions.md C 2026-11-24 (exploratory shock weeks); config.py SHOCK_WEEKS'),
    ('LLM: 13 event types, 200-firm-week probe, $100 cap, claude-haiku-5-5', 'notes/llm_prompt_v1.md; notes/llm_probe_v1.md; decisions.md B "LLM design"'),
    ('2019-2022 fits vs 2023 fit (MiniLM, leverage slope)', 'test years, config.py TEST_YEARS; MiniLM: p5_minilm_cutoff.csv'),
    ('paper v3: 1% weekly loss (illustration of the slope); 9.6cm (table column width); Haiku 5.5 (model version); 0.56 (figure width)', 'not results'),
    ('paper v3: 1,000 pilot firm-weeks, 100 reserved pilot firm-weeks, 40 headlines, 13 event types, scales 0-4, -2..+2, 0-2', 'decisions.md B "LLM design"; notes/llm_prompt_v2.md'),
    ('slides: 20-minute talk, 11 slides (slides.tex); 23 + 5 appendix (final.tex, not used); 24 + 6 appendix (presentation.tex)', 'presentation format (not a result)'),
    ('final deck: 18 LLM features (13 event dummies, uncertainty, tone, abs(tone), material, pending)', 'notes/llm_prompt_v2.md "Features"'),
    ('final deck: LLM pilot on 1,000 firm-weeks from 2010-2018, two settings (H0, H1)', 'decisions.md B "LLM design"; p7_llm_pilot.csv h0_n, h1_n'),
    ('final deck: up to 30,000 tf-idf terms', 'decisions.md B "Text blocks"; config.py TFIDF max_features'),
    ('final deck: 384 embedding coordinates (all-MiniLM-L6-v2 output size)', 'model card of config.py EMBED model'),
    ('final deck: about $1,700 for a full run on a larger model (Sonnet; an estimate, never run)', 'decisions.md C 2026-11-24 (Sonnet removed); notes/llm_prompt_v1.md amendment 3'),
    ('final deck: LLM trained on text through mid-2026; CRSP daily ends 2024', 'model documentation (student); decisions.md B "Known limitations"'),
    ('final deck: worked target example (five made-up daily returns)', 'illustration, labelled as such (not data)'),
    ('final deck: volatility spike-and-fade sketch', 'illustration, labelled as such (not data)'),
    ('citation years and pages (1986, 2009, 2017, 2020, 2024, 2026; 31(3) 307-327; 7(2) 174-196; 33(5) 2223-2273; 123(1) 137-162; 272-280)', 'paper reference list'),
    ('GARCH: 500 returns, Dec 31 of Y-1, h-step over the trading days of W', 'decisions.md C 2026-11-25 (benchmarks); config.py GARCH'),
]


def macro_values():
    text = open(os.path.join(ROOT, 'slides', 'numbers.tex')).read()
    return {m.group(1): m.group(2) for m in re.finditer(r'\\newcommand\{\\(\w+)\}\{(.*?)\}\n(?=\\newcommand|$)', text + '\n', re.S)}


def used_in(macro, texts):
    return ', '.join(k for k, t in texts.items() if re.search(r'\\' + macro + r'(?![A-Za-z])', t)) or 'unused'


def source(macro):
    base = macro[:-3] if macro[-3:] in ('Ord', 'Abs') and macro[:-3] in SOURCES else macro
    if macro in LLM_MACROS:
        return 'results/ (LLM)', LLM
    if base not in SOURCES:
        raise KeyError(f'no source listed for \\{macro}: add it to SOURCES')
    f, sel = SOURCES[base]
    note = {'Ord': ' (as an ordinal)', 'Abs': ' (unsigned, for prose)'}.get(macro[-3:], '') if base != macro else ''
    return 'results/' + f, sel + note


def main():
    vals = macro_values()
    texts = {k: open(p).read() for k, p in DOCS.items()}
    lines = ['# Number map: every number in the paper and the slides, traced to its source',
             '', 'Generated by slides/make_number_map.py (rerun after slides/make_numbers.py). Result numbers in',
             'paper/paper.tex and slides/slides.tex appear only as macros from slides/numbers.tex, which',
             'slides/make_numbers.py builds from results/*.csv (aggregates only). Each row: macro, current value,',
             'results file, selection, where it is used. Gains are shares of R2\'s mean squared error (x 100 for %).',
             '', '## Rung labels', '',
             'The paper and the slides show display labels (src/vn/labels.py, 2026-12-01, group critique) so the ladder',
             'has no gaps; results/*.csv, config.py and macro names keep the internal codes. Relabelling of .tex files',
             'goes through placeholders (vn.labels.relabel, slides/relabel_tex.py), so a label is never renumbered twice.',
             '', '| Internal code | Shown as |', '|---|---|']
    lines += [f'| {k} | {v} |' for k, v in DISPLAY.items()]
    lines += ['', '## Result macros', '', '| Macro | Value | Source | Selection | Used in |', '|---|---|---|---|---|']
    for m, v in vals.items():
        f, sel = source(m)
        shown = 'table rows (see source)' if m.endswith('Rows') else v.replace('|', '\\|').replace('$-$', '-').replace('\\%', '%')
        lines.append(f'| `\\{m}` | {shown} | {f} | {sel} | {used_in(m, texts)} |')
    lines += ['', '## Design constants written as text (not results)', '', '| Number(s) | Source |', '|---|---|']
    lines += [f'| {a} | {b} |' for a, b in CONSTANTS]
    lines += ['', '## Notes',
              '- No result number is typed into the paper or the slides; a check: every digit outside a macro in',
              '  either .tex file is a design constant above, a section or figure label, or a citation.',
              '- The no-news share for 2018-2021 is 12-16% by calendar year (p1_panel_overview.csv: 2018 15.3%,',
              '  2019 15.8%, 2020 15.8%, 2021 12.4%); decisions.md\'s earlier "13-14%" was a transcription slip,',
              '  corrected in Section C on 2026-11-24. The paper uses the CSV values (\\NoNewsLo, \\NoNewsHi).',
              '- p6_marker_shares.csv was added for the write-up (jobs/marker_shares.py): the MU / WM / HJ shares had',
              '  been computed ad hoc in Phase 6 and were in no results file. Same measure (vn.diagnose.name_leftovers),',
              '  same values as notes/phase6_summary.md.']
    with open(OUT, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f'{OUT}: {len(vals)} macros')


if __name__ == '__main__':
    main()
