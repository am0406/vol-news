"""Masking of the focal firm's names and tickers (decisions.md: "Masking" and "Masking: short tickers
and common-word names").

make_aliases builds one alias table (permno, alias, rule, valid_from) from CRSP comnam and RavenPack
entity_name (with and without legal suffixes) and CRSP tickers, plus optional manual extras. In the
real pipeline it is built once by jobs/build_data.py and saved as data/interim/aliases.csv (a static
frame for the canary).
Point in time: an alias is used for a week-W document only if valid_from < W (CRSP: the name record's
namedt; RavenPack: the first headline carrying that entity_name; extras: always). A name or ticker
the firm takes on LATER must not be masked earlier: masking "(DD)" in a 2015 Dow headline would tell
the model that Dow later became DuPont de Nemours. Past names stay valid (they were known).

Rules (the rule name is logged each time it fires):
  name            full name, case-insensitive, whole word ("Acme Widgets Inc." / "ACME WIDGETS INC")
  name_stripped   name without legal suffixes, case-insensitive ("Acme Widgets")
  name_capital    stripped name that is a common word: first letter must be a capital ("Target")
  ticker          ticker of 3+ letters, not a common word: case-sensitive, whole word, optional $
  ticker_dollar   short or common-word ticker: only as $T, (T), or NYSE: T / NASDAQ: T
  extra           manual alias from aliases.csv (with its own valid_from), case-insensitive
Derived rules (decisions.md Section C, 2026-11-24; derived_aliases, saved as
data/interim/aliases_derived.csv by jobs/build_features.py):
  name_fused      each leading run of 2+ words of a multi-word stripped name, written fused or
                  hyphenated, case-insensitive ("ExxonMobil", "Wal-Mart", "Bristol-Myers")
  name_short      one word of a multi-word stripped name, capitalized first letter ("Micron"), kept
                  only if it is the firm's own word in the TEXT_FIT_YEARS documents (see short_rows)
Only the focal firm's aliases are applied to its documents, so other firms' names stay.
"""
import re
from collections import Counter
import pandas as pd

FIRM = '[FIRM]'
LEGAL_SUFFIXES = {'INC', 'INCORPORATED', 'CORP', 'CORPORATION', 'CO', 'COMPANY', 'LTD', 'LIMITED',
                  'PLC', 'HOLDINGS', 'HOLDING', 'GROUP', 'LP', 'LLC', 'NV', 'SA', 'AG', 'THE', 'CL',
                  'NEW', 'DEL'}   # CL (share class), NEW, DEL (Delaware) appear in CRSP comnam
EXCHANGES = r'(?:NYSE|NASDAQ|Nasdaq|AMEX|NYSE American)'


def strip_suffixes(name):
    """Name without leading 'The' and trailing legal suffixes, '&' or punctuation."""
    words = re.sub(r'[.,]', ' ', name).split()
    while words and words[0].upper() == 'THE':
        words = words[1:]
    while words and (words[-1].upper() in LEGAL_SUFFIXES or words[-1] == '&'):
        words = words[:-1]
    return ' '.join(words)


def name_rows(permno, name, common):
    """Alias rows for one firm name: the full name and its stripped form (rule by common-word list)."""
    rows = [(permno, name.strip(), 'name')]
    stripped = strip_suffixes(name)
    if len(stripped) >= 2 and stripped.upper() != name.strip().upper().rstrip('.'):
        single_common = ' ' not in stripped and stripped.upper() in common
        rows.append((permno, stripped, 'name_capital' if single_common else 'name_stripped'))
    return rows


def first_seen(info, news):
    """(permno, name, valid_from): CRSP comnam from its namedt; RavenPack entity_name from its first
    headline (New York wall-clock time, tz removed so it compares with Monday week starts)."""
    crsp = info[['permno', 'comnam', 'namedt']].set_axis(['permno', 'name', 'valid_from'], axis=1)
    local = news['ts'].dt.tz_convert('America/New_York').dt.tz_localize(None)
    rp = news[['permno', 'entity_name']].assign(valid_from=local).set_axis(['permno', 'name', 'valid_from'], axis=1)
    rp = rp.dropna().groupby(['permno', 'name'], as_index=False)['valid_from'].min()
    return pd.concat([crsp, rp], ignore_index=True).dropna(subset=['name'])


def make_aliases(info, news, spec, extra=None):
    """Alias table (permno, alias, rule, valid_from) from CRSP names history, RavenPack entity names
    and tickers. Duplicates (same firm, alias ignoring case, rule) keep the earliest valid_from."""
    common, short = set(spec['mask']['common_words']), spec['mask']['short_ticker_len']
    rows = []
    for permno, name, since in first_seen(info, news).itertuples(index=False):
        rows += [r + (since,) for r in name_rows(permno, name, common)]
    for permno, tic, since in info[['permno', 'ticker', 'namedt']].dropna().itertuples(index=False):
        tic = str(tic).upper()
        rule = 'ticker_dollar' if len(tic) <= short or tic in common else 'ticker'
        rows.append((permno, tic, rule, since))
    if extra is not None:                    # manual extras must say from when they are valid
        if 'valid_from' not in extra.columns or extra['valid_from'].isna().any():
            raise ValueError('extra aliases need a valid_from date (the first day the name was used)')
        rows += [tuple(r) for r in extra[['permno', 'alias']].assign(rule='extra', valid_from=extra['valid_from'])
                 .itertuples(index=False)]
    out = pd.DataFrame(rows, columns=['permno', 'alias', 'rule', 'valid_from'])
    out = out.assign(u=out['alias'].str.upper()).sort_values('valid_from', kind='stable')
    out = out.drop_duplicates(['permno', 'u', 'rule']).drop(columns='u')
    return out.sort_values(['permno', 'valid_from', 'rule', 'alias'], kind='stable').reset_index(drop=True)


def alias_regex(alias, rule):
    """Regex source for one alias under its rule (whole word; possessive 's left in place)."""
    a = r'\s+'.join(re.escape(w) for w in alias.split())
    if rule in ('name', 'name_stripped', 'extra'):
        return rf'(?i:(?<!\w){a}(?!\w))'
    if rule in ('name_capital', 'name_short'):
        return rf'(?<!\w){re.escape(alias[0].upper())}(?i:{a[1:] if len(a) > 1 else ""})(?!\w)'
    if rule == 'name_fused':                       # "Wal Mart" -> WalMart, Wal-Mart, walmart
        return rf'(?i:(?<!\w){"-?".join(re.escape(w) for w in alias.split())}(?!\w))'
    if rule == 'ticker':
        return rf'(?<![\w$]){re.escape("$")}?{a}(?!\w)'
    if rule == 'ticker_dollar':
        return rf'(?:\${a}(?!\w)|(?<=\(){a}(?=\))|{EXCHANGES}\s*:\s*{a}(?!\w))'   # "(IT)" keeps ()
    raise ValueError(f'unknown alias rule {rule!r}')


def compile_firm(aliases):
    """One compiled pattern for a firm's aliases (longest first) and the rule of each named group."""
    a = aliases.assign(n=aliases['alias'].str.len()).sort_values('n', ascending=False)
    rules = list(a['rule'])
    parts = [f'(?P<g{i}>{alias_regex(al, r)})' for i, (al, r) in enumerate(zip(a['alias'], rules))]
    return re.compile('|'.join(parts)), rules


def mask(text, compiled, counts=None):
    """Replace every alias match with [FIRM]; add one to counts[rule] for each match."""
    pattern, rules = compiled
    out, last = [], 0
    for m in pattern.finditer(text):
        out += [text[last:m.start()], FIRM]
        last = m.end()
        if counts is not None:
            counts[rules[int(m.lastgroup[1:])]] += 1          # group g<i> -> rule of alias i
    return ''.join(out) + text[last:]


def mask_headlines(news, aliases):
    """Masked copy of news['headline'] (aligned to news.index) and the firing count of each rule.
    news needs permno, week_start, headline. A week-W headline uses only aliases with valid_from < W:
    with a firm's aliases sorted by valid_from, that is the first k of them (k found by searchsorted),
    so one pattern is compiled per firm and k."""
    counts, out = Counter(), pd.Series(news['headline'].to_numpy(), index=news.index, dtype=object)
    by_firm = {p: a.sort_values('valid_from', kind='stable') for p, a in aliases.groupby('permno')}
    for permno, rows in news.groupby('permno'):
        if permno not in by_firm:
            continue
        firm = by_firm[permno]
        k = firm['valid_from'].searchsorted(rows['week_start'], side='left')   # aliases dated < W
        for n_valid, part in rows.groupby(k):
            if n_valid == 0:
                continue
            compiled = compile_firm(firm.iloc[:n_valid])
            out.loc[part.index] = [mask(h, compiled, counts) for h in part['headline']]
    return out, counts


# ---- derived aliases: fused and short name forms (decisions.md Section C, 2026-11-24) ---------------
# The Phase 6 audit found focal-firm names that the rules above miss: fused forms ("ExxonMobil" for
# Exxon Mobil), hyphenated forms ("Wal-Mart") and one word of a longer name ("Micron" for Micron
# Technology, "Regeneron"). Point in time: a derived alias keeps the valid_from of the name it comes
# from. The keep/drop choice for single words uses only the TEXT_FIT_YEARS documents (2010-2018), the
# window the tf-idf vocabulary is fit on, so no test-year text decides what gets masked.
DERIVED_RULES = ('name_fused', 'name_short')
CAP_WORD_RE = re.compile(r'(?<![\w$])[A-Z][A-Za-z]*(?!\w)')   # capitalized words, as name_short matches


def name_words(aliases):
    """[(permno, valid_from, WORDS)] for every name / name_stripped alias whose stripped form has 2+
    words of letters ("Amazon.com Inc." -> AMAZON, COM; "Coca-Cola Co." -> COCA, COLA)."""
    a = aliases[aliases['rule'].isin(['name', 'name_stripped'])]
    rows = []
    for permno, alias, since in a[['permno', 'alias', 'valid_from']].itertuples(index=False):
        words = [w.upper() for w in re.findall(r'[A-Za-z]+', strip_suffixes(alias))]
        if len(words) >= 2:
            rows.append((permno, since, words))
    return rows


def fused_rows(words_rows, min_letters, lm_words):
    """name_fused rows: each leading run of 2+ words (at least min_letters letters in all), stored with
    spaces; alias_regex joins the words with an optional hyphen. A fused form that is itself a
    Loughran-McDonald word is dropped ("Health Care" -> healthcare is an ordinary word)."""
    out = []
    for permno, since, words in words_rows:
        for k in range(2, len(words) + 1):
            fused = ''.join(words[:k])
            if len(fused) >= min_letters and fused not in lm_words:
                out.append((permno, ' '.join(words[:k]), 'name_fused', since))
    return out


def leftover_counts(docs, words):
    """Headlines of docs (headline_masked) that still contain each capitalized word of `words`: total
    per word and per (permno, word). A headline counts once per word."""
    total, own = Counter(), Counter()
    for permno, text in zip(docs['permno'], docs['headline_masked']):
        hits = {w.upper() for w in CAP_WORD_RE.findall(text)} & words
        total.update(hits)
        own.update((permno, w) for w in hits)
    return total, own


def short_rows(words_rows, docs, lm_words, rule):
    """name_short rows and the candidate table. A candidate is a word (rule['min_word_letters']+ letters)
    of a firm's multi-word name. Kept if at least rule['min_headlines'] fit-window headlines still
    contain it after the base masking and at least rule['min_share'] of them are the firm's own (so
    the word marks this firm, not a common word); a word in fewer headlines is kept only if it is not
    in the Loughran-McDonald word list (e.g. names of firms that join the index after the fit years)."""
    since = {}
    for permno, valid, words in words_rows:
        for w in words:
            if len(w) >= rule['min_word_letters']:
                since[(permno, w)] = min(valid, since.get((permno, w), valid))
    total, own = leftover_counts(docs, {w for _, w in since})
    cand = pd.DataFrame([(p, w, v, own[(p, w)], total[w]) for (p, w), v in since.items()],
                        columns=['permno', 'word', 'valid_from', 'own', 'total'])
    cand['share'] = cand['own'] / cand['total'].where(cand['total'] > 0)
    cand['in_lm'] = cand['word'].isin(lm_words)
    enough = cand['total'] >= rule['min_headlines']
    cand['keep'] = (enough & (cand['share'] >= rule['min_share'])) | (~enough & ~cand['in_lm'])
    keep = cand[cand['keep']]
    rows = [(p, w, 'name_short', v) for p, w, v in keep[['permno', 'word', 'valid_from']].itertuples(index=False)]
    return rows, cand


def derived_aliases(aliases, docs, lm_words, spec, permnos):
    """(derived alias table, candidate table). aliases: the base table (make_aliases); docs: build_docs
    output masked with the base table (only its TEXT_FIT_YEARS weeks are used); lm_words: upper-case
    Loughran-McDonald words; permnos: the firms to derive aliases for (every firm with news, including
    firms that join the index after the fit years). Duplicates (firm, alias ignoring case, rule) keep
    the earliest valid_from."""
    first, last = spec['text_fit_years']
    fit = docs[docs['week_start'].dt.year.between(first, last)]
    rows = name_words(aliases[aliases['permno'].isin(set(permnos))])
    short, cand = short_rows(rows, fit, lm_words, spec['mask']['derived'])
    out = pd.DataFrame(fused_rows(rows, spec['mask']['derived']['min_fused_letters'], lm_words) + short,
                       columns=['permno', 'alias', 'rule', 'valid_from'])
    out = out.assign(u=out['alias'].str.upper()).sort_values('valid_from', kind='stable')
    out = out.drop_duplicates(['permno', 'u', 'rule']).drop(columns='u')
    print(f'derived aliases {out.shape}: {out["rule"].value_counts().to_dict()}; '
          f'{len(cand):,} single-word candidates, {int(cand["keep"].sum()):,} kept')
    return out.sort_values(['permno', 'valid_from', 'rule', 'alias'], kind='stable').reset_index(drop=True), cand


# ---- years and dates (decisions.md "Years and dates in documents") ---------------------------------
# -> [DATE]: numeric dates (11/23/20, 11/23/2020, 2020-11-23), then month-day and month-year dates
#    (Nov. 23, March 2020, Nov. 23, 2020).
# -> [YEAR]: (1) any four-digit year 1990-2039, whatever letters it touches (2019, FY2019, 1Q2020,
#    2019Q3, 2020E, fy2020), unless it is part of a dollar amount ($2019 million), a percentage
#    (2019%), a longer number (2,019 / 20195 / 2019.5) or a decade (1990s);
#    (2) a two-digit year after a period prefix, any case, optional ' / ’ / - in between (FY19,
#    Q3'19, Q3’19, 2Q20, 2H19, H1-20, Q3FY20, 1QFY20, fy’20); (3) an apostrophe year ('19, ’19;
#    not '20s); (4) the two-digit tail of a span (2019-20, 2019/20 -> [YEAR]-[YEAR]).
# Stays: relative words ("next year"), decades, numbers that are not years.
YEAR = '[YEAR]'
DATE = '[DATE]'
MONTHS = ['Jan(?:uary)?', 'Feb(?:ruary)?', 'Mar(?:ch)?', 'Apr(?:il)?', 'May', 'June?', 'July?',
          'Aug(?:ust)?', 'Sep(?:t(?:ember)?)?', 'Oct(?:ober)?', 'Nov(?:ember)?', 'Dec(?:ember)?']
_MONTH = '(?:' + '|'.join(f'{m[0]}(?i:{m[1:]})' for m in MONTHS) + ')'     # capital first letter
_YEAR_NUM = r'(?:199\d|20[0-3]\d)'                     # 1990-2039 (config MASK year_range)
_YY = r'(?:9\d|[0-3]\d)'                                                   # two-digit 90-39 (1990-2039)
_UNIT = r'(?!\s*(?:%|percent|pct|points?|pts|million|mln|billion|bln|bn)\b)'   # "Mar 3 percent" stays
_PERIOD = r'(?:Q[1-4]|[1-4]Q|H[12]|[12]H)'
_PREFIX = rf'(?i:{_PERIOD}?\s?(?:FY|CY)|{_PERIOD})'                        # FY, Q3FY, 1Q FY, Q3, 2H ...
NUMERIC_DATE_RE = re.compile(rf'(?<![\d/.$])\d{{1,2}}/\d{{1,2}}/(?:{_YEAR_NUM}|{_YY})(?![\d/])'
                             rf'|(?<!\d){_YEAR_NUM}-[01]\d-[0-3]\d(?!\d)')
DATE_RE = re.compile(rf'(?<!\w){_MONTH}\.?\s+(?:\d{{1,2}}(?:st|nd|rd|th)?(?!\d)(?:,?\s+{_YEAR_NUM}(?![\d%]))?{_UNIT}'
                     rf'|{_YEAR_NUM}(?![\d%]))(?![\w%])')
YEAR_RE = re.compile(rf'(?<![\d$.,]){_YEAR_NUM}(?![\d%]|[.,]\d|s\b)')
PREFIX_YY_RE = re.compile(rf"(?<![\w$])(?P<p>{_PREFIX}['’-]?){_YY}(?![\w%]|[.,]\d)")
APOSTROPHE_YEAR_RE = re.compile(rf"(?<![\w'’])['’]{_YY}(?!\w)")
SPAN_TAIL_RE = re.compile(rf'(?<=\[YEAR\])(?P<sep>[-/]){_YY}(?![\w%]|[.,]\d)')


def mask_dates(text, counts=None):
    """Replace dates with [DATE] and years with [YEAR] (rules above); add the number of replacements
    to counts['date'] and counts['year']."""
    text, n1 = NUMERIC_DATE_RE.subn(DATE, text)
    text, n2 = DATE_RE.subn(DATE, text)
    text, n3 = YEAR_RE.subn(YEAR, text)
    text, n4 = PREFIX_YY_RE.subn(lambda m: m.group('p') + YEAR, text)
    text, n5 = APOSTROPHE_YEAR_RE.subn(YEAR, text)
    text, n6 = SPAN_TAIL_RE.subn(lambda m: m.group('sep') + YEAR, text)
    if counts is not None:
        counts['date'] += n1 + n2
        counts['year'] += n3 + n4 + n5 + n6
    return text
