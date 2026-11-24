"""Text blocks R3 (Loughran-McDonald word shares) and R4 (tf-idf) from the masked headlines
(decisions.md "Text blocks"; cleaning: Section C, 2026-11-24, following Lecture 5's data-cleaning slide).

Cleaning, every headline (variant m, headline_masked):
  [FIRM] / [YEAR] / [DATE] become the tokens xfirmx / xyearx / xdatex (kept distinct from the words
  "firm", "year", "date"); curly apostrophes become straight; contractions are expanded ("won't" ->
  "will not", "can't" -> "can not", "n't" -> " not"); lowercase; only letters are kept (numbers and
  punctuation go); one-letter tokens are dropped.
  R4 also removes scikit-learn's English stop words EXCEPT the negations no, not, nor, never, without,
  cannot (so "not approved" survives), and stems with nltk's PorterStemmer (the three mask tokens are
  not stemmed). R3 matches unstemmed words, stop words included: the LM lists hold inflected forms.
R4 (Lecture 5's tf-idf): one document per firm-week, the week's headlines; unigrams and bigrams are
  formed within a headline (never across two headlines). Vocabulary (min_df 20, max_df 0.5, the 30,000
  most frequent terms) and document frequencies come from the 2010-2018 news firm-weeks only.
    tf = 1 + log(count),  idf = log(N / (1 + df))   (N = fit documents, df = fit documents with the term)
  scikit-learn's TfidfVectorizer instead uses idf = ln((1 + N) / (1 + df)) + 1, so it is not used.
  Rows are then L2-normalized (decisions.md "Estimation": tf-idf left unscaled, rows L2-normalized).
R3: per firm-week, the share of words (all cleaned tokens, mask tokens excluded) on the LM Negative and
  on the LM Uncertainty list (a word is on a list when its category flag is > 0; a negative flag marks
  a removed word).
"""
import re
from functools import lru_cache
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from nltk.stem import PorterStemmer

MASK_TOKENS = {'[FIRM]': ' xfirmx ', '[YEAR]': ' xyearx ', '[DATE]': ' xdatex '}
KEEP = {'xfirmx', 'xyearx', 'xdatex'}
NEGATIONS = {'no', 'not', 'nor', 'never', 'without', 'cannot'}
STOP = frozenset(ENGLISH_STOP_WORDS) - NEGATIONS
CONTRACTIONS = [(re.compile(r"\bwon't\b"), 'will not'), (re.compile(r"\bcan't\b"), 'can not'),
                (re.compile(r"n't\b"), ' not')]
WORD = re.compile(r'[a-z]+')
_PORTER = PorterStemmer()


@lru_cache(maxsize=None)
def stem(word):
    """Porter stem of one word, cached (a few hundred thousand distinct words)."""
    return word if word in KEEP else _PORTER.stem(word)


def words(text):
    """Cleaned words of one headline, before stop-word removal and stemming (used by R3 and R4)."""
    for tag, token in MASK_TOKENS.items():
        text = text.replace(tag, token)
    text = text.replace('’', "'").replace('‘', "'").lower()
    for pattern, repl in CONTRACTIONS:
        text = pattern.sub(repl, text)
    return [w for w in WORD.findall(text) if len(w) > 1]


def tfidf_tokens(text):
    """R4 tokens of one headline: cleaned words without stop words (negations kept), stemmed."""
    return tuple(stem(w) for w in words(text) if w not in STOP)


def headline_ngrams(doc):
    """Unigrams and bigrams of one firm-week document (a tuple of token tuples), within headlines."""
    out = []
    for toks in doc:
        out.extend(toks)
        out.extend(f'{a} {b}' for a, b in zip(toks, toks[1:]))
    return out


def firm_week_docs(docs, tokenize):
    """{(week_start, permno): tuple of token tuples}, sorted by key; each distinct headline cleaned once."""
    cache = {h: tokenize(h) for h in docs['headline_masked'].unique()}
    toks = docs['headline_masked'].map(cache)
    grouped = toks.groupby([docs['week_start'], docs['permno']], sort=True).agg(tuple)
    return grouped


def fit_tfidf(fit_docs, cfg):
    """Vocabulary and idf from the fit documents (a Series of firm-week documents). cfg: config TFIDF."""
    cv = CountVectorizer(analyzer=headline_ngrams, min_df=cfg['min_df'], max_df=cfg['max_df'],
                         max_features=cfg['max_features'])
    counts = cv.fit_transform(fit_docs.to_list())
    df = np.asarray((counts > 0).sum(axis=0)).ravel()
    idf = np.log(counts.shape[0] / (1.0 + df))
    return {'vectorizer': cv, 'terms': cv.get_feature_names_out(), 'idf': idf, 'n_fit_docs': counts.shape[0]}


def transform_tfidf(model, docs_series):
    """L2-normalized tf-idf rows (CSR) for a Series of firm-week documents, with the fitted vocabulary."""
    counts = model['vectorizer'].transform(docs_series.to_list()).astype(float).tocsr()
    counts.data = 1.0 + np.log(counts.data)                     # tf = 1 + log(count), count >= 1
    x = counts @ sparse.diags(model['idf'])
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return sparse.diags(1.0 / np.where(norms > 0, norms, 1.0)) @ x


def lm_lists(lm):
    """Negative and Uncertainty word sets (lowercase) from the LM Master Dictionary frame."""
    return {c: set(lm.loc[lm[c] > 0, 'Word'].str.lower()) for c in ('Negative', 'Uncertainty')}


def lm_shares(docs, lists):
    """R3 per firm-week (week_start, permno as columns): lm_neg, lm_unc = share of the week's words on
    each list (mask tokens excluded from the words)."""
    def counts(h):
        w = [x for x in words(h) if x not in KEEP]
        return len(w), sum(x in lists['Negative'] for x in w), sum(x in lists['Uncertainty'] for x in w)
    cache = {h: counts(h) for h in docs['headline_masked'].unique()}
    c = pd.DataFrame(docs['headline_masked'].map(cache).to_list(), columns=['n', 'neg', 'unc'], index=docs.index)
    g = c.groupby([docs['week_start'], docs['permno']], sort=True).sum()
    out = pd.DataFrame({'lm_neg': g['neg'] / g['n'].where(g['n'] > 0), 'lm_unc': g['unc'] / g['n'].where(g['n'] > 0)})
    return out.fillna(0.0).reset_index()                       # a week whose headlines hold no word: 0
