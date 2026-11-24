"""Derived fused and short name aliases (decisions.md Section C, 2026-11-24; vn.masking.derived_aliases).
Small hand-made frames only; no real data is read. Run: .venv/bin/python -m pytest tests/test_masking_derived.py -v
"""
import pandas as pd

from vn.config import SPEC
from vn.masking import alias_regex, compile_firm, derived_aliases, mask, mask_headlines
import re

T = pd.Timestamp


def aliases():
    """Two firms with multi-word names: 1 = Exxon Mobil (old name Exxon), 2 = Micron Technology;
    3 = Health Care Trust (fused form 'healthcare' is an ordinary word); 4 = Truist Financial, a name
    that first appears in 2019 and has no fit-year documents (too rare to judge)."""
    return pd.DataFrame({
        'permno': [1, 1, 1, 2, 2, 3, 4],
        'alias': ['EXXON MOBIL CORP', 'EXXON MOBIL', 'EXXON', 'MICRON TECHNOLOGY INC', 'MICRON TECHNOLOGY',
                  'HEALTH CARE TRUST INC', 'TRUIST FINANCIAL CORP'],
        'rule': ['name', 'name_stripped', 'name_stripped', 'name', 'name_stripped', 'name', 'name'],
        'valid_from': [T('1999-12-01'), T('1999-12-01'), T('1972-11-01'), T('1984-06-01'), T('1984-06-01'),
                       T('1990-01-01'), T('2019-12-09')]})


def docs():
    """Fit-year headlines (already masked with the base rules): 'Micron' is mostly in firm 2's own
    documents, 'Technology' mostly in other firms'; 'Financial' is common. One 2021 headline too."""
    rows = [(2, 'Micron shares rise')] * 30 + [(1, 'Micron supplies chips')] * 10 + \
           [(1, 'Technology stocks fall')] * 40 + [(2, 'Technology outlook')] * 5 + \
           [(1, 'Financial results')] * 30 + [(2, 'Financial update')] * 2
    d = pd.DataFrame(rows, columns=['permno', 'headline_masked'])
    d['week_start'] = T('2015-03-02')
    late = pd.DataFrame({'permno': [3], 'headline_masked': ['Technology Technology'], 'week_start': [T('2021-03-01')]})
    return pd.concat([d, late], ignore_index=True)


LM = {'TECHNOLOGY', 'FINANCIAL', 'HEALTHCARE', 'HEALTH', 'CARE', 'TRUST', 'MICRON'}


def test_regexes_for_fused_and_short_forms():
    fused = re.compile(alias_regex('EXXON MOBIL', 'name_fused'))
    assert all(fused.search(t) for t in ['ExxonMobil profit', 'Exxon-Mobil deal', 'EXXONMOBIL'])
    assert not fused.search('Exxon Mobilize')
    short = re.compile(alias_regex('MICRON', 'name_short'))
    assert short.search("Micron's chips") and short.search('MICRON SHARES') and not short.search('a micron wide')


def test_derived_aliases_keep_and_drop():
    out, cand = derived_aliases(aliases(), docs(), LM, SPEC, permnos=[1, 2, 3, 4])
    got = set(zip(out['permno'], out['alias'], out['rule']))
    assert (1, 'EXXON MOBIL', 'name_fused') in got                  # fused form of the 2-word name
    assert (2, 'MICRON', 'name_short') in got                       # 30 of 40 headlines are firm 2's
    assert (2, 'TECHNOLOGY', 'name_short') not in got               # mostly other firms' word
    assert (4, 'FINANCIAL', 'name_short') not in got                # common: none of its 32 headlines are firm 4's
    assert (4, 'TRUIST', 'name_short') in got                       # too rare to judge, not an LM word
    assert not any(a == 'HEALTH CARE' for _, a, _ in got)           # 'healthcare' is an ordinary word
    assert (3, 'HEALTH CARE TRUST', 'name_fused') in got
    since = out.set_index(['permno', 'alias'])['valid_from']
    assert since[(1, 'EXXON MOBIL')] == T('1999-12-01') and since[(4, 'TRUIST')] == T('2019-12-09')


def test_derived_aliases_ignore_text_after_the_fit_years():
    """Only TEXT_FIT_YEARS documents decide: changing a 2021 headline changes nothing."""
    d = docs()
    other = d.copy()
    other.loc[other['week_start'].dt.year > SPEC['text_fit_years'][1], 'headline_masked'] = 'Micron Micron'
    other = pd.concat([other, other[other['week_start'].dt.year > 2018].assign(permno=1)], ignore_index=True)
    a, _ = derived_aliases(aliases(), d, LM, SPEC, permnos=[1, 2, 3, 4])
    b, _ = derived_aliases(aliases(), other, LM, SPEC, permnos=[1, 2, 3, 4])
    pd.testing.assert_frame_equal(a, b)


def test_derived_alias_is_point_in_time():
    """A short form from a name first used in 2019 is not masked in an earlier document."""
    out, _ = derived_aliases(aliases(), docs(), LM, SPEC, permnos=[1, 2, 3, 4])
    news = pd.DataFrame({'permno': [4, 4], 'headline': ['Truist names CEO'] * 2,
                         'week_start': [T('2019-06-03'), T('2020-06-01')]})
    masked, counts = mask_headlines(news, out)
    assert list(masked) == ['Truist names CEO', '[FIRM] names CEO'] and counts['name_short'] == 1


def test_fused_and_short_forms_mask_together():
    out, _ = derived_aliases(aliases(), docs(), LM, SPEC, permnos=[1, 2, 3, 4])
    firm = pd.concat([aliases(), out])
    c = compile_firm(firm[firm['permno'] == 2])
    assert mask('Micron Technology and Micron beat', c) == '[FIRM] and [FIRM] beat'
    c1 = compile_firm(firm[firm['permno'] == 1])
    assert mask('ExxonMobil, Exxon-Mobil and Exxon Mobil Corp', c1) == '[FIRM], [FIRM] and [FIRM]'


def test_name_leftovers_count_own_firm_headlines():
    from vn.diagnose import name_leftovers
    d = docs()
    t = name_leftovers(d, [('Micron', 2, 'MICRON'), ('Tech', 2, 'TECHNOLOGY')])
    assert t.loc['Micron', 'headlines'] == 40 and t.loc['Micron', 'own_firm'] == 30
    assert t.loc['Tech', 'own_firm'] == 5 and t.loc['Tech', 'headlines'] == 46   # 45 fit-year + 1 in 2021
