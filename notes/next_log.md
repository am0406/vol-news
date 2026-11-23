# Design-chat hand-off log (notes/next.md, one entry per completed hand-off)

## 2026-11-23: done in commit "Pre-data harness on synthetic data", the child of 80238df
(A commit cannot record its own hash; `git log --oneline 80238df..` shows it.)

# From the design chat (2026-11-23): answer to the pre-data plan

This file arrived through GitHub, so run `git pull` first. Then build the pre-data harness exactly as
you planned, with the decisions below. Record decisions 1 and 2 as PROPOSED rows in
notes/decisions.md Section B, so they are confirmed at the design freeze.

1) Scaling of dense blocks: your recommendation. Fit the scaler on the news rows of the fit window
   only, keep no-news rows at exactly 0, and fit the text ridge with fit_intercept=False. Reason: R2
   includes an intercept and no_news, so its OLS residuals average exactly zero within news rows and
   within no-news rows. Add a test that a text rung's forecast equals R2's exactly in no-news weeks.

2) Ridge grid: scale-free, one point per decade. alpha = c * mean(diag(X'X)) on each fit window's
   block, with c in logspace(-4, 4, 9). Log both c and alpha. Note in the code how c relates to
   Lecture 2's z (alpha = T*z; c rescales z by the block's average feature second moment), so the
   same c means the same shrinkage for every block and every year of the expanding window.
   Edge rule: if c sits at the top edge, widen up by two decades once; if it is still at the edge,
   record max_shrinkage = True (no text signal) and stop widening. At the bottom edge, widen down by
   two decades once and flag it.

3) checks/audit_prep.py (change requested by the student): its tuning-log check calls int() on the
   train/validation fields, which assumed years. You log ISO dates, so check train_last < val_first
   and val_last < f"{test_year}-01-01" on dates, and report max_shrinkage rows separately from edge
   rows. Confirm checks/selftest.py still passes.

Everything else as in your plan. End as planned: lint, pytest, audit_prep, the leakage-auditor,
notes/predata_summary.md, commit "Pre-data harness on synthetic data", push, stop.
