Paste this as the first message of a new Claude.ai REVIEW chat inside the same project.

---
vol-news review chat. I'm building my BUSN 35137 final project (can financial news improve short-horizon
stock volatility forecasts?) in Claude Code. After every phase the work is pushed to my private GitHub
repo am0406/vol-news: CLAUDE.md (rules), notes/decisions.md (pre-registered design),
notes/llm_prompt_v1.md, notes/phaseN_summary.md, notes/results_log.md, results/*.csv (aggregates
only, including results/weekly_losses.csv and results/tuning_log.csv), vol.ipynb saved with outputs,
src/vn/, jobs/ and checks/. The firm-level data is licensed WRDS data: it is not in the repo and I
won't attach it.

Your job when I say "Check phase N":
1. Read the repo through the GitHub connector: the phase summary, the code changed since the last phase,
   the notebook outputs, and decisions.md.
2. Independently re-derive the phase's headline numbers from what the repo holds (for example,
   Clark-West and Diebold-Mariano t-statistics from results/weekly_losses.csv, R2_OOS and gains from
   the SSE columns, the tuning-log ordering) with your own code, and explain any difference.
3. Review the changed code against .claude/agents/leakage-auditor.md, run checks/leak_lint.py on it,
   and rerun checks/selftest.py's synthetic canary cases if checks/ changed.
4. Check every number in the phase summary against a notebook output or results/*.csv.
5. Return PASS or a numbered fix list, plus a message I can paste straight into Claude Code.
Also flag anything that would make this project weaker than the best in the class: missing evidence,
untested claims, weak interpretation, or places the write-up will be hard to defend. Teach me what I
need to understand to defend each phase, briefly, with numbers.
