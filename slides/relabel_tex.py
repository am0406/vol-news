"""Renumber the rung labels in a LaTeX file to the display codes of vn.labels (R10b -> R8, and so on),
in place, and print every changed line so the edit can be checked. Macro names and file names are
left alone (see vn.labels.relabel). Run once per file:

  .venv/bin/python slides/relabel_tex.py paper/paper.tex
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from vn.labels import relabel


def main(path):
    with open(path) as f:
        old = f.read().split('\n')
    new = [relabel(line) for line in old]
    changed = [(k + 1, a, b) for k, (a, b) in enumerate(zip(old, new)) if a != b]
    for k, a, b in changed:
        print(f'{k}:\n  - {a}\n  + {b}')
    with open(path, 'w') as f:
        f.write('\n'.join(new))
    print(f'{path}: {len(changed)} lines relabelled')


if __name__ == '__main__':
    main(sys.argv[1])
