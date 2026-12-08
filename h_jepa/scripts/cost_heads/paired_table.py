"""Tableau de planning : success rate par run.

Lit <racine>/<run>/seed<s>/metrics.yaml (arborescence de results/cost_heads et de
results/cost_heads_lewm) et affiche, pour chaque run, le success rate moyen ± erreur
standard sur les seeds, trie par moyenne decroissante.

  python paired_table.py results/cost_heads_lewm/pusht/plan
  python paired_table.py results/cost_heads/pusht/plan --prefix gd_ --baseline gd_l2
"""
import argparse
from pathlib import Path

import numpy as np
import yaml


def load(run_dir):
    out = {}
    for f in sorted(run_dir.glob('seed*/metrics.yaml')):
        seed = int(f.parent.name.removeprefix('seed'))
        out[seed] = [bool(x) for x in yaml.safe_load(f.read_text())['episode_successes']]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', help='dossier plan/ qui contient un sous-dossier par run')
    p.add_argument('--baseline', default='gd_l2')
    p.add_argument('--prefix', default='', help='ne garder que les runs dont le nom commence ainsi')
    a = p.parse_args()

    root = Path(a.root)
    base = load(root / a.baseline)
    if not base:
        raise SystemExit(f'baseline introuvable : {root / a.baseline}')
    rows = []
    for d in sorted(x for x in root.iterdir() if x.is_dir() and x.name.startswith(a.prefix)):
        res = load(d)
        if not res:
            continue
        rates = [100 * np.mean(v) for v in res.values()]
        se = np.std(rates, ddof=1) / np.sqrt(len(rates)) if len(rates) > 1 else 0.0
        rows.append((np.mean(rates), d.name, len(rates), se))

    print('| run | seeds | success rate (%) |')
    print('|---|---|---|')
    for mean, name, n, se in sorted(rows, reverse=True):
        print(f"| {name}{' (baseline)' if name == a.baseline else ''} | {n} | {mean:.1f} ± {se:.1f} |")


if __name__ == '__main__':
    main()
