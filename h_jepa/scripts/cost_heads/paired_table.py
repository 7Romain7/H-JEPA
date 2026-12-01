"""Tableau de planning avec comparaison appariee a la baseline.

Lit <racine>/<run>/seed<s>/metrics.yaml (arborescence de results/cost_heads et de
results/cost_heads_lewm) et affiche, pour chaque run, le success rate moyen ± erreur
standard sur les seeds, puis le nombre de couples (tache, seed) gagnes et perdus face
a la baseline avec la p-valeur du test des signes exact bilateral.

  python paired_table.py results/cost_heads_lewm/pusht/plan
  python paired_table.py results/cost_heads/pusht/plan --prefix gd_ --baseline gd_l2

Les couples ne sont comptes que sur les seeds presentes des deux cotes. Un run qui
n'utilise pas le meme world model que la baseline se compare tache par tache mais
pas a world model egal : le signaler dans la legende du tableau.
"""
import argparse
from math import comb
from pathlib import Path

import numpy as np
import yaml


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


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
        wins = losses = pairs = 0
        for s in sorted(set(res) & set(base)):
            if len(res[s]) != len(base[s]):
                continue
            pairs += len(base[s])
            wins += sum(h and not b for h, b in zip(res[s], base[s]))
            losses += sum(b and not h for h, b in zip(res[s], base[s]))
        rows.append((np.mean(rates), d.name, len(rates), se, wins, losses, pairs))

    print(f'| run | seeds | success rate (%) | gagnés | perdus | couples | p (signes) |')
    print('|---|---|---|---|---|---|---|')
    for mean, name, n, se, wins, losses, pairs in sorted(rows, reverse=True):
        if name == a.baseline:
            print(f'| {name} (baseline) | {n} | {mean:.1f} ± {se:.1f} | | | | |')
        else:
            pv = sign_test(wins, losses)
            print(f'| {name} | {n} | {mean:.1f} ± {se:.1f} | {wins} | {losses} | {pairs} | {pv:.3f} |')


if __name__ == '__main__':
    main()
