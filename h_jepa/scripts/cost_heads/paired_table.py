"""Tableau de planning : success rate par run.

Lit <racine>/<run>/seed<s>/metrics.yaml (arborescence de resultats/bruts/cost_heads et de
resultats/bruts/cost_heads_lewm) et affiche, pour chaque run, le success rate moyen ± erreur
standard sur les seeds, trie par moyenne decroissante.

  python paired_table.py resultats/bruts/cost_heads_lewm/pusht/plan
  python paired_table.py resultats/bruts/cost_heads/pusht/plan --prefix gd_ --baseline gd_l2

Avec --paired, une colonne de plus donne l'ecart apparie au baseline en points : difference de
success rate tache par tache sur les seeds communes, moyennee sur les seeds, avec un intervalle
bootstrap a 95 % qui reechantillonne les taches (2000 tirages, graine 0).

  python paired_table.py resultats/bruts/cost_heads_lewm/ant/plan_dev --paired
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


def paired(run, base):
    """Ecart moyen en points sur les seeds communes, intervalle bootstrap a 95 % sur les taches."""
    com = sorted(set(run) & set(base))
    if not com or len({len(run[s]) for s in com} | {len(base[s]) for s in com}) != 1:
        return None
    d = 100 * np.mean([np.array(run[s], float) - np.array(base[s], float) for s in com], axis=0)
    bs = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', help='dossier plan/ qui contient un sous-dossier par run')
    p.add_argument('--baseline', default='gd_l2')
    p.add_argument('--prefix', default='', help='ne garder que les runs dont le nom commence ainsi')
    p.add_argument('--paired', action='store_true', help='ajoute l\'ecart apparie au baseline')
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
        pr = paired(res, base) if a.paired and d.name != a.baseline else None
        rows.append((np.mean(rates), d.name, len(rates), se, pr))

    print('| run | seeds | success rate (%) |' + (' ecart apparie (points) |' if a.paired else ''))
    print('|---|---|---|' + ('---|' if a.paired else ''))
    for mean, name, n, se, pr in sorted(rows, key=lambda r: (r[0], r[1]), reverse=True):
        col = '' if not a.paired else f" {pr[0]:+.1f} [{pr[1]:+.1f} ; {pr[2]:+.1f}] |" if pr else ' |'
        print(f"| {name}{' (baseline)' if name == a.baseline else ''} | {n} | {mean:.1f} ± {se:.1f} |" + col)


if __name__ == '__main__':
    main()
