"""Jobs des tetes de cout (H-JEPA, Push-T), par phase.

  A : encodage du train set (latents des 3 seeds) + baselines de planification L2 (CEM et GD)
  B : entrainement des tetes (apres A/encode)
  C : diagnostic offline de toutes les tetes (apres B)
  D : planification CEM (+ GD) des tetes retenues : python make_jobs_ch.py D --heads straight_c1_s0.01 level2
  E : tetes entrainees sur le latent de niveau 2 (lv2_*) : entrainement + diagnostic + GD en un job,
      et GD des tetes QRL / GCIVL de niveau 1
  F : world models reentraines avec straightening (WM non gele) : entrainement + diagnostic + GD
  G : comme F, 6 epoques, 5 seeds : wm_base et L_curv 0,1 sur h avec plusieurs poids SIGReg de h
  S : test rapide de F (200 batches, 1 seed, variante tete)

Ecrit jobs_ch_<phase>.txt. Lancement :
  $env:PSC_REMOTE_CODE="~/psc/hjepa"; $env:PSC_REMOTE_VENV="~/psc/hjepa_env"
  $env:PSC_EXTRA_ENV="export HJEPA_HOME=~/psc/hjepa_home MUJOCO_GL=egl"
  python cluster.py run jobs_ch_A.txt --deadline "2026-11-23 07:30" --max-machines 60
"""
import argparse
from pathlib import Path

SEEDS = [42, 43, 44]
J = 'bash h_jepa/scripts/cost_heads/job.sh'
HEADS = {  # nom -> arguments de train_cost_head.py
    'straight_c1_s0': '--head straight --curv 1 --sigreg 0 --steps 30000',
    'straight_c1_s0.001': '--head straight --curv 1 --sigreg 0.001 --steps 30000',
    'straight_c1_s0.01': '--head straight --curv 1 --sigreg 0.01 --steps 30000',
    'straight_c1_s0.1': '--head straight --curv 1 --sigreg 0.1 --steps 30000',
    'straight_c1_s1': '--head straight --curv 1 --sigreg 1 --steps 30000',
    'sigreg_only': '--head straight --curv 0 --sigreg 1 --steps 30000',
    'qrl': '--head qrl --steps 100000',
    'gcivl': '--head gcivl --steps 100000',
}
WM_COMMON = 'loader.batch_size=64 trainer.max_epochs=3'  # batch 128 sature 24 Go ; 9 epoques > 1 nuit
WM_RUNS = {  # nom -> (cout de planification, overrides Hydra de main_hjepa.py)
    'wm_base': ('l2', ''),
    'wm_z_c0.1': ('l2', 'level1.curv.weight=0.1'),
    'wm_z_c1': ('l2', 'level1.curv.weight=1'),
    'wm_h_c0.1': ('curv_head', 'level1.curv.weight=0.1 level1.curv.head=true'),
    'wm_h_c1': ('curv_head', 'level1.curv.weight=1 level1.curv.head=true'),
}
WM6_COMMON = 'loader.batch_size=64 trainer.max_epochs=6'
SEEDS_G = [42, 43, 44, 45, 46]
WM6_RUNS = {'wm6_base': ('l2', '')}
WM6_RUNS.update({f'wm6_h_c0.1_sg{sg}': ('curv_head', 'level1.curv.weight=0.1 level1.curv.head=true '
                 f'level1.curv.head_sigreg_weight={sg}') for sg in ['0.01', '0.03', '0.09', '0.3', '1']})
LV2_HEADS = {  # tetes sur E2(z), E2 encodeur de niveau 2 gele
    f'lv2_{n}': HEADS[n] + ' --level2'
    for n in ['straight_c1_s0.001', 'straight_c1_s0.01', 'straight_c1_s0.1', 'sigreg_only', 'qrl', 'gcivl']
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=list('ABCDEFGS'))
    p.add_argument('--heads', nargs='*', default=[])
    p.add_argument('--gd', action='store_true', help='phase D : aussi le planificateur GD (AdamW)')
    a = p.parse_args()
    lines = []
    if a.phase == 'A':
        lines.append(f'ch_encode | {J} encode')
        for s in SEEDS:
            lines.append(f'ch_cem_l2_s{s} | {J} plan pusht_flat_cem {s} l2 cem_l2')
            lines.append(f'ch_gd_l2_s{s} | {J} plan pusht_flat {s} l2 gd_l2')
    elif a.phase == 'B':
        for name, args in HEADS.items():
            for s in SEEDS:
                lines.append(f'ch_tr_{name}_s{s} | {J} train {s} {name} {args}')
    elif a.phase == 'C':
        specs = ['L2=l2', 'level2=level2'] + [
            f'{n}=$HJEPA_HOME/heads/{n}/seed{{s}}/head.pt' for n in HEADS]
        for s in SEEDS:
            lines.append(f'ch_diag_s{s} | {J} diag {s} ' + ' '.join(x.format(s=s) for x in specs))
    elif a.phase == 'F':
        for name, (head, ov) in WM_RUNS.items():
            for s in SEEDS:
                lines.append(f'ch_{name}_s{s} | {J} wm {s} {name} {head} {WM_COMMON} {ov}'.rstrip())
    elif a.phase == 'G':  # seed-major order: every config gets its first seeds early
        for s in SEEDS_G:
            for name, (head, ov) in WM6_RUNS.items():
                lines.append(f'ch_{name}_s{s} | {J} wm {s} {name} {head} {WM6_COMMON} {ov}'.rstrip())
    elif a.phase == 'S':
        lines.append(f'ch_wm_smoke3 | {J} wm 42 wm_smoke curv_head level1.curv.weight=1 '
                     'level1.curv.head=true trainer.max_epochs=1 ++trainer.limit_train_batches=200 '
                     '++trainer.limit_val_batches=20')
    elif a.phase == 'E':
        for name, args in LV2_HEADS.items():
            for s in SEEDS:
                lines.append(f'ch_pipe_{name}_s{s} | {J} pipe {s} {name} {args}')
        for h in ['qrl', 'gcivl']:
            for s in SEEDS:
                lines.append(f'ch_gd_{h}_s{s} | {J} plan pusht_flat {s} {h} gd_{h}')
    else:
        for h in a.heads:
            for s in SEEDS:
                lines.append(f'ch_cem_{h}_s{s} | {J} plan pusht_flat_cem {s} {h} cem_{h}')
                if a.gd:
                    lines.append(f'ch_gd_{h}_s{s} | {J} plan pusht_flat {s} {h} gd_{h}')
    out = Path(__file__).with_name(f'jobs_ch_{a.phase}.txt')
    out.write_text('\n'.join(lines) + '\n')
    print(f'{len(lines)} jobs -> {out.name}')


if __name__ == '__main__':
    main()
