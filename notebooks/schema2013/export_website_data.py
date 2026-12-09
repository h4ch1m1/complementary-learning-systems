"""Export compact browser data and paper_figures-styled PNGs from verified full_v2 results.

Reads outputs/schema2013/full_v2 and data/schema2013 without changing saved runs.
The explicitly separate teaching replay makes ten deterministic updates on clones;
it is not the original randomized Simulation 2 protocol and is never used for fitting.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import Rumelhart, grid_patterns
from materials import ROOT, DATA, ITEMS, ATTRIBUTES, AI, RI, new_patterns, known_patterns
from audit_results import verify_manifest_sources

RESULTS_DIR = ROOT / 'outputs' / 'schema2013' / 'full_v2'
PAPER_FIGS = ROOT / 'outputs' / 'paper_figures'
WEBSITE_JS = ROOT / 'website' / 'schema_data.js'

BLUE, ORANGE, GREEN, RED, PURPLE = '#0173b2', '#de8f05', '#029e73', '#d55e00', '#9470ad'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 12,
    'axes.labelsize': 12, 'axes.titlesize': 12,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'savefig.bbox': None,
})


def r4(arr):
    return np.round(np.asarray(arr, dtype=float), 4).tolist()


def r5(arr):
    return np.round(np.asarray(arr, dtype=float), 5).tolist()


def fixed_pca_basis(rep_known_epoch0: np.ndarray):
    """Fit 2D PCA once on the 8 pretrained concepts at Epoch 0; never refit per frame."""
    mean = rep_known_epoch0.mean(axis=0)
    centered = rep_known_epoch0 - mean
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2].T  # (8, 2)
    # Orient PC1 so animals (indices 4..7) are positive and PC2 so fish (6..7) > birds (4..5)
    proj = centered @ basis
    if proj[4:, 0].mean() < proj[:4, 0].mean():
        basis[:, 0] *= -1
    proj = centered @ basis
    if proj[6:, 1].mean() < proj[4:6, 1].mean():
        basis[:, 1] *= -1
    var_ratio = (svals[:2] ** 2) / np.sum(svals ** 2)
    return mean, basis, var_ratio


def single_item_step_trace(pretrained_11: Rumelhart, name: str):
    """Record 10 deterministic alternating (isa, can) updates on Seed 0 from pretrained_11.

    Used strictly to visualize step-by-step representation update vectors (TC vs SC).
    """
    branch = pretrained_11.clone()
    pats = new_patterns(name, slot=8)  # [isa, can]
    # Project weight vectors onto the pretrained fish-minus-bird representation direction
    rep0 = branch.sigmoid(branch.item_rep[:8] + branch.rep_bias)
    bird_center = rep0[[ITEMS.index('robin'), ITEMS.index('canary')]].mean(axis=0)
    fish_center = rep0[[ITEMS.index('sunfish'), ITEMS.index('salmon')]].mean(axis=0)
    axis1 = fish_center - bird_center
    axis1 /= np.linalg.norm(axis1)
    plant_center = rep0[:4].mean(axis=0)
    animal_center = rep0[4:].mean(axis=0)
    axis2 = animal_center - plant_center
    axis2 = axis2 - np.dot(axis2, axis1) * axis1
    axis2 /= np.linalg.norm(axis2)

    w0 = branch.item_rep[8].copy()
    steps = [{'step': 0, 'label': 'Start', 'x': 0.0, 'y': 0.0, 'tc': 0.0, 'sc': 0.0, 'ei': 1.0,
              'rep': r4(branch.sigmoid(branch.item_rep[8] + branch.rep_bias))}]
    cum_sc = 0.0
    for ep in range(5):
        for rel_idx, rel_name in enumerate(('isa', 'can')):
            info = branch.step(pats[rel_idx], lr=0.1, track=True)
            cum_sc += info['item_l1']
            dw = branch.item_rep[8] - w0
            tc = float(np.abs(dw).sum())
            steps.append({
                'step': ep * 2 + rel_idx + 1,
                'label': f'Epoch {ep + 1} · {rel_name}',
                'x': round(float(dw @ axis1), 4),
                'y': round(float(dw @ axis2), 4),
                'tc': round(tc, 4),
                'sc': round(cum_sc, 4),
                'ei': round(tc / cum_sc, 4) if cum_sc > 0 else 1.0,
                'rep': r4(branch.sigmoid(branch.item_rep[8] + branch.rep_bias)),
            })
    return steps


def build_data_and_figures():
    manifest = json.loads((RESULTS_DIR / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='complete'
    verify_manifest_sources(manifest)
    seeds = manifest['seed_list']
    results = [json.loads((RESULTS_DIR / f'seed_{s:03d}/results.json').read_text(encoding='utf-8')) for s in seeds]
    evidence = json.loads((RESULTS_DIR / 'evidence.json').read_text(encoding='utf-8'))
    ref = json.loads((DATA / 'paper_reference.json').read_text(encoding='utf-8'))
    rmse_rows = []
    for line in (RESULTS_DIR / 'curve_rmse.csv').read_text(encoding='utf-8-sig').splitlines()[1:]:
        fig_n, cond, metric, unc, m_rmse, s0_rmse = line.split(',')
        rmse_rows.append({'figure': int(fig_n), 'condition': cond, 'metric': metric,
                          'uncertainty': float(unc), 'mean_rmse': round(float(m_rmse), 5),
                          'seed0_rmse': round(float(s0_rmse), 5)})

    # 1. Simulation 1 curves across 32 seeds + Seed 0 detailed snapshots
    sim1_curves = {}
    for metric in ('critical_sum', 'relation_relevant_mean', 'critical_unit_mean'):
        sim1_curves[metric] = {}
        for mode in ('focused', 'interleaved'):
            for which in ('new', 'old'):
                for animal in ('trout', 'cardinal', 'penguin'):
                    arr = np.array([[t[which][metric] for t in r['simulation1'][f'{animal}_{mode}']] for r in results])
                    sim1_curves[metric][f'{animal}_{mode}_{which}'] = {
                        'mean': r4(arr.mean(axis=0)),
                        'sd': r4(arr.std(axis=0, ddof=1)),
                        'seed0': r4(arr[0]),
                    }
                cons = np.array([
                    0.5 * (
                        np.array([t[which][metric] for t in r['simulation1'][f'trout_{mode}']]) +
                        np.array([t[which][metric] for t in r['simulation1'][f'cardinal_{mode}']])
                    ) for r in results
                ])
                sim1_curves[metric][f'consistent_{mode}_{which}'] = {
                    'mean': r4(cons.mean(axis=0)),
                    'sd': r4(cons.std(axis=0, ddof=1)),
                    'seed0': r4(cons[0]),
                }

    # Seed 0 PCA + critical predictions + local-vs-shared weight change
    p9_0 = Rumelhart.from_state(np.load(RESULTS_DIR / 'seed_000' / 'pretrained_9_inputs.npz'))
    rep_known_0 = p9_0.sigmoid(p9_0.item_rep[:8] + p9_0.rep_bias)
    pca_mean, pca_basis, pca_var = fixed_pca_basis(rep_known_0)
    crit_idx = [AI['bird'], AI['fish'], AI['fly'], AI['swim']]

    # Order of patterns in seed_000 trajectory predictions:
    # new_patterns(animal) [2: isa, can] + known_patterns(('canary','robin','salmon','sunfish')) [8]
    inter_pats = known_patterns(('canary', 'robin', 'salmon', 'sunfish'))
    robin_isa_idx = 2 + next(i for i, p in enumerate(inter_pats) if p.name.lower() == 'robin_isa')
    robin_can_idx = 2 + next(i for i, p in enumerate(inter_pats) if p.name.lower() == 'robin_can')
    salmon_isa_idx = 2 + next(i for i, p in enumerate(inter_pats) if p.name.lower() == 'salmon_isa')
    salmon_can_idx = 2 + next(i for i, p in enumerate(inter_pats) if p.name.lower() == 'salmon_can')

    sim1_seed0 = {
        'items': ITEMS,
        'pca_variance_explained': r4(pca_var),
        'known_pca_epoch0': r4((rep_known_0 - pca_mean) @ pca_basis),
        'known_rep_epoch0': r4(rep_known_0),
        'branches': {},
    }
    shared_keys = ('rep_bias', 'rep_hidden', 'rel_hidden', 'hidden_bias', 'hidden_output')
    base_state_9 = p9_0.state()
    for animal in ('trout', 'cardinal', 'penguin'):
        for mode in ('focused', 'interleaved'):
            key = f'{animal}_{mode}'
            traj = np.load(RESULTS_DIR / 'seed_000' / f'{key}_trajectory.npz')
            reps = traj['representation']  # (101, 9, 8)
            preds = traj['predictions']    # (101, 10, 36)
            pca_coords = (reps - pca_mean) @ pca_basis  # (101, 9, 2)
            local_l2 = np.linalg.norm(traj['item_rep'][:, 8, :] - base_state_9['item_rep'][8], axis=1)
            shared_sq = np.zeros(101)
            for sk in shared_keys:
                diff = traj[sk] - base_state_9[sk]
                shared_sq += np.sum(diff.reshape(101, -1) ** 2, axis=1)
            shared_l2 = np.sqrt(shared_sq)
            sim1_seed0['branches'][key] = {
                'pca': r4(pca_coords),
                'new_rep': r4(reps[:, 8, :]),
                'all_rep': r4(reps),
                'new_isa_crit': r4(preds[:, 0, :][:, crit_idx]),
                'new_can_crit': r4(preds[:, 1, :][:, crit_idx]),
                'robin_isa_crit': r4(preds[:, robin_isa_idx, :][:, crit_idx]),
                'robin_can_crit': r4(preds[:, robin_can_idx, :][:, crit_idx]),
                'salmon_isa_crit': r4(preds[:, salmon_isa_idx, :][:, crit_idx]),
                'salmon_can_crit': r4(preds[:, salmon_can_idx, :][:, crit_idx]),
                'local_l2': r4(local_l2),
                'shared_l2': r4(shared_l2),
            }

    # 2. Simulation 2, 2', EI, Step-by-step trace, and Freezing
    def agg_bars(exp_key, conds):
        out = {}
        for c in conds:
            out[c] = {}
            for layer in ('representation', 'hidden', 'output'):
                vals = np.array([np.mean([row['layers'][layer]['mean_square'] for row in r[exp_key][c]]) for r in results])
                out[c][layer] = {'mean': float(vals.mean()), 'sd': float(vals.std(ddof=1))}
            vals_540 = np.array([np.mean([row['layers']['output']['mean_square_excluding_fixed_bias'] for row in r[exp_key][c]]) for r in results])
            out[c]['output_540'] = {'mean': float(vals_540.mean()), 'sd': float(vals_540.std(ddof=1))}
        return out

    ei_summary = {}
    for c in ('NPA', 'NM'):
        v_inc = np.array([np.mean([row['ei_incoming_representation'] for row in r['simulation2'][c]]) for r in results])
        v_item = np.array([np.mean([row['ei_item_connections_only'] for row in r['simulation2'][c]]) for r in results])
        ei_summary[c] = {
            'incl_bias': {'mean': round(float(v_inc.mean()), 5), 'sd': round(float(v_inc.std(ddof=1)), 5)},
            'item_only': {'mean': round(float(v_item.mean()), 5), 'sd': round(float(v_item.std(ddof=1)), 5)},
        }

    p11_0 = Rumelhart.from_state(np.load(RESULTS_DIR / 'seed_000' / 'pretrained_11_inputs.npz'))
    rep11_known = p11_0.sigmoid(p11_0.item_rep[:8] + p11_0.rep_bias)
    step_traces = {name: single_item_step_trace(p11_0, name)
                   for name in ('trout', 'cardinal', 'penguin', 'xyzzx', 'yzxxy', 'zxyyz')}

    freezing_data = {}
    for name in ('trout', 'cardinal', 'penguin', 'xyzzx', 'yzxxy', 'zxyyz'):
        inc = np.array([[x['incorrect_outputs'] for x in r['freezing'][name]['trace']] for r in results])
        cerr = np.array([[x['critical_error'] for x in r['freezing'][name]['trace']] for r in results])
        freezing_data[name] = {
            'incorrect_mean': r4(inc.mean(axis=0)),
            'incorrect_sd': r4(inc.std(axis=0, ddof=1)),
            'incorrect_seed0': [int(v) for v in inc[0]],
            'crit_err_mean': r4(cerr.mean(axis=0)),
            'correct_by_seed': [[bool(t['all_scored_outputs_correct']) for t in r['freezing'][name]['trace']] for r in results],
            'sustained_epoch_by_seed': [r['freezing'][name]['sustained_correct_through_100_epoch'] for r in results],
            **evidence['frozen'][name],
        }

    # 3. Simulation 3 (Competitive Learning)
    comp_data = {}
    for mode in ('normalized_start', 'normalized_end', 'pdptool_start', 'pdptool_end'):
        traj = np.load(RESULTS_DIR / 'seed_000' / f'competitive_{mode}_trajectory.npz')
        dw = np.array([[x['weight_change_l1'] for x in r['simulation3'][mode]] for r in results])
        rp = np.array([[x['row_probe'] for x in r['simulation3'][mode]] for r in results])
        cp = np.array([[x['column_probe'] for x in r['simulation3'][mode]] for r in results])
        rm = np.array([[x['row_max'] for x in r['simulation3'][mode]] for r in results])
        cm = np.array([[x['column_max'] for x in r['simulation3'][mode]] for r in results])
        # Learning-off probes computed from full-precision stored seed-0 weights/biases.
        # Order: 5 rows, then 5 columns; retain all 5 unit activities for each probe.
        probe_patterns=np.concatenate(grid_patterns())
        probe_activity=[];probe_winners=[]
        for weights,bias in zip(traj['weights'],traj['biases']):
            logits=1.7*(probe_patterns@weights.T+bias)
            shift=np.maximum(logits.max(axis=1,keepdims=True),4.)
            exp=np.exp(logits-shift)
            probe_activity.append(exp/(exp.sum(axis=1,keepdims=True)+np.exp(4.-shift)))
            probe_winners.append(logits.argmax(axis=1).tolist())
        comp_data[mode] = {
            'seed0_weights': np.round(traj['weights'], 3).tolist(),  # (201, 5, 25)
            'seed0_probe_activity': r5(probe_activity),
            'seed0_probe_winner': probe_winners,
            'dw_mean': r4(dw.mean(axis=0)),
            'dw_sd': r4(dw.std(axis=0, ddof=1)),
            'dw_seed0': r4(dw[0]),
            'row_probe_mean': r4(rp.mean(axis=0)),
            'row_probe_sd': r4(rp.std(axis=0, ddof=1)),
            'row_probe_seed0': r4(rp[0]),
            'col_probe_mean': r4(cp.mean(axis=0)),
            'col_probe_sd': r4(cp.std(axis=0, ddof=1)),
            'col_probe_seed0': r4(cp[0]),
            'row_max_mean': r4(rm.mean(axis=0)),
            'col_max_mean': r4(cm.mean(axis=0)),
            'row_max_sd': r4(rm.std(axis=0, ddof=1)),
            'col_max_sd': r4(cm.std(axis=0, ddof=1)),
            'summary': {
                'max_observed_epoch_l1': round(evidence['competitive'][mode]['max_observed_epoch_l1'], 5),
                'mean_curve_peak_l1': round(evidence['competitive'][mode]['mean_curve_peak_l1'], 5),
                'mean_curve_peak_epoch': evidence['competitive'][mode]['mean_curve_peak_epoch'],
            },
        }

    payload = {
        'provenance': {
            'results':'outputs/schema2013/full_v2',
            'seeds':seeds,
            'curve_rounding_decimals':4,
            'weight_rounding_decimals':3,
            'snapshots':'Prespecified seed 0; PCA basis fitted once to pretrained old concepts.',
            'step_traces':'Separate teaching replay: 10 alternating isa/can updates on checkpoint clones; not Simulation 2 results.',
        },
        'n_seeds': len(seeds),
        'direction_counts': evidence['direction_counts'],
        'paper_reference': ref,
        'rmse': rmse_rows,
        'sim1': {'curves': sim1_curves, 'seed0': sim1_seed0},
        'sim2': {
            'fig6': agg_bars('simulation2', ('OPA', 'NPA', 'NM')),
            'fig7': agg_bars('simulation2prime', ('NPA', 'NN', 'NU')),
            'ei': ei_summary,
            'known_rep_templates': {
                'bird': r4(rep11_known[[ITEMS.index('robin'), ITEMS.index('canary')]].mean(axis=0)),
                'fish': r4(rep11_known[[ITEMS.index('sunfish'), ITEMS.index('salmon')]].mean(axis=0)),
                'plant': r4(rep11_known[:4].mean(axis=0)),
            },
            'step_traces': step_traces,
            'freezing': freezing_data,
        },
        'sim3': comp_data,
    }
    WEBSITE_JS.write_text('window.schema2013Data = ' + json.dumps(payload, separators=(',', ':')) + ';\n', encoding='utf-8')

    # 4. Generate publication-style static PNGs in outputs/paper_figures/ matching paper_figures.py
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)

    # 4a. schema_fig3.png (2x2)
    fig, axs = plt.subplots(2, 2, figsize=(9.4, 7.2))
    for i, mode in enumerate(('focused', 'interleaved')):
        for j, which in enumerate(('new', 'old')):
            ax = axs[i, j]
            for cond, col, ls, lbl in (('consistent', BLUE, '-', 'Consistent (trout/cardinal)'),
                                       ('penguin', RED, '--', 'Inconsistent (penguin)')):
                d = sim1_curves['critical_sum'][f'{cond}_{mode}_{which}']
                m, sd = np.array(d['mean']), np.array(d['sd'])
                x = np.arange(101)
                ax.plot(x, m, ls=ls, color=col, lw=1.8, label=lbl)
                ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.14, lw=0)
                pkey = f'{mode}_{which}_{cond}'
                ax.plot(ref['figure3']['epochs'], ref['figure3'][pkey], 'o', ms=4, mfc='white', mec=col)
            ax.set(
                title=f'{mode.title()} · {"New item" if which == "new" else "Known animals"}',
                xlabel='Training Epochs',
                ylabel='Critical-unit |error| sum',
                ylim=(0, None),
            )
            if i == 0 and j == 0:
                ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(PAPER_FIGS / 'schema_fig3.png', dpi=300)
    plt.close(fig)

    # 4b. schema_fig6.png & schema_fig7.png
    for num, exp_key, conds, palette in (
        (6, 'fig6', ('OPA', 'NPA', 'NM'), ['#7f8c8d', BLUE, RED]),
        (7, 'fig7', ('NPA', 'NN', 'NU'), [BLUE, PURPLE, ORANGE]),
    ):
        fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.8))
        for idx, layer in enumerate(('representation', 'hidden', 'output')):
            ax = axs[idx]
            for k, c in enumerate(conds):
                st = payload['sim2'][exp_key][c][layer]
                ax.bar(k - 0.12, st['mean'] * 1000, yerr=st['sd'] * 1000, width=0.42,
                       color=palette[k], alpha=0.88, capsize=3,
                       label='Model mean ± SD' if (idx == 0 and k == 0) else None)
                pval = ref[f'figure{num}'][c][idx] * 1000
                ax.plot(k + 0.17, pval, 'D', color='black', ms=5.5, linestyle='none',
                        label='Paper (approx.)' if (idx == 0 and k == 0) else None)
            ax.set(xticks=range(3), xticklabels=conds, title=layer.title(),
                   ylabel='Avg. squared change (×10⁻³)' if idx == 0 else '', ylim=(0, None))
            if idx == 0:
                ax.legend(fontsize=8.5, frameon=False, loc='upper right')
        fig.tight_layout()
        fig.savefig(PAPER_FIGS / f'schema_fig{num}.png', dpi=300)
        plt.close(fig)

    # 4c. schema_mechanisms.png
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.9))
    xp = np.arange(2)
    w = 0.34
    for off, key, lbl, al in ((-w / 2, 'incl_bias', 'Incoming rep (incl. bias)', 0.9),
                              (w / 2, 'item_only', 'Item→rep only (excl. bias)', 0.5)):
        means = [ei_summary[c][key]['mean'] for c in ('NPA', 'NM')]
        sds = [ei_summary[c][key]['sd'] for c in ('NPA', 'NM')]
        axs[0].bar(xp + off, means, yerr=sds, width=w, color=[BLUE, RED], alpha=al,
                   edgecolor='black', lw=0.7, capsize=3, label=lbl)
    axs[0].plot(xp, [0.93, 0.27], 'D', mfc='white', mec='black', ms=6.5, linestyle='none', label='Paper reported')
    axs[0].set(xticks=xp, xticklabels=['NPA', 'NM'], ylabel='Efficiency Index (TC / SC)',
               ylim=(0, 1.08), title='Update coherence')
    axs[0].legend(fontsize=8.5, frameon=False, loc='upper right')

    for name, col, ls in (('trout', BLUE, '-'), ('cardinal', GREEN, '-'),
                          ('penguin', RED, '--'), ('xyzzx', PURPLE, ':'),
                          ('yzxxy', ORANGE, '-.'), ('zxyyz', '#555555', ':')):
        axs[1].plot(np.arange(101), freezing_data[name]['incorrect_mean'], color=col, ls=ls, lw=1.7, label=name)
    axs[1].axvline(20, color='#888888', ls=':', lw=1)
    axs[1].set(xlabel='Epoch', ylabel='Incorrect scored outputs (mean)', title='Frozen shared weights')
    axs[1].legend(fontsize=8.5, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(PAPER_FIGS / 'schema_mechanisms.png', dpi=300)
    plt.close(fig)

    # 4d. schema_fig9.png (2x2: literal x/n vs diagnostic pdptool_end)
    fig, axs = plt.subplots(2, 2, figsize=(9.8, 6.8), sharex=True)
    for col_idx, (mode, title) in enumerate((
        ('normalized_start', 'Literal equation: x/n'),
        ('pdptool_end', 'Diagnostic: PDPTool x (end bias)'),
    )):
        cd = comp_data[mode]
        x = np.arange(1, 201)
        m, sd = np.array(cd['dw_mean'][1:]), np.array(cd['dw_sd'][1:])
        axs[0, col_idx].plot(x, m, color=BLUE, lw=1.8, label='Model mean ± SD')
        axs[0, col_idx].fill_between(x, m - sd, m + sd, color=BLUE, alpha=0.14, lw=0)
        axs[0, col_idx].plot(ref['figure9']['epochs'][1:], ref['figure9']['weight_change_l1'][1:],
                             'o', ms=4, mfc='white', mec='black', label='Paper (approx.)')
        axs[0, col_idx].axvline(100, color='#777777', ls=':', lw=1)
        axs[0, col_idx].set(title=title, ylabel='Summed |Δw| per epoch' if col_idx == 0 else '', ylim=(0, 1.75))
        if col_idx == 0:
            axs[0, col_idx].legend(fontsize=8.5, frameon=False, loc='upper left')

        x0 = np.arange(201)
        for pkey, mkey, rkey, clr, lbl in (
            ('row_probe', 'row_max', 'row_probe', BLUE, 'Row'),
            ('col_probe', 'col_max', 'column_probe', RED, 'Column'),
        ):
            pm, psd = np.array(cd[f'{pkey}_mean']), np.array(cd[f'{pkey}_sd'])
            axs[1, col_idx].plot(x0, pm, color=clr, lw=1.8, label=f'{lbl} (fixed)')
            axs[1, col_idx].fill_between(x0, pm - psd, pm + psd, color=clr, alpha=0.12, lw=0)
            axs[1, col_idx].plot(x0, cd[f'{mkey}_mean'], color=clr, ls='--', lw=1.2, label=f'{lbl} (max)')
            axs[1, col_idx].plot(ref['figure9']['epochs'], ref['figure9'][rkey],
                                 'o', ms=4, mfc='white', mec=clr)
        axs[1, col_idx].axvline(100, color='#777777', ls=':', lw=1)
        axs[1, col_idx].set(xlabel='Epoch', ylabel='Winning unit activation' if col_idx == 0 else '', ylim=(0, 1.04))
        if col_idx == 1:
            axs[1, col_idx].legend(fontsize=8, ncol=2, frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(PAPER_FIGS / 'schema_fig9.png', dpi=300)
    plt.close(fig)

    # Preserve explicit provenance for the compact data and additional teaching replay.
    inputs=[RESULTS_DIR/'run_manifest.json',RESULTS_DIR/'evidence.json',RESULTS_DIR/'curve_rmse.csv',
            DATA/'paper_reference.json',DATA/'base_patterns.json',
            *sorted(RESULTS_DIR.glob('seed_*/results.json')),*sorted((RESULTS_DIR/'seed_000').glob('*.npz'))]
    sources=[Path(__file__),Path(__file__).with_name('model.py'),Path(__file__).with_name('materials.py'),
             Path(__file__).with_name('audit_results.py'),Path(__file__).with_name('run_all.py'),
             *[ROOT/'website'/name for name in ('schema_reproduction.html','schema_consistent_learning.js',
                'schema_consistent_learning.css','paper_navigation.js','book_theme.css','semantic_memory.css',
                'rogers_explorers.css','temporal_context.css','sketch_controls.js','sketch_controls.css')]]
    def hashes(paths):
        return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    record={'hash_algorithm':'raw_bytes_sha256','source_sha256':hashes(sources),'input_sha256':hashes(inputs),
            'output_sha256':hashes([WEBSITE_JS,*sorted(PAPER_FIGS.glob('schema_*.png'))]),
            'numpy':np.__version__,'matplotlib':matplotlib.__version__,
            'provenance':payload['provenance'],'status':'complete'}
    (RESULTS_DIR/'website_manifest.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({
        'schema_data_js_bytes': WEBSITE_JS.stat().st_size,
        'paper_figures': [p.name for p in sorted(PAPER_FIGS.glob('schema_*.png'))],
    }))


if __name__ == '__main__':
    build_data_and_figures()
