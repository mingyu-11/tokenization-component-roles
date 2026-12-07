"""Build 9-run-mean CSVs for 4 architectures from the per-run probing results.

For each architecture, produces:
    {arch}_classification_9run.csv
    {arch}_controls_9run.csv

Each CSV has columns: dataset, layer, <task1>, <task2>, ...
Each cell = mean accuracy across 9 runs (3 model seeds * 3 probe seeds).

Inputs (Appendix F): by default the shipped per-run files, Solar rows included:
results/01_patchtst_main/patchtst_3x3_probing_perrun.csv, results/02_patchtst_noattn/
noattn_ablated_probing_perrun.csv, results/04_itransformer/itransformer_3x3_probing_perrun.csv and
results/05_cats/cats_3x3_probing_perrun.csv. With PROBING_RESULTS_ROOT set, the per-dataset JSONs that the probing drivers
write instead, in <root>/PatchTST_supervised/results, <root>/iTransformer/results and <root>/CATS/results.
Output folder: SELECTIVITY_DIR (default results/09_probe_diagnostics/selectivity). Nothing is written
unless runs are found for every architecture.
"""
import csv
import json
import os
import sys
import numpy as np
import pandas as pd
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, '..', '..', '..', 'results')
if 'PROBING_RESULTS_ROOT' in os.environ:
    _root = os.environ['PROBING_RESULTS_ROOT']
    SOURCES = {'PatchTST': [os.path.join(_root, 'PatchTST_supervised', 'results')],
               'iTransformer': [os.path.join(_root, 'iTransformer', 'results')],
               'CATS': [os.path.join(_root, 'CATS', 'results')]}
else:
    SOURCES = None
# shipped per-run files: (files, model-seed column); one row per (dataset, model seed, probe seed, probing point)
PERRUN = {
    'patchtst': ([os.path.join(RESULTS, '01_patchtst_main', 'patchtst_3x3_probing_perrun.csv')], 'model_seed'),
    'patchtst_noattn': ([os.path.join(RESULTS, '02_patchtst_noattn', 'noattn_ablated_probing_perrun.csv')],
                        'model_seed'),
    'itransformer': ([os.path.join(RESULTS, '04_itransformer', 'itransformer_3x3_probing_perrun.csv')], 'model_seed'),
    'cats': ([os.path.join(RESULTS, '05_cats', 'cats_3x3_probing_perrun.csv')], 'model_seed'),
}
OUT_DIR = os.environ.get('SELECTIVITY_DIR', os.path.join(RESULTS, '09_probe_diagnostics', 'selectivity'))


def find_input(model, name):
    """Path of the input file `name` in the folders of `model`, or None."""
    for d in SOURCES[model]:
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return None

DATASETS = ['ETTm1','ETTm2','ETTh1','ETTh2','Weather','Electricity','Solar','Traffic','Exchange']

# ---- Per-architecture loaders ----
# Each loader returns a list of (model_seed, probe_seed, cls_dict, ctrl_dict)
# where cls_dict/ctrl_dict are flattened: {(layer, task): value}.

def load_patchtst(arch_prefix, dataset):
    """patchtst_{ds}_3x3.json or patchtst_noattn_{ds}_3x3.json.
    Structure: {model_42, model_123, model_456}->{probe_42,probe_123,probe_456}
               ->{classification|controls}->{'layer|task': val}
    """
    path = find_input('PatchTST', f"{arch_prefix}_{dataset}_3x3.json")
    if path is None:
        return []
    with open(path) as f:
        d = json.load(f)
    runs = []
    for ms_key in ['model_42','model_123','model_456']:
        if ms_key not in d: continue
        ms = int(ms_key.split('_')[1])
        for ps_key in ['probe_42','probe_123','probe_456']:
            if ps_key not in d[ms_key]: continue
            ps = int(ps_key.split('_')[1])
            cls_raw = d[ms_key][ps_key].get('classification', {})
            ctr_raw = d[ms_key][ps_key].get('controls', {})
            cls = {}
            for k, v in cls_raw.items():
                if '|' in k:
                    layer, task = k.split('|', 1)
                    cls[(layer, task)] = v
            ctr = {}
            for k, v in ctr_raw.items():
                if '|' in k:
                    layer, task = k.split('|', 1)
                    ctr[(layer, task)] = v
            runs.append((ms, ps, cls, ctr))
    return runs

def load_itransformer(dataset):
    """itransformer_{ds}_cs{42,123,456}_probing.json
    Structure: {'42','123','456'} -> {'classification'|'controls'} -> {layer: {task: val}}
    cs in filename = model seed; inner key = probe seed.
    """
    runs = []
    for cs in [42, 123, 456]:
        path = find_input('iTransformer', f"itransformer_{dataset}_cs{cs}_probing.json")
        if path is None:
            continue
        with open(path) as f:
            d = json.load(f)
        for ps_str in ['42','123','456']:
            if ps_str not in d: continue
            ps = int(ps_str)
            cls_nested = d[ps_str].get('classification', {})
            ctr_nested = d[ps_str].get('controls', {})
            cls = {(layer, task): v
                   for layer, tasks in cls_nested.items()
                   for task, v in tasks.items()}
            ctr = {(layer, task): v
                   for layer, tasks in ctr_nested.items()
                   for task, v in tasks.items()}
            runs.append((cs, ps, cls, ctr))
    return runs

def load_cats(dataset):
    """cats_{ds}_cs{42,123,456}_probing_3x3.json
    Same structure as iTransformer (nested layer->task).
    """
    runs = []
    for cs in [42, 123, 456]:
        path = find_input('CATS', f"cats_{dataset}_cs{cs}_probing_3x3.json")
        if path is None:
            continue
        with open(path) as f:
            d = json.load(f)
        for ps_str in ['42','123','456']:
            if ps_str not in d: continue
            ps = int(ps_str)
            cls_nested = d[ps_str].get('classification', {})
            ctr_nested = d[ps_str].get('controls', {})
            cls = {(layer, task): v
                   for layer, tasks in cls_nested.items()
                   for task, v in tasks.items()}
            ctr = {(layer, task): v
                   for layer, tasks in ctr_nested.items()
                   for task, v in tasks.items()}
            runs.append((cs, ps, cls, ctr))
    return runs

_ROWS = {}
META_COLS = {'dataset', 'model_seed', 'ckpt_seed', 'probe_seed', 'layer', 'side'}
SEED_ORDER = {42: 0, 123: 1, 456: 2}


def load_perrun(arch, dataset):
    """Runs of `dataset` from the shipped per-run files (one column per task). The regression columns
    (reg_*) are left out and control_* columns are the controls; the runs come in the order of the drivers'
    JSONs (model seed, then probe seed), so the 9-run means are those of the JSON inputs."""
    files, seed_col = PERRUN[arch]
    runs = {}
    for path in files:
        if path not in _ROWS:
            with open(path, newline='') as f:
                _ROWS[path] = list(csv.DictReader(f))
        for r in _ROWS[path]:
            if r['dataset'] != dataset:
                continue
            cls, ctr = runs.setdefault((int(r[seed_col]), int(r['probe_seed'])), ({}, {}))
            for task, v in r.items():
                if task in META_COLS or task.startswith('reg_') or v in ('', None):
                    continue
                (ctr if task.startswith('control') else cls)[(r['layer'], task)] = float(v)
    return [(ms, ps, cls, ctr) for (ms, ps), (cls, ctr)
            in sorted(runs.items(), key=lambda kv: (SEED_ORDER[kv[0][0]], SEED_ORDER[kv[0][1]]))]


if SOURCES is None:
    ARCH_LOADERS = {arch: (lambda ds, a=arch: load_perrun(a, ds)) for arch in PERRUN}
else:
    ARCH_LOADERS = {
        'patchtst':         lambda ds: load_patchtst('patchtst', ds),
        'patchtst_noattn':  lambda ds: load_patchtst('patchtst_noattn', ds),
        'itransformer':     load_itransformer,
        'cats':             load_cats,
    }

# ---- Build per-architecture CSV ----
def build_arch_csv(arch, datasets):
    """For an architecture, aggregate 9-run mean for each (dataset, layer, task)."""
    cls_rows = []   # list of dicts
    ctr_rows = []
    diag = {}        # diag[ds] = (n_runs, n_layers, n_tasks)
    for ds in datasets:
        runs = ARCH_LOADERS[arch](ds)
        if not runs:
            print(f"  [skip] {arch}/{ds}: no runs")
            continue
        # Collect all layers and tasks
        layers = set()
        cls_tasks = set()
        ctr_tasks = set()
        for _, _, cls, ctr in runs:
            for (layer, task) in cls:
                layers.add(layer); cls_tasks.add(task)
            for (layer, task) in ctr:
                layers.add(layer); ctr_tasks.add(task)
        # Order layers: embed first, then 1a/1b/2a/2b/...; norm/extra last
        def layer_sort_key(L):
            if L == 'embed': return (-1, '')
            if L == 'norm':  return (999, '')
            if len(L) >= 2 and L[0].isdigit():
                # e.g. 1a_attn → (1, 'a_attn')
                return (int(L[0]), L[1:])
            return (998, L)
        layers_ordered = sorted(layers, key=layer_sort_key)
        cls_tasks_ordered = sorted(cls_tasks)
        ctr_tasks_ordered = sorted(ctr_tasks)

        # 9-run mean per (layer, task)
        for layer in layers_ordered:
            row = {'dataset': ds, 'layer': layer}
            for task in cls_tasks_ordered:
                vals = [cls.get((layer, task)) for _,_,cls,_ in runs]
                vals = [v for v in vals if v is not None]
                row[task] = round(np.mean(vals), 3) if vals else np.nan
            cls_rows.append(row)

            row_c = {'dataset': ds, 'layer': layer}
            for task in ctr_tasks_ordered:
                vals = [ctr.get((layer, task)) for _,_,_,ctr in runs]
                vals = [v for v in vals if v is not None]
                row_c[task] = round(np.mean(vals), 3) if vals else np.nan
            ctr_rows.append(row_c)

        diag[ds] = (len(runs), len(layers_ordered), len(cls_tasks_ordered))

    cls_df = pd.DataFrame(cls_rows)
    ctr_df = pd.DataFrame(ctr_rows)
    return cls_df, ctr_df, diag

# ---- Main ----
def main():
    built = {}
    for arch in ARCH_LOADERS:
        print(f"=== {arch} ===")
        built[arch] = build_arch_csv(arch, DATASETS)
    missing = [arch for arch, (cls_df, _, _) in built.items() if cls_df.empty]
    if missing:
        searched = SOURCES or {a: f for a, (f, _) in PERRUN.items()}
        sys.exit(f"no probing runs found for {', '.join(missing)} (searched {searched}); nothing written")
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"\nOutput dir: {OUT_DIR}\n")
    summary = []
    for arch, (cls_df, ctr_df, diag) in built.items():
        print(f"=== {arch} ===")
        cls_path = os.path.join(OUT_DIR, f"{arch}_classification_9run.csv")
        ctr_path = os.path.join(OUT_DIR, f"{arch}_controls_9run.csv")
        cls_df.to_csv(cls_path, index=False)
        ctr_df.to_csv(ctr_path, index=False)
        print(f"  → {cls_path}: {len(cls_df)} rows, {len(cls_df.columns)-2} tasks")
        print(f"  → {ctr_path}: {len(ctr_df)} rows, {len(ctr_df.columns)-2} ctrl tasks")
        print(f"  per-dataset: {diag}")
        for ds, (nr, nl, nt) in diag.items():
            summary.append((arch, ds, nr, nl, nt))
        print()
    # Final summary
    print("=== Summary table ===")
    print(f"{'arch':20s} {'dataset':12s} {'#runs':>6s} {'#layers':>8s} {'#tasks':>8s}")
    for arch, ds, nr, nl, nt in summary:
        print(f"{arch:20s} {ds:12s} {nr:6d} {nl:8d} {nt:8d}")

if __name__ == '__main__':
    main()
