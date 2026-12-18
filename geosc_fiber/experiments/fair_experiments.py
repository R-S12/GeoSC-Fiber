"""Prepare, run and report the v3.1 ablations and two external comparison protocols."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image

from ..evaluation.evaluation import evaluate, test_fingerprint
from .experiments import ARCHITECTURE_CASES, EXTERNAL
from ..segmentation.losses import normalize_loss_config
from ..segmentation.refinement import normalize_refinement_config
from ..run import config_load, external, run_cases
from ..shared import read_manifest, sha, write_csv, write_json

DIRECT = ('kmeans_direct', 'maskcut_direct', 'hybrid_direct')
LOSS = ('coarse_bce_dice', 'seeds_only', 'graph')
FUSION = ('consensus_only', 'no_neighborhood', 'fixed_patch')
SEMANTIC = ('stego', 'u2seg')
STAGES = {
    'core': ('pseudo', 'refine', 'train', 'predict', 'evaluate'),
    'loss': ('pseudo', 'refine', 'train', 'predict', 'evaluate'),
    'fusion': ('pseudo', 'refine', 'train', 'predict', 'evaluate'),
    'direct': ('features', 'predict', 'evaluate'),
    'transfer': ('mapping', 'check', 'predict', 'evaluate'),
    'shared': ('pseudo', 'refine', 'train', 'predict', 'evaluate'),
}
METRICS = ('miou', 'iou_fg', 'dice', 'precision', 'recall', 'boundary_f1', 'hd95_px', 'assd_px')


def _absolute(value, parent):
    return str((parent / Path(value)).resolve())


def prepare(config_path, out_dir, seeds, test_sem_manual_csv=None):
    source = Path(config_path).resolve()
    base = config_load(source)
    out = Path(out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a new study directory: {out}')
    for key in ('output_root', 'features_dir', 'pseudo_root'):
        if base.get(key) and out.is_relative_to(Path(base[key]).resolve()):
            raise ValueError('Place the study outside previous output, pseudo and feature folders')
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError('Provide unique nonnegative seeds')
    loss = normalize_loss_config(base.get('loss'))
    refinement = normalize_refinement_config(base.get('refinement'))
    if loss['name'] != 'partition_refine' or loss['soft_weight'] <= 0 or refinement['method'] != 'seed_mean':
        raise ValueError('Use your complete config_mean.json with seed_mean and a positive soft loss weight')
    rows = read_manifest(base['manifest'])
    if {row['split'] for row in rows} != {'train', 'test'}:
        raise ValueError('Expected both unlabeled train and annotated test images')
    fraction = refinement['exclude_bottom_fraction']
    if fraction:
        for row in rows:
            if not row.get('roi_path'):
                raise ValueError('Encode the same footer exclusion in the manifest ROI for all study arms')
            with Image.open(row['roi_path']) as roi:
                cutoff = math.ceil(roi.height * (1 - fraction))
                if np.asarray(roi.convert('L'))[cutoff:].any():
                    raise ValueError(f"{row['image_id']}: manifest ROI still includes the configured excluded footer")

    selection = dict(base.get('selection', {}))
    if (selection.get('disagreement_policy', 'scored') != 'scored'
            or selection.get('max_background_fraction', .65) >= 1):
        raise ValueError('The complete model must use scoring and neighborhood screening')
    routed = bool(base.get('sem_scale', {}).get('enabled'))
    if routed and selection.get('routed_threshold_mode', 'background_patch_mean') != 'background_patch_mean':
        raise ValueError('The complete routed model must use the agreed-background mean threshold')
    if not routed and selection.get('threshold_mode') != 'background_patch_mean':
        raise ValueError('The complete model must use the agreed-background mean threshold')
    for key in ('pseudo_root', 'reuse_pseudo_readonly', 'pseudo_source_snapshot'):
        base.pop(key, None)
    learning_rates = {**base.get('learning_rates', {})}
    learning_rates['unet'] = learning_rates.get('decoderfpn', base.get('learning_rate', .001))
    base['learning_rates'] = learning_rates
    for name, value in base.get('model_paths', {}).items():
        if value:
            base['model_paths'][name] = _absolute(value, source.parent)
    for method, options in base.get('external', {}).items():
        for key in ('repo', 'checkpoint', 'config', 'mapping', 'vote_models'):
            if options.get(key):
                options[key] = _absolute(options[key], source.parent)
        interpreter = options.get('python')
        if interpreter and ('/' in interpreter or '\\' in interpreter):
            options['python'] = _absolute(interpreter, source.parent)
        if method in SEMANTIC and not options.get('mapping'):
            options['mapping'] = str(out / 'mappings' / method / 'mapping.json')
    base.update(output_root=str(out / 'core'), loss=loss, refinement=refinement)
    configs = {'core': base,
               'direct': {**base, 'output_root': str(out / 'direct'), 'features_dir': str(out / 'features_test')}}
    if test_sem_manual_csv:
        if not routed:
            raise ValueError('--test-sem-manual-csv requires an enabled SEM scale route')
        configs['direct']['sem_scale'] = {**base['sem_scale'], 'manual_csv': str(Path(test_sem_manual_csv).resolve())}
    coarse_loss = dict(name='bce_dice', use_valid_roi=True, exclude_bottom_fraction=fraction)
    for name, options in {
        'coarse_bce_dice': {'loss': coarse_loss},
        'seeds_only': {'loss': {**loss, 'soft_weight': 0}},
        'graph': {'refinement': {**refinement, 'method': 'graph'}},
    }.items():
        configs[name] = {**base, **options, 'output_root': str(out / name),
                         'pseudo_root': str(out / 'core' / 'pseudo')}
    fixed_key = 'routed_threshold_mode' if routed else 'threshold_mode'
    for name, options in {
        'consensus_only': {'disagreement_policy': 'consensus_only'},
        'no_neighborhood': {'max_background_fraction': 1.0},
        'fixed_patch': {fixed_key: 'fixed_patch'},
    }.items():
        configs[name] = {**base, 'selection': {**selection, **options}, 'output_root': str(out / name)}
    hashes = {}
    for name, config in configs.items():
        path = out / f'config_{name}.json'
        write_json(path, config)
        hashes[name] = sha(path)
    plan = out / 'plan.json'
    write_json(plan, dict(seeds=seeds, source_config=str(source), source_config_sha256=sha(source),
                          manifest_sha256=sha(base['manifest']), configs=hashes,
                          n_train=sum(r['split']=='train' for r in rows), n_test=sum(r['split']=='test' for r in rows)))
    print(f'Study plan: {plan}', flush=True)
    return plan


def _load_plan(path):
    path = Path(path).resolve()
    plan = json.loads(path.read_text(encoding='utf-8'))
    configs = {}
    for name, expected in plan['configs'].items():
        config_path = path.parent / f'config_{name}.json'
        if sha(config_path) != expected:
            raise ValueError(f'Generated config changed: {config_path}. Prepare a new study for changed settings.')
        configs[name] = config_load(config_path)
    if sha(configs['core']['manifest']) != plan['manifest_sha256']:
        raise ValueError('Split manifest changed. Prepare a new study.')
    return plan, configs


def run(plan_path, section, stages=None, methods=None, seeds=None):
    plan, configs = _load_plan(plan_path)
    base = configs['core']
    if seeds is None:
        seeds = plan['seeds']
    elif not seeds or len(set(seeds)) != len(seeds) or not set(seeds).issubset(plan['seeds']):
        raise ValueError('Requested seeds must be a unique subset of the study plan')
    default = STAGES[section]
    stages = tuple(stages) if stages is not None else tuple(s for s in default if s != 'check')
    if not stages or tuple(s for s in default if s in stages) != stages:
        raise ValueError(f'{section} expects stages in this order: {",".join(default)}')
    if methods is not None and (section != 'transfer' or len(set(methods)) != len(methods)):
        raise ValueError('--methods is only for transfer and may not contain duplicates')
    if section == 'core':
        run_cases(base, ARCHITECTURE_CASES, seeds, stages)
    elif section in ('loss', 'fusion'):
        for name in LOSS if section == 'loss' else FUSION:
            arm_stages = tuple(s for s in stages if s != 'refine' or name != 'coarse_bce_dice')
            if arm_stages:
                run_cases(configs[name], ['geosc'], seeds, arm_stages)
    elif section == 'direct':
        config = configs['direct']
        if 'features' in stages:
            from ..pseudo_masks.pseudo import cache_features
            cache_features(config['manifest'], config['features_dir'], config['dino_repo'], config['dino_weights'],
                           config.get('device', 'cuda'), config.get('feature_size', 448), 'test', config.get('sem_scale'))
        inference = tuple(s for s in stages if s != 'features')
        if inference:
            run_cases(config, DIRECT, seeds, inference)
    elif section == 'transfer':
        _run_transfer(base, plan['seeds'][0], stages, methods or EXTERNAL)
    else:
        from .distill_external import run as distill
        from ..segmentation.train import resolve_checkpoint
        for seed in seeds:
            if set(stages) & {'train', 'predict', 'evaluate'}:
                full = Path(base['output_root']) / 'results' / 'geosc' / f'seed_{seed}' / 'training'
                if not (full / 'run_config.json').is_file():
                    raise ValueError(f'Run the GeoSC core group first for seed {seed}')
                resolve_checkpoint(full, base['manifest'], require_best=True)
            distill(base, 'votecut', seed, stages)


def _run_transfer(config, seed, stages, methods):
    from .distill_external import _external_options, fit_external_mapping, verify_external_run
    for method in methods:
        case = Path(config['output_root']) / 'results' / method / f'seed_{seed}'
        pred = case / 'predictions'
        options = _external_options(config, method, pred, 'test')
        if options.fit_mapping:
            raise ValueError('Use the separate training-only mapping stage')
        if method in SEMANTIC:
            if options.foreground_ids or not options.mapping:
                raise ValueError(f'{method}: the formal comparison requires a train-fitted mapping, not foreground_ids')
            mapping = Path(options.mapping)
            if 'mapping' in stages or 'predict' in stages:
                auto = Path(config['output_root']).parent / 'mappings' / method / 'mapping.json'
                if mapping == auto or not mapping.is_file():
                    if mapping.name != 'mapping.json':
                        raise ValueError(f'Missing mapping file {mapping}; omit mapping in the source config to fit it automatically')
                    fit_external_mapping(config, method, mapping.parent)
        if 'check' in stages:
            external(config, method, seed, check=True)
        if 'predict' in stages and not pred.exists():
            external(config, method, seed)
        if 'predict' in stages or 'evaluate' in stages:
            masks = verify_external_run(config, method, pred, split='test')
            if 'evaluate' in stages:
                evaluate(config['manifest'], masks, case / 'evaluation', method, seed)


def report(plan_path):
    plan, configs = _load_plan(plan_path)
    seeds = plan['seeds']
    base = configs['core']
    manifest = base['manifest']
    test = [r for r in read_manifest(manifest) if r['split'] == 'test']
    fingerprint = test_fingerprint(manifest, test)

    def row(arm, case, config_name, wanted):
        root = Path(configs[config_name]['output_root']) / 'results' / case
        runs = []
        for seed in wanted:
            evaluation = root / f'seed_{seed}' / 'evaluation'
            path = evaluation / 'summary.json'
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding='utf-8'))
            conf = data['configuration']
            if (data.get('test_fingerprint') != fingerprint or data['n_images'] != len(test)
                    or data['missing_predictions'] or conf['model'] != case or str(conf['seed']) != str(seed)
                    or data.get('per_image_metrics_sha256') != sha(evaluation / 'per_image_metrics.csv')):
                raise ValueError(f'Invalid or stale evaluation: {path}; rerun evaluate')
            runs.append(data['macro_image'])
        complete = len(runs) == len(wanted)
        result = dict(arm=arm, n_test=len(test), runs_expected=len(wanted), runs_complete=len(runs),
                      status='complete' if complete else 'partial' if runs else 'pending')
        for metric in METRICS:
            values = [run[metric] for run in runs if run[metric] is not None]
            result[metric+'_mean'] = mean(values) if complete and len(values)==len(runs) else ''
            result[metric+'_seed_sd'] = stdev(values) if complete and len(values)==len(runs) and len(values)>1 else ''
        return result

    destination = Path(plan_path).resolve().parent / 'tables'
    core = [row(case, case, 'core', seeds) for case in ARCHITECTURE_CASES]
    ablation = core + [row(case, case, 'direct', seeds) for case in DIRECT] + [
        row(name, 'geosc', name, seeds) for name in (*LOSS, *FUSION)]
    transfer = [
        {**core[0], 'protocol': 'target_pseudo_label_training'}, *(
            {**row(method, method, 'core', seeds[:1]), 'protocol': (
                'official_pseudo_mask_transfer' if method == 'votecut' else
                'official_weights_with_unlabeled_mapping' if method in SEMANTIC else 'official_weights_transfer')}
            for method in EXTERNAL)]
    shared = [
        {**core[0], 'pseudo_label_source': 'GeoSC fusion'},
        {**row('votecut_target_fpn', 'votecut_target_fpn', 'core', seeds), 'pseudo_label_source': 'official VoteCut'}]
    write_csv(destination/'ablation.csv', ablation)
    write_csv(destination/'external_transfer.csv', transfer)
    write_csv(destination/'shared_decoder.csv', shared)
    print(f'Fair comparison tables: {destination}', flush=True)
    return destination


def _seeds(value):
    return [int(item) for item in value.split(',')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--config', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--seeds', type=_seeds, default=[13])
    p.add_argument('--test-sem-manual-csv')
    p = commands.add_parser('run')
    p.add_argument('--plan', required=True)
    p.add_argument('--section', required=True, choices=STAGES)
    p.add_argument('--stages', type=lambda value: value.split(','))
    p.add_argument('--methods', nargs='+', choices=EXTERNAL)
    p.add_argument('--seeds', type=_seeds)
    p = commands.add_parser('report')
    p.add_argument('--plan', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            prepare(args.config, args.out_dir, args.seeds, args.test_sem_manual_csv)
        elif args.command == 'run':
            run(args.plan, args.section, args.stages, args.methods, args.seeds)
        else:
            report(args.plan)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f'Fair comparison stopped: {error}\n')


if __name__ == '__main__':
    main()
