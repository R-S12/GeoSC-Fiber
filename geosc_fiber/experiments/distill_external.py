"""Controlled target-domain pseudo-label distillation, explicitly an adaptation.

Runs each real official model on unannotated TRAIN images, then learns the same
source-aligned UNet+DecoderFPN. This is not native retraining of the official
method and must be reported as METHOD + shared DecoderFPN distillation.
"""
import argparse
import json
from pathlib import Path
try:
    from ..shared import read_manifest, write_json, sha
    from ..run import config_load, external, external_command
    from ..segmentation.train import BEST_SELECTION, fit, predict, resolve_checkpoint, verify_test_predictions
    from ..evaluation.evaluation import evaluate, aggregate
    from .experiments import EXTERNAL
    from .external_models import parse_arguments, read_mapping
    from ..segmentation.losses import normalize_loss_config
    from ..segmentation.refinement import make_cache, normalize_refinement_config, verify_cache
    from ..segmentation.train_visualization import export_training_predictions
except ImportError:
    from shared import read_manifest, write_json, sha
    from run import config_load, external, external_command
    from train import BEST_SELECTION, fit, predict, resolve_checkpoint, verify_test_predictions
    from evaluation import evaluate, aggregate
    from experiments import EXTERNAL
    from external_models import parse_arguments, read_mapping
    from losses import normalize_loss_config
    from refinement import make_cache, normalize_refinement_config, verify_cache
    from train_visualization import export_training_predictions


def _external_options(c, method, out_dir, split):
    options = parse_arguments(external_command(c, method, split, out_dir)[2:])
    if (options.method != method or options.split != split
            or Path(options.manifest).resolve() != Path(c['manifest']).resolve()
            or Path(options.out_dir).resolve() != Path(out_dir).resolve()
            or options.check_only):
        raise ValueError('External arguments must not override the method, split, manifest or output')
    if method == 'votecut' and options.allow_reduced_vote:
        raise ValueError('The formal VoteCut comparison requires all six official backbones')
    return options


def verify_external_run(c, method, out_dir, split='test'):
    """Return the verified mask folder or the output from train-only mapping."""
    out = Path(out_dir)
    options = _external_options(c, method, out, split)
    info = json.loads((out/'run_manifest.json').read_text(encoding='utf-8'))
    ids = {row['image_id'] for row in read_manifest(c['manifest']) if row['split'] == split}
    if not ids:
        raise ValueError(f'No {split} images available for {method}')
    expected = {
        key: value for key, value in vars(options).items()
        if key not in {'manifest', 'out_dir', 'check_only', 'keep_going', 'python'}
    }
    for key in ('checkpoint', 'config', 'mapping', 'vote_models'):
        value = getattr(options, key)
        expected[key+'_sha256'] = sha(value) if value else None
    expected.update(status='complete', manifest_sha256=sha(c['manifest']), reference_masks_read=False)
    if any(info.get(key) != value for key, value in expected.items()) or set(info.get('image_ids', [])) != ids:
        raise ValueError(f'Incomplete or mismatched external run: {out}. Use a fresh experiment directory.')
    if options.fit_mapping:
        mapping = out/'mapping.json'
        if info.get('generated_mapping_sha256') != sha(mapping):
            raise ValueError(f'Foreground mapping changed after fitting: {mapping}')
        options.mapping = str(mapping)
        read_mapping(options)
        recorded = json.loads(mapping.read_text(encoding='utf-8'))
        if recorded.get('fit_manifest_sha256') != sha(c['manifest']):
            raise ValueError(f'Foreground mapping does not match the train manifest: {mapping}')
        return mapping
    if options.mapping:
        mapping = json.loads(Path(options.mapping).read_text(encoding='utf-8-sig'))
        if mapping.get('fit_manifest_sha256') != sha(c['manifest']):
            raise ValueError('Use a foreground mapping fitted on the training portion of this experiment manifest')
    folder = out/'masks'
    hashes = info.get('mask_sha256_by_image', {})
    if set(hashes) != ids:
        raise ValueError(f'External masks do not cover exactly the recorded {split} images: {folder}')
    for iid, digest in hashes.items():
        mask = folder/(iid+'.png')
        if not mask.is_file() or sha(mask) != digest:
            raise ValueError(f'Missing or changed external prediction: {mask}')
    return folder


def fit_external_mapping(c, method, out_dir):
    """Fit or reuse a semantic foreground mapping using only unannotated train."""
    if method not in {'stego', 'u2seg'}:
        raise ValueError('Foreground mapping applies to STEGO or U2Seg')
    out = Path(out_dir)
    options = {**c['external'][method]}
    options.pop('mapping', None)
    options.pop('foreground_ids', None)
    options['arguments'] = [*options.get('arguments', []), '--fit-mapping']
    fit_config = {**c, 'external': {**c['external'], method: options}}
    _external_options(fit_config, method, out, 'train')
    if not (out/'run_manifest.json').is_file():
        external(fit_config, method, 13, split='train', out_override=out)
    return verify_external_run(fit_config, method, out, split='train')


def _shared_protocol(c, seed):
    model = 'decoderfpn'
    local_model = c.get('model_paths', {}).get(model)
    loss = normalize_loss_config(c.get('loss'))
    protocol = dict(model=model, seed=seed, epochs=c.get('epochs', 30), batch_size=c.get('batch_size', 4),
                    input_size=c.get('input_size', 512), base_channels=c.get('base_channels', 32),
                    learning_rate=c.get('learning_rates', {}).get(model, c.get('learning_rate', .001)),
                    local_model=str(local_model) if local_model else None, pretrained=bool(local_model),
                    manifest_sha256=sha(c['manifest']), loss=loss, checkpoint_selection=BEST_SELECTION)
    if loss['name'] == 'partition_refine':
        protocol['refinement'] = normalize_refinement_config(c.get('refinement'))
    return protocol


def _check_training(folder, manifest, expected):
    saved = json.loads((folder/'run_config.json').read_text(encoding='utf-8'))
    differing = [key for key, value in expected.items() if saved.get(key) != value]
    if differing:
        raise ValueError(f'Training protocol differs for {folder}: {", ".join(differing)}. Use matching settings or a new output directory.')
    return resolve_checkpoint(folder, manifest, require_best=True)


def run(c, method, seed, stages):
    manifest = c['manifest']
    root = Path(c['output_root'])
    out = root/'results'/(method+'_target_fpn')/f'seed_{seed}'
    training = out/'training'
    device = c.get('device', 'cuda')
    threshold = c.get('threshold', .5)
    if set(stages) == {'visualize_train'}:
        saved = json.loads((training/'run_config.json').read_text(encoding='utf-8'))
        loss = normalize_loss_config(c.get('loss'))
        if (normalize_loss_config(saved.get('loss')) != loss or (loss['name'] == 'partition_refine'
                and normalize_refinement_config(saved.get('refinement')) != normalize_refinement_config(c.get('refinement')))):
            raise ValueError('Distilled checkpoint used different supervision settings')
        return export_training_predictions(manifest, training, out/'train_predictions',
                                           device=device, threshold=threshold,
                                           expected_model='decoderfpn', expected_seed=seed)

    protocol = _shared_protocol(c, seed)
    if 'refine' in stages and 'refinement' not in protocol:
        raise ValueError('refine requires loss.name=partition_refine')
    native_training = root/'results'/'geosc'/f'seed_{seed}'/'training'
    if (native_training/'run_config.json').is_file():
        _check_training(native_training, manifest, protocol)
    teacher = root/'teachers'/method/'train'
    options = _external_options(c, method, teacher, 'train')
    if options.fit_mapping:
        raise ValueError('Freeze foreground mapping before exporting teacher masks')
    if 'pseudo' in stages and not (teacher/'run_manifest.json').is_file():
        external(c, method, seed, split='train', out_override=teacher)
    masks = verify_external_run(c, method, teacher, 'train')
    teacher_run = teacher/'run_manifest.json'
    teacher_info = json.loads(teacher_run.read_text(encoding='utf-8'))
    pseudo_metadata = teacher/'pseudo_metadata.json'
    metadata = dict(split='train', complete=True, manifest_sha256=protocol['manifest_sha256'],
                    image_ids=teacher_info['image_ids'], method=method,
                    rule_version='official_external_teacher_shared_decoderfpn_v1',
                    teacher_run_sha256=sha(teacher_run), evaluation_labels_read=False)
    if pseudo_metadata.is_file():
        if json.loads(pseudo_metadata.read_text(encoding='utf-8')) != metadata:
            raise ValueError('Teacher metadata changed. Use a new output directory.')
    else:
        write_json(pseudo_metadata, metadata)
    expected = {**protocol, 'pseudo_metadata_sha256': sha(pseudo_metadata)}
    supervision = None
    if 'refinement' in protocol and set(stages) & {'refine', 'train', 'predict', 'evaluate', 'visualize_train'}:
        # The same teacher masks and refinement settings feed every student seed.
        supervision = teacher/'supervision'
        if set(stages) & {'refine', 'train'}:
            make_cache(manifest, masks, supervision, protocol['refinement'])
        verify_cache(manifest, masks, supervision, protocol['refinement'])
        expected['supervision_metadata_sha256'] = sha(supervision/'metadata.json')
    if 'train' in stages and not (training/'run_config.json').is_file():
        fit(manifest, masks, training, model_name=protocol['model'], seed=seed, epochs=protocol['epochs'],
            batch_size=protocol['batch_size'], size=protocol['input_size'], base_channels=protocol['base_channels'],
            lr=protocol['learning_rate'], device=device, local_model=protocol['local_model'], pretrained=protocol['pretrained'],
            loss=protocol['loss'], refinement=protocol.get('refinement'), supervision_dir=supervision)
    if set(stages) & {'train', 'predict', 'evaluate', 'visualize_train'}:
        checkpoint = _check_training(training, manifest, expected)
    if set(stages) & {'train', 'visualize_train'}:
        export_training_predictions(manifest, training, out/'train_predictions',
                                    device=device, threshold=threshold, expected_model=protocol['model'], expected_seed=seed)
    if 'predict' in stages and not (out/'predictions'/'results_manifest.json').is_file():
        predict(manifest, checkpoint, out/'predictions', device, threshold=threshold)
    if set(stages) & {'predict', 'evaluate'}:
        predictions = verify_test_predictions(manifest, checkpoint, out/'predictions', threshold)
    if 'evaluate' in stages:
        evaluate(manifest, predictions, out/'evaluation', method+'_target_fpn', seed)
        aggregate(root/'results', root/'tables')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',required=True); p.add_argument('--method',choices=EXTERNAL,required=True)
    p.add_argument('--seed',type=int,default=13); p.add_argument('--stages',default='pseudo,train,predict,evaluate')
    a=p.parse_args(); stages=a.stages.split(',')
    if not set(stages)<={'pseudo','refine','train','predict','evaluate','visualize_train'}: p.error('Invalid stage')
    run(config_load(a.config),a.method,a.seed,stages)
if __name__=='__main__': main()
