"""Export training-image previews from a verified completed best checkpoint."""
import json
from pathlib import Path

from PIL import Image

try:
    from ..shared import read_manifest, sha, write_json
    from .train import predict, resolve_checkpoint
except ImportError:
    from shared import read_manifest, sha, write_json
    from train import predict, resolve_checkpoint


def _artifacts(folder, rows, checkpoint, manifest, threshold):
    """Check prediction provenance and every exported image before marking complete."""
    report = json.loads((folder / 'results_manifest.json').read_text(encoding='utf-8'))
    expected = dict(complete=True, split='train', manifest_sha256=sha(manifest),
                    checkpoint_sha256=sha(checkpoint), threshold=threshold,
                    manual_reference_masks_read=False)
    records = report.get('images', [])
    ids = {r['image_id'] for r in rows}
    if (any(report.get(k) != v for k, v in expected.items()) or len(records) != len(ids)
            or {r['image_id'] for r in records} != ids):
        raise ValueError('Training prediction provenance or image IDs differ from this run')
    hashes = {}
    for row in rows:
        iid = row['image_id']
        record = next(r for r in records if r['image_id'] == iid)
        with Image.open(row['image_path']) as image:
            original_size = image.size
        mask = folder / 'masks' / (iid + '.png')
        if record.get('mask_sha256') != sha(mask):
            raise ValueError(f'Changed training prediction mask: {mask}')
        paths = [mask] + [folder / 'final_results' / iid / filename for filename in
                          ('segmentation_mask.png', 'probability.png', 'overlay.png', 'prediction_panel.png')]
        for path in paths:
            with Image.open(path) as image:
                if path.name != 'prediction_panel.png' and image.size != original_size:
                    raise ValueError(f'Training preview image size differs from original: {path}')
                image.verify()
            hashes[path.relative_to(folder).as_posix()] = sha(path)
        if hashes[(Path('final_results') / iid / 'segmentation_mask.png').as_posix()] != record['mask_sha256']:
            raise ValueError(f'Two exported segmentation masks differ for {iid}')
    return hashes


def export_training_predictions(manifest, training_dir, out_dir, device='cuda', threshold=.5,
                                expected_model=None, expected_seed=None):
    """Inference only: no optimization, pseudo generation or manual reference masks."""
    training_dir, folder = Path(training_dir), Path(out_dir)
    checkpoint = resolve_checkpoint(training_dir, manifest, require_best=True)
    training = json.loads((training_dir / 'run_config.json').read_text(encoding='utf-8'))
    if expected_model is not None and training.get('model') != expected_model:
        raise ValueError('Selected training checkpoint belongs to a different model case')
    if expected_seed is not None and training.get('seed') != expected_seed:
        raise ValueError('Selected training checkpoint belongs to a different random seed')
    if not 0 < threshold < 1:
        raise ValueError('Prediction threshold must be between 0 and 1')
    rows = [r for r in read_manifest(manifest) if r['split'] == 'train']
    if not rows:
        raise ValueError('No training images are present in this manifest')
    source = dict(schema='geosc_train_preview_v1', split='train', manifest_sha256=sha(manifest),
                  checkpoint_sha256=sha(checkpoint), checkpoint_epoch=training['best_epoch'],
                  checkpoint_selection=training['checkpoint_selection'], model=training['model'],
                  seed=training['seed'], threshold=threshold, manual_reference_masks_read=False,
                  images=[dict(image_id=r['image_id'], image_sha256=sha(r['image_path']),
                               roi_sha256=sha(r['roi_path']) if r.get('roi_path') else '') for r in rows])
    marker = folder / 'training_preview_manifest.json'
    if marker.is_file():
        previous = json.loads(marker.read_text(encoding='utf-8'))
        if any(previous.get(k) != v for k, v in source.items()):
            raise ValueError(f'Training previews belong to different inputs, weights or threshold. '
                             f'Rename this preview folder and run visualize_train again: {folder}')
        if previous.get('complete'):
            try:
                hashes = _artifacts(folder, rows, checkpoint, manifest, threshold)
                if hashes == previous.get('artifact_sha256'):
                    print(f'Training previews: verified {len(rows)} images; reusing {folder}', flush=True)
                    return folder / 'masks'
            except (OSError, ValueError, KeyError):
                pass
        print('Training previews incomplete or changed; regenerating from the same best.pt', flush=True)
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError(f'Training preview directory has unverified files. '
                         f'Rename this preview folder and run visualize_train again: {folder}')
    write_json(marker, dict(source, complete=False))
    print(f'Training previews: predicting {len(rows)} training images with best.pt '
          f'(epoch {training["best_epoch"]}); output {folder}', flush=True)
    masks = predict(manifest, checkpoint, folder, device=device, split='train', threshold=threshold)
    hashes = _artifacts(folder, rows, checkpoint, manifest, threshold)
    if sha(checkpoint) != source['checkpoint_sha256']:
        raise ValueError('Checkpoint changed while exporting training previews; wait for training to finish')
    write_json(marker, dict(source, complete=True, artifact_sha256=hashes))
    print(f'Training previews complete: {len(rows)} images; open {folder / "final_results"}', flush=True)
    return masks
