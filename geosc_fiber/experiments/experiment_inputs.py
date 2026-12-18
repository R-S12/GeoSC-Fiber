"""Location and integrity checks for read-only pseudo labels in loss experiments."""
import json
from pathlib import Path

try:
    from ..shared import read_manifest, sha
except ImportError:
    from shared import read_manifest, sha


def pseudo_directory(config, mode, seed):
    root = Path(config.get('pseudo_root') or Path(config['output_root']) / 'pseudo')
    return root / mode / f'seed_{seed}' / 'train'


def verify_reused_pseudo(config, directory):
    """Never regenerate a shared label set, and detect edits since experiment setup."""
    if not config.get('reuse_pseudo_readonly'):
        return
    directory = Path(directory)
    snapshot_path = config.get('pseudo_source_snapshot')
    if not snapshot_path:
        raise ValueError('Read-only pseudo reuse requires pseudo_source_snapshot; run the loss experiment setup tool')
    snapshot = json.loads(Path(snapshot_path).read_text(encoding='utf-8'))
    root = Path(config['pseudo_root']).resolve()
    if (snapshot.get('manifest_sha256') != sha(config['manifest'])
            or Path(snapshot['pseudo_root']).resolve() != root):
        raise ValueError('Shared pseudo snapshot belongs to a different manifest or pseudo root')
    relative = directory.resolve().relative_to(root).as_posix()
    saved = snapshot.get('pseudo_sets', {}).get(relative)
    if not saved:
        raise ValueError(f'No verified shared pseudo labels for {relative}. Generate that mode/seed '
                         'in the source experiment first, then create a new loss experiment configuration.')
    metadata = directory / 'pseudo_metadata.json'
    if not metadata.is_file() or sha(metadata) != saved['metadata_sha256']:
        raise ValueError(f'Shared pseudo metadata changed since loss experiment setup: {metadata}')
    ids = {r['image_id'] for r in read_manifest(config['manifest']) if r['split'] == 'train'}
    if set(saved['masks']) != ids:
        raise ValueError('Shared pseudo snapshot IDs differ from the training split')
    for iid, expected in saved['masks'].items():
        path = directory / 'masks' / (iid + '.png')
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f'Shared pseudo mask is missing or changed: {path}')
