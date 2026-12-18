"""Train-only soft supervision from reliable foreground/background seeds.

The default seed_mean method compares each unknown pixel directly with the two
seed grayscale means. Original masks and hard seed labels remain immutable.
The previous graph method is available explicitly for controlled comparisons.
"""
from __future__ import annotations

import json
import inspect
import math
from numbers import Real
from pathlib import Path
import time
from contextlib import nullcontext

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.special import expit
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits=None

try:
    from ..shared import read_manifest, sha, write_csv, write_json
except ImportError:
    from shared import read_manifest, sha, write_csv, write_json


VERSION = 'partition_seed_mean_supervision_v2'
DEFAULTS = dict(method='seed_mean', mean_sigma=.05,
                edge_band_radius=12, guide_sigma=1.0, graph_sigma=.05,
                fg_quantile=.65, bg_quantile=.35, texture_quantile=.75,
                min_seed_contrast=.02, cg_rtol=1e-6, cg_maxiter=4000,
                exclude_bottom_fraction=0.0)
FIELDS = ('seed_target', 'seed_mask', 'soft_target', 'soft_weight', 'valid',
          'band', 'graph_fg', 'graph_bg')


def normalize_refinement_config(options=None):
    if options is None:
        return dict(DEFAULTS)
    if not isinstance(options, dict) or set(options) - set(DEFAULTS):
        raise ValueError('Invalid or unknown refinement settings')
    config = {**DEFAULTS, **options}
    if config['method'] not in ('seed_mean', 'graph'):
        raise ValueError('refinement.method must be seed_mean or graph')
    for key, minimum in (('edge_band_radius', 0), ('cg_maxiter', 1)):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}')
    for key in set(DEFAULTS) - {'method', 'edge_band_radius', 'cg_maxiter'}:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f'{key} must be finite')
        config[key] = float(value)
    if (config['guide_sigma'] < 0 or config['graph_sigma'] <= 0
            or config['mean_sigma'] <= 0 or not 0 < config['cg_rtol'] < 1):
        raise ValueError('guide_sigma >= 0, graph_sigma/mean_sigma > 0, and 0 < cg_rtol < 1 are required')
    for key in ('fg_quantile', 'bg_quantile', 'texture_quantile'):
        if not 0 < config[key] < 1:
            raise ValueError(f'{key} must be between 0 and 1')
    if not 0 <= config['exclude_bottom_fraction'] < 1 or not 0 <= config['min_seed_contrast'] < 1:
        raise ValueError('exclude_bottom_fraction and min_seed_contrast must be in [0,1)')
    return config


def _masked_gaussian(values, valid, sigma):
    numerator = ndi.gaussian_filter(np.where(valid, values, 0.0), sigma, mode='constant')
    denominator = ndi.gaussian_filter(valid.astype(float), sigma, mode='constant')
    return numerator / np.maximum(denominator, 1e-12)


def _core(mask, radius):
    """Adapt erosion per component so a thin component can still have seeds."""
    components, count = ndi.label(mask)
    if not count:
        return np.zeros_like(mask)
    # Explicit outside padding makes distance deterministic even for all-one masks.
    distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    maxima = ndi.maximum(distance, components, np.arange(1, count + 1))
    thresholds = np.r_[np.inf, np.minimum(radius, .5 * np.maximum(maxima - 1, 0))]
    return mask & (distance > thresholds[components])


def _edge_band(mask, valid, radius):
    seeds = np.zeros_like(valid)
    horizontal = (mask[:, 1:] != mask[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    vertical = (mask[1:] != mask[:-1]) & valid[1:] & valid[:-1]
    seeds[:, 1:] |= horizontal; seeds[:, :-1] |= horizontal
    seeds[1:] |= vertical; seeds[:-1] |= vertical
    return ndi.maximum_filter(seeds, size=2*radius+1, mode='constant') & valid


def _seed_mean_probability(guide, foreground, background, valid, sigma, min_contrast=.02):
    """Equal-prior Gaussian prototypes; unknown pixels never supervise each other.

    The shared sigma changes softness, while q=.5 is exactly the midpoint of
    the two means. Compute the log affinity ratio to avoid exponential 0/0.
    If either class is absent or its means are not sufficiently ordered, leave
    unknown pixels at .5 with zero support instead of inventing a class.
    """
    foreground = foreground & valid
    background = background & valid
    q = np.full(guide.shape, .5, dtype=np.float64)
    supported = np.zeros_like(valid)
    mu_fg = float(guide[foreground].mean()) if foreground.any() else None
    mu_bg = float(guide[background].mean()) if background.any() else None
    contrast = mu_fg-mu_bg if mu_fg is not None and mu_bg is not None else None
    threshold = (mu_fg+mu_bg)/2 if contrast is not None else None
    if contrast is not None and contrast > 0 and contrast >= min_contrast:
        # Equivalent to ((g-mu_bg)^2-(g-mu_fg)^2)/(2*sigma^2).
        # This factorization avoids cancellation near the midpoint.
        # Clamp the squared width only at the smallest representable normal
        # value; this prevents numerical underflow for very small sigma.
        denominator = max(sigma*sigma, np.finfo(np.float64).tiny)
        ratio = (guide[valid]-threshold)*contrast/denominator
        q[valid] = expit(ratio)
        supported[valid] = True
    q[foreground] = 1.
    q[background] = 0.
    diagnostic = dict(supported_pixels=int(supported.sum()),
                      unsupported_pixels=int((valid & ~supported).sum()),
                      mean_fg_gray=mu_fg, mean_bg_gray=mu_bg,
                      mean_threshold=threshold, mean_contrast=contrast,
                      cg_iterations=0, cg_relative_residual=0.0)
    return q, supported, diagnostic


def _propagate(guide, valid, foreground, background, config):
    components, count = ndi.label(valid)
    n_fg = np.bincount(components[foreground], minlength=count+1)
    n_bg = np.bincount(components[background], minlength=count+1)
    supported_ids = (n_fg > 0) & (n_bg > 0)
    supported_ids[0] = False
    supported = supported_ids[components] & valid
    q = np.full(guide.shape, .5, dtype=np.float64)
    q[foreground] = 1; q[background] = 0
    unknown = supported & ~(foreground | background)
    diagnostic = dict(supported_pixels=int(supported.sum()), unsupported_pixels=int((valid & ~supported).sum()),
                      cg_iterations=0, cg_relative_residual=0.0)
    if not unknown.any():
        return q, supported, diagnostic
    sigma = config['graph_sigma']
    wx = (np.exp(-np.diff(guide, axis=1)**2 / (2*sigma*sigma)) + 1e-6)
    wy = (np.exp(-np.diff(guide, axis=0)**2 / (2*sigma*sigma)) + 1e-6)
    wx *= supported[:, :-1] & supported[:, 1:]
    wy *= supported[:-1] & supported[1:]
    index = np.arange(guide.size).reshape(guide.shape)
    edge_a = np.r_[index[:, :-1].ravel(), index[:-1].ravel()]
    edge_b = np.r_[index[:, 1:].ravel(), index[1:].ravel()]
    weights = np.r_[wx.ravel(), wy.ravel()]
    keep = weights > 0
    edge_a, edge_b, weights = edge_a[keep], edge_b[keep], weights[keep]
    diagonal = np.zeros_like(guide)
    diagonal[:, :-1] += wx; diagonal[:, 1:] += wx
    diagonal[:-1] += wy; diagonal[1:] += wy
    mapping = np.full(guide.size, -1, np.int64)
    mapping[unknown.ravel()] = np.arange(int(unknown.sum()))
    a, b = mapping[edge_a], mapping[edge_b]
    both = (a >= 0) & (b >= 0)
    degree = diagonal[unknown]
    n = len(degree)
    rows = np.r_[np.arange(n), a[both], b[both]]
    cols = np.r_[np.arange(n), b[both], a[both]]
    values = np.r_[degree, -weights[both], -weights[both]]
    laplacian = coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()
    rhs = np.zeros(n)
    forward = (a >= 0) & foreground.ravel()[edge_b]
    backward = (b >= 0) & foreground.ravel()[edge_a]
    np.add.at(rhs, a[forward], weights[forward])
    np.add.at(rhs, b[backward], weights[backward])
    iterations = [0]
    def progress(_):
        iterations[0] += 1
    start = np.clip(guide[unknown], 0, 1)
    # Large BLAS thread pools can make CG's repeated vector dots much slower.
    context=threadpool_limits(limits=1,user_api='blas') if threadpool_limits else nullcontext()
    with context:
        tolerance_keyword='rtol' if 'rtol' in inspect.signature(cg).parameters else 'tol'
        result, info = cg(laplacian, rhs, x0=start, **{tolerance_keyword:config['cg_rtol']}, atol=0.0,
                          maxiter=config['cg_maxiter'], M=diags(1/degree), callback=progress)
        residual = float(np.linalg.norm(laplacian @ result-rhs)/max(np.linalg.norm(rhs), 1e-12))
    if info != 0 or not np.isfinite(result).all():
        raise RuntimeError(f'Refinement graph solver did not converge (info={info}, residual={residual:.3g}). '
                           'Increase refinement.cg_maxiter or inspect this image; no incomplete targets will be trained.')
    q[unknown] = np.clip(result, 0, 1)
    diagnostic.update(cg_iterations=iterations[0], cg_relative_residual=residual)
    return q, supported, diagnostic


def refine_arrays(image, coarse, valid=None, options=None):
    config = normalize_refinement_config(options)
    image = np.asarray(image)
    coarse = np.asarray(coarse)
    if coarse.ndim != 2 or image.shape[:2] != coarse.shape or image.ndim not in (2, 3):
        raise ValueError('Image and 2D coarse mask shapes must agree')
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError('Image must be grayscale or RGB')
    if not np.isfinite(image).all() or not np.isfinite(coarse).all():
        raise ValueError('Image and mask must be finite')
    values = image.astype(np.float64)
    if values.size and (values.min() < 0 or values.max() > 255):
        raise ValueError('Image must be in [0,1] or [0,255]')
    if np.issubdtype(image.dtype, np.integer) or values.max(initial=0) > 1:
        values /= 255.
    gray = values if image.ndim == 2 else (values * np.array([.299,.587,.114])).sum(2)
    mask = coarse > 0
    validity = np.ones_like(mask) if valid is None else np.asarray(valid, dtype=bool).copy()
    if validity.shape != mask.shape:
        raise ValueError('ROI shape differs from original image')
    fraction = config['exclude_bottom_fraction']
    if fraction:
        validity[int(math.ceil(len(validity)*(1-fraction))):] = False
    result = {key: np.zeros(mask.shape, dtype=bool) for key in ('seed_mask','band','graph_fg','graph_bg')}
    result.update(seed_target=np.zeros(mask.shape,np.float32), soft_target=np.full(mask.shape,.5,np.float32),
                  soft_weight=np.zeros(mask.shape,np.float32), valid=validity,
                  soft_supported=np.zeros_like(mask), status='empty_roi',
                  diagnostics={'method':config['method']})
    if not validity.any():
        return result
    guide = _masked_gaussian(gray, validity, config['guide_sigma'])
    fg_core = _core(mask & validity, config['edge_band_radius'])
    bg_core = _core(~mask & validity, config['edge_band_radius'])
    result['band'] = _edge_band(mask, validity, config['edge_band_radius'])
    bright = float(np.quantile(guide[fg_core] if fg_core.any() else guide[validity], config['fg_quantile']))
    dark = float(np.quantile(guide[bg_core] if bg_core.any() else guide[validity], config['bg_quantile']))
    # A flat or reversed appearance ordering supplies no reliable image-based correction.
    low_contrast = bool(fg_core.any() and bright-dark < config['min_seed_contrast'])
    mean = _masked_gaussian(gray, validity, 2.)
    variance = np.maximum(_masked_gaussian(gray*gray, validity, 2.)-mean*mean,0)
    local_sd = np.sqrt(variance)
    tolerance=1e-9
    dark_reference = bg_core & (guide <= dark+tolerance)
    if not dark_reference.any():
        dark_reference = validity & (guide <= dark+tolerance)
    sd_limit = float(np.quantile(local_sd[dark_reference], config['texture_quantile']))
    # A bright wide component must not set the seed threshold for a dimmer thin one.
    fg_components,fg_count=ndi.label(mask&validity)
    foreground=np.zeros_like(mask)
    component_thresholds=[]
    for component,window in enumerate(ndi.find_objects(fg_components),1):
        if window is None: continue
        core=fg_core[window]&(fg_components[window]==component)
        if not core.any(): continue
        threshold=float(np.quantile(guide[window][core],config['fg_quantile']))
        component_thresholds.append(threshold)
        if threshold-dark>=config['min_seed_contrast']:
            foreground[window]|=core&(guide[window]>=threshold-tolerance)
    background = validity & (guide <= dark+tolerance) & (local_sd <= sd_limit+tolerance) & ~foreground
    if low_contrast:
        foreground[:] = False; background[:] = False
    seed_mask = foreground | (background & bg_core)
    seed_target = foreground.astype(np.float32)
    if config['method'] == 'seed_mean':
        # Internal dark candidates are unknown, not additional q=0 anchors.
        # Only the SAME reliable seeds used by the hard loss define the means.
        reliable_bg = seed_mask & ~foreground
        q, supported, method_info = _seed_mean_probability(
            guide, foreground, reliable_bg, validity,
            config['mean_sigma'], config['min_seed_contrast'])
    else:
        q, supported, method_info = _propagate(guide, validity, foreground, background, config)
    confidence = (np.abs(2*q-1)*supported).astype(np.float32)
    confidence[seed_mask | ~validity] = 0
    status = ('insufficient_contrast' if low_contrast else 'insufficient_seed_classes' if not supported.any()
              else 'partial_seed_support' if (validity & ~supported).any() else 'ok')
    diagnostics = dict(method=config['method'], valid_pixels=int(validity.sum()), reliable_fg_pixels=int(foreground.sum()),
                       reliable_bg_pixels=int((seed_mask & ~foreground).sum()),
                       dark_candidates_inside_coarse_fg=int((background & mask).sum()),
                       graph_bg_inside_coarse_fg=int((background & mask).sum()) if config['method']=='graph' else 0,
                       uncertain_pixels=int((validity & ~seed_mask).sum()),
                       bright_threshold=bright, dark_threshold=dark, texture_threshold=sd_limit,
                       fg_seed_components=fg_count, **method_info)
    result.update(seed_target=seed_target, seed_mask=seed_mask, soft_target=q.astype(np.float32),
                  soft_weight=confidence, soft_supported=supported,
                  graph_fg=foreground, graph_bg=background, status=status, diagnostics=diagnostics)
    assert not (foreground & background).any()
    assert np.array_equal(seed_target[seed_mask] > .5, mask[seed_mask])
    return result


def _sources(manifest, pseudo_dir, options):
    rows = [r for r in read_manifest(manifest) if r['split']=='train']
    if not rows:
        raise ValueError('No unlabeled training images for supervision refinement')
    folder = Path(pseudo_dir).resolve()
    metadata_path = folder.parent/'pseudo_metadata.json'
    pseudo = json.loads(metadata_path.read_text(encoding='utf-8-sig'))
    ids = {r['image_id'] for r in rows}
    if (pseudo.get('complete') is not True or pseudo.get('split')!='train'
            or pseudo.get('manifest_sha256')!=sha(manifest) or set(pseudo.get('image_ids',[]))!=ids):
        raise ValueError('Refinement requires complete training-only pseudo labels from the same manifest')
    images = [dict(image_id=r['image_id'], image_sha256=sha(r['image_path']),
                   mask_sha256=sha(folder/(r['image_id']+'.png')),
                   roi_sha256=sha(r['roi_path']) if r.get('roi_path') else '') for r in rows]
    expected = dict(version=VERSION, split='train', manifest_sha256=sha(manifest),
                    pseudo_directory=str(folder), pseudo_metadata_sha256=sha(metadata_path),
                    options=normalize_refinement_config(options), manual_reference_masks_read=False,
                    image_ids=[r['image_id'] for r in rows], sources=images)
    return rows, expected


def _check_artifacts(out, iid, saved):
    if not saved or not saved.get('files'):
        return False
    if f'arrays/{iid}.npz' not in saved['files']:
        return False
    return all((out/path).is_file() and sha(out/path)==digest for path,digest in saved['files'].items())


def verify_cache(manifest, pseudo_dir, out_dir, options=None):
    out = Path(out_dir)
    rows, expected = _sources(manifest, pseudo_dir, options)
    metadata = json.loads((out/'metadata.json').read_text(encoding='utf-8-sig'))
    if not metadata.get('complete') or any(metadata.get(k)!=v for k,v in expected.items()):
        raise ValueError('Supervision cache is incomplete or belongs to different images, masks, ROI or refinement settings')
    if set(metadata.get('artifacts',{}))!=set(expected['image_ids']):
        raise ValueError('Supervision cache image IDs differ from training images')
    for row in rows:
        iid = row['image_id']
        if not _check_artifacts(out,iid,metadata['artifacts'][iid]):
            raise ValueError(f'Missing or changed supervision artifact for {iid}; rerun refine')
    return metadata


def _save_metadata(path, metadata):
    temporary = path.with_suffix('.json.tmp')
    write_json(temporary, metadata)
    temporary.replace(path)


def _save_panels(image, mask, payload, directory, title):
    directory.mkdir(parents=True,exist_ok=True)
    rgb = np.asarray(image.convert('RGB')).copy()
    seeds = rgb.copy(); fg = payload['seed_mask'] & (payload['seed_target']>.5)
    bg = payload['seed_mask'] & ~fg
    seeds[fg]=np.round(.25*seeds[fg]+.75*np.array([40,220,70])).astype('uint8')
    seeds[bg]=np.round(.25*seeds[bg]+.75*np.array([30,100,255])).astype('uint8')
    q=payload['soft_target']; confidence=payload['soft_weight']
    supported=payload.get('soft_supported',confidence>0)
    refined = np.where(supported,q>=.5,mask)
    refined[payload['seed_mask']]=payload['seed_target'][payload['seed_mask']]>.5
    refined &= payload['valid']
    def overlay(binary):
        result=rgb.copy(); result[binary]=np.round(.55*result[binary]+.45*np.array([230,25,75])).astype('uint8')
        return Image.fromarray(result)
    unknown=payload['valid']&~payload['seed_mask']
    Image.fromarray(seeds).save(directory/'reliable_seeds.png')
    Image.fromarray(np.round(q*255).astype('uint8')).save(directory/'soft_probability.png')
    Image.fromarray(unknown.astype('uint8')*255).save(directory/'uncertain_region.png')
    Image.fromarray(refined.astype('uint8')*255).save(directory/'refined_mask.png')
    Image.fromarray(payload['valid'].astype('uint8')*255).save(directory/'training_valid.png')
    width=min(image.width,480); height=round(width*image.height/image.width); header=30; footer=40
    panel=Image.new('RGB',(width*3,(height+header)*2+footer),'white'); draw=ImageDraw.Draw(panel)
    try: font=ImageFont.truetype('segoeui.ttf',16)
    except OSError: font=ImageFont.load_default()
    views=[('Original / '+title,image),('Coarse pseudo-label',overlay(mask)),('Reliable seeds: FG green / BG blue',Image.fromarray(seeds)),
           ('Uncertain region (white)',Image.fromarray(unknown.astype('uint8')*255).convert('RGB')),
           ('Soft foreground probability',Image.fromarray(np.round(q*255).astype('uint8')).convert('RGB')),
           ('Before UNet: q >= 0.5 preview',overlay(refined))]
    for i,(label,view) in enumerate(views):
        x,y=i%3*width,i//3*(height+header)
        draw.text((x+5,y+6),label,fill=(20,30,45),font=font)
        panel.paste(view.resize((width,height),Image.Resampling.LANCZOS),(x,y+header))
    draw.text((5,panel.height-footer+7),'Before UNet; unsupported pixels keep coarse. q margin is not manual accuracy.',fill=(30,30,30),font=font)
    panel.save(directory/'partition_panel.png')


def make_cache(manifest, pseudo_dir, out_dir, options=None):
    out=Path(out_dir); rows,expected=_sources(manifest,pseudo_dir,options)
    metadata_path=out/'metadata.json'; previous={}
    if metadata_path.is_file():
        previous=json.loads(metadata_path.read_text(encoding='utf-8-sig'))
        if any(previous.get(k)!=v for k,v in expected.items()):
            raise ValueError('Existing supervision cache uses different sources or settings. Use a new output_root.')
        if previous.get('complete'):
            try:
                verify_cache(manifest,pseudo_dir,out,options)
                print(f'Supervision: reusing {len(rows)} verified training images at {out}',flush=True)
                return out
            except (OSError,ValueError,KeyError):
                pass
    elif out.exists() and any(out.iterdir()):
        raise ValueError(f'Unverified supervision files exist: {out}. Use a fresh output directory.')
    (out/'arrays').mkdir(parents=True,exist_ok=True)
    artifacts=previous.get('artifacts',{})
    metadata={**expected,'complete':False,'artifacts':artifacts}
    _save_metadata(metadata_path,metadata)
    diagnostics=[]
    for row in rows:
        iid=row['image_id']; saved=artifacts.get(iid)
        if _check_artifacts(out,iid,saved):
            diagnostics.append(saved['diagnostic'])
            continue
        start=time.perf_counter()
        print(f'Refine {len(diagnostics)+1}/{len(rows)}: {iid}, generating pixel supervision...',flush=True)
        with Image.open(row['image_path']) as im: image=im.convert('RGB')
        with Image.open(Path(pseudo_dir)/(iid+'.png')) as im: coarse=np.asarray(im.convert('L'))>0
        if coarse.shape!=(image.height,image.width):
            raise ValueError(f'{iid}: original image/pseudo mask size mismatch')
        valid=None
        if row.get('roi_path'):
            with Image.open(row['roi_path']) as im: valid=np.asarray(im.convert('L'))>0
        payload=refine_arrays(np.asarray(image),coarse,valid,expected['options'])
        target=out/'arrays'/(iid+'.npz'); temporary=target.with_suffix('.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream,**{k:payload[k] for k in FIELDS})
        temporary.replace(target)
        sample=out/'samples'/iid
        _save_panels(image,coarse,payload,sample,iid)
        record=dict(image_id=iid,status=payload['status'],seconds=time.perf_counter()-start,**payload['diagnostics'])
        files=[target]+list(sample.glob('*.png'))
        artifacts[iid]=dict(diagnostic=record,files={p.relative_to(out).as_posix():sha(p) for p in files})
        diagnostics.append(record)
        write_csv(out/'diagnostics.csv',diagnostics)
        _save_metadata(metadata_path,metadata)
        print(f'Refine {len(diagnostics)}/{len(rows)}: {iid}, {payload["status"]}, '
              f'seeds={int(payload["seed_mask"].sum())}, {record["seconds"]:.1f}s',flush=True)
    metadata.update(complete=True,artifacts=artifacts)
    write_csv(out/'diagnostics.csv',diagnostics)
    _save_metadata(metadata_path,metadata)
    verify_cache(manifest,pseudo_dir,out,options)
    return out
