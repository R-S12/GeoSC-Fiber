"""Feature cache, branch masks and disagreement-only fusion."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
try:
    from ..shared import read_manifest,write_csv,write_json,sha
    from .fusion import Selection,orient_by_mean_gray,connected_regions,fuse
    from ..measurement.sem_routing import ROUTED_RULE_VERSION,inspect_routes,load_routes
except ImportError:
    from shared import read_manifest,write_csv,write_json,sha
    from fusion import Selection,orient_by_mean_gray,connected_regions,fuse
    from sem_routing import ROUTED_RULE_VERSION,inspect_routes,load_routes
from .features import OfflineDINOv2, apply_roi
from .partition import normalize_rows, spectral_partition, spherical_kmeans

RULE_VERSION='mean_gray_disagreement_neighborhood_v4'
BACKGROUND_PATCH_RULE_VERSION='background_patch_mean_disagreement_v5'
FIXED_PATCH_RULE_VERSION='fixed_patch_disagreement_v1'
ROUTED_FIXED_PATCH_RULE_VERSION='sem_scale_routed_fixed_patch_v1'
CONSENSUS_ONLY_RULE_VERSION='consensus_only_v1'

def rule_version_for(mode,threshold_mode='fixed_region',filter_candidates=True,routed=False,*,
                     routed_threshold_mode=None,disagreement_policy='scored'):
    if mode=='hybrid' and disagreement_policy=='consensus_only':
        return CONSENSUS_ONLY_RULE_VERSION
    if routed:
        if mode=='hybrid' and routed_threshold_mode=='fixed_patch':
            return ROUTED_FIXED_PATCH_RULE_VERSION
        return ROUTED_RULE_VERSION
    if mode=='hybrid' and filter_candidates:
        if threshold_mode=='background_patch_mean':
            return BACKGROUND_PATCH_RULE_VERSION
        if threshold_mode=='fixed_patch':
            return FIXED_PATCH_RULE_VERSION
    return RULE_VERSION

def resolve_selection(options=None,routed=False):
    selection=dict(options or {})
    for obsolete in ('max_region_ratio','min_area','min_bright_fraction','min_integrity'):
        selection.pop(obsolete,None)
    if routed:
        selection['threshold_mode']=selection.get('routed_threshold_mode') or 'background_patch_mean'
    elif selection.get('routed_threshold_mode') is not None:
        raise ValueError('routed_threshold_mode requires SEM routing')
    return Selection(**selection)

def selection_signature(mode,params,filter_candidates=True,routed=False):
    version=rule_version_for(mode,params.threshold_mode,filter_candidates,routed,
                             routed_threshold_mode=params.routed_threshold_mode,
                             disagreement_policy=params.disagreement_policy)
    selection=asdict(params)
    if version==RULE_VERSION:
        selection.pop('threshold_mode')  # Keep metadata compatible with completed v4 runs.
    if params.routed_threshold_mode is None:
        selection.pop('routed_threshold_mode')
    if params.disagreement_policy=='scored':
        selection.pop('disagreement_policy')
    return version,selection

def affinity_4(features,grid,tau=.15,weight=.05):
    z=normalize_rows(features); sim=z@z.T; a=np.where(sim>=tau,sim,0).astype(float)
    ids=np.arange(len(z)).reshape(grid)
    for left,right in [(ids[:,:-1].ravel(),ids[:,1:].ravel()),(ids[:-1].ravel(),ids[1:].ravel())]:
        a[left,right]=np.maximum(a[left,right],weight); a[right,left]=np.maximum(a[right,left],weight)
    np.fill_diagonal(a,1.); return a

def to_pixels(mask,size): return np.array(Image.fromarray(np.asarray(mask,'uint8')*255).resize(size,Image.Resampling.NEAREST))>0

def cache_features(manifest,out_dir,dino_repo,dino_weights,device='cuda',long_edge=448,split='all',sem_settings=None):
    rows=[r for r in read_manifest(manifest) if split=='all' or r['split']==split]
    if not rows: raise ValueError(f'No images to cache for split {split}')
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    routes={}; route_report=None
    if sem_settings and sem_settings.get('enabled'):
        route_report=inspect_routes(manifest,out,split,sem_settings)
        routes,_=load_routes(manifest,out,split,rows,sem_settings,report=route_report)
    encoder=None
    weights_sha=sha(dino_weights) if dino_weights and Path(dino_weights).is_file() else None
    for r in rows:
        route=routes.get(r['image_id'])
        image_edge=route['long_edge'] if route else long_edge
        path=out/(r['image_id']+'.npz'); image_sha=sha(r['image_path']); roi_sha=sha(r['roi_path']) if r.get('roi_path') else ''
        if path.exists():
            with np.load(path,allow_pickle=False) as x:
                if str(x['image_sha256'])!=image_sha or str(x['roi_sha256'])!=roi_sha or int(x['long_edge'])!=image_edge:
                    raise ValueError('Feature cache differs from image/ROI/settings; use a new cache directory')
                if dino_weights and str(x['weights_sha256'])!=(weights_sha or sha(dino_weights)): raise ValueError('Cache uses a different backbone checkpoint')
            print('cached',r['image_id']); continue
        if encoder is None: encoder=OfflineDINOv2(dino_repo,dino_weights,device)
        with Image.open(r['image_path']) as im: image=apply_roi(im.convert('RGB'),r)
        features,grid,gray,elapsed=encoder.extract(image,image_edge)
        np.savez_compressed(path,features=features,grid=np.array(grid),gray=gray,
            image_sha256=image_sha,roi_sha256=roi_sha,weights_sha256=encoder.weights_sha256,
            long_edge=image_edge,backbone='official dinov2_vits14 frozen')
        print(f"features {r['image_id']}: grid={grid}, seconds={elapsed:.3f}",flush=True)
    name='cache_manifest.json' if split=='all' else f'cache_manifest_{split}.json'
    metadata={'manifest_sha256':sha(manifest),'images':len(rows),'long_edge':None if route_report else long_edge,'split':split,
        'backbone_weights_sha256':weights_sha,
        'note':'Frozen feature extraction reads images only; never opens evaluation reference masks'}
    if route_report:
        metadata['sem_route_report_sha256']=sha(route_report)
    write_json(out/name,metadata)

def generate(manifest,features_dir,out_dir,mode='hybrid',split='train',seed=13,
             params=None,clusters=2,kmeans_iterations=50,tau=.15,spatial_weight=.05,
             filter_candidates=True,sem_settings=None,expected_long_edge=None):
    params=params or Selection(); rows=[r for r in read_manifest(manifest) if r['split']==split]
    if not rows: raise ValueError(f'No {split} images; provide actual manual annotations for evaluation')
    out=Path(out_dir)
    routed=bool(sem_settings and sem_settings.get('enabled'))
    if params.routed_threshold_mode is not None and not routed:
        raise ValueError('routed_threshold_mode requires SEM routing')
    routes={}; route_sha=None
    cache_manifest=Path(features_dir)/f'cache_manifest_{split}.json'
    if not cache_manifest.is_file(): cache_manifest=Path(features_dir)/'cache_manifest.json'
    if routed:
        routes,report=load_routes(manifest,features_dir,split,rows,sem_settings)
        route_sha=sha(report)
        name='cache_manifest.json' if report.name=='sem_scales_all.json' else f'cache_manifest_{split}.json'
        cache_manifest=Path(features_dir)/name
    if cache_manifest.is_file():
        cached_run=json.loads(cache_manifest.read_text(encoding='utf-8'))
        if cached_run.get('sem_route_report_sha256')!=route_sha:
            raise ValueError('Feature cache has different SEM routing; rerun features in the appropriate directory')
        if not routed and expected_long_edge is not None and cached_run.get('long_edge')!=expected_long_edge:
            raise ValueError('Configured DINOv2 input length differs from the cached run')
    elif routed:
        raise ValueError('Missing routed feature metadata; run features first')
    rule_version,selection=selection_signature(mode,params,filter_candidates,routed)
    score_disagreement=mode=='hybrid' and params.disagreement_policy=='scored'
    expected={'manifest_sha256':sha(manifest),'feature_directory':str(Path(features_dir).resolve()),
        'feature_manifest_sha256':sha(cache_manifest) if cache_manifest.is_file() else None,
        'mode':mode,'split':split,'seed':seed,'selection':selection,
        'clusters':clusters,'kmeans_iterations':kmeans_iterations,'tau':tau,'spatial_weight':spatial_weight,
        'filter_candidates':filter_candidates,'foreground_orientation':'highest_mean_patch_gray',
        'spectral_partitions':1 if mode!='kmeans' else 0,
        'candidate_regions':'8-connected components of branch disagreement' if score_disagreement else None,
        'neighborhood':'filter scored disagreement only; one 3x3 pass with confirmed foreground as support; count in-bounds cells including center' if score_disagreement and filter_candidates else None,
        'rule_version':rule_version,'training_labels_read':False,'reference_masks_read':False}
    if routed:
        expected['sem_route_report_sha256']=route_sha
    meta=out/'pseudo_metadata.json'
    if meta.exists():
        previous=json.loads(meta.read_text(encoding='utf-8'))
        if any(previous.get(k)!=v for k,v in expected.items()): raise ValueError('Existing pseudo run has different settings; use another directory')
        if previous.get('complete') and all((out/'masks'/(r['image_id']+'.png')).is_file() for r in rows): return out/'masks'
        raise ValueError('Incomplete pseudo output: use a fresh output directory')
    out.mkdir(parents=True,exist_ok=True); (out/'masks').mkdir(exist_ok=True)
    write_json(meta,{**expected,'complete':False}); logs=[]
    try:
        from ..visualization import save_pseudo_panel,save_prediction_panel,overlay
    except ImportError: from visualization import save_pseudo_panel,save_prediction_panel,overlay
    for r in rows:
        start=time.perf_counter(); iid=r['image_id']; path=Path(features_dir)/(iid+'.npz')
        route=routes.get(iid)
        image_edge=route['long_edge'] if route else expected_long_edge
        image_params=replace(params,threshold_mode=params.routed_threshold_mode or route['threshold_mode']) if route and mode=='hybrid' else params
        with np.load(path,allow_pickle=False) as cached:
            if str(cached['image_sha256'])!=sha(r['image_path']): raise ValueError('Feature image hash mismatch')
            expected_roi=sha(r['roi_path']) if r.get('roi_path') else ''
            if str(cached['roi_sha256'])!=expected_roi: raise ValueError('Feature ROI hash mismatch')
            if image_edge is not None and int(cached['long_edge'])!=image_edge:
                raise ValueError(f'{iid}: feature input length does not match the requested settings')
            features=cached['features']; grid=tuple(map(int,cached['grid'])); gray=cached['gray']
        if mode=='maskcut': k=np.zeros(grid,bool); cluster_stats=[]; steps=0
        else:
            labels,_,steps=spherical_kmeans(features,clusters,kmeans_iterations,seed)
            k,cluster_stats=orient_by_mean_gray(labels.reshape(grid),gray)
        # KMeans-only ablations do not run the graph-cut branch at all.
        if mode=='kmeans': maskcut_regions=[]; spectral_info=[]; maskcut_stats=[]
        else:
            a=affinity_4(features,grid,tau,spatial_weight)
            sides,cut_info=spectral_partition(a,grid)
            m,maskcut_stats=orient_by_mean_gray(sides,gray)
            # Preserve the entire bright side; its components are exported as branch diagnostics.
            maskcut_regions=connected_regions(m)
            spectral_info=[cut_info]
        final,info=fuse(k,maskcut_regions,gray,mode,image_params,filter_candidates)
        with Image.open(r['image_path']) as im: image=im.convert('RGB')
        pixel=to_pixels(final,image.size); sample=out/'samples'/iid; sample.mkdir(parents=True,exist_ok=True)
        valid=None
        if r.get('roi_path'):
            valid=np.asarray(Image.open(r['roi_path']).convert('L'))>0; pixel&=valid
        Image.fromarray(pixel.astype('uint8')*255).save(out/'masks'/(iid+'.png'))
        Image.fromarray(pixel.astype('uint8')*255).save(sample/'pseudo_foreground.png')
        panel_args=[image,to_pixels(k,image.size),to_pixels(info['spectral'],image.size),
                    to_pixels(info['agreement_fg'],image.size),pixel,sample/'pseudo_stages.png']
        if mode=='hybrid':
            scored=to_pixels(info['gray_pass_foreground'],image.size) if score_disagreement else None
            save_pseudo_panel(*panel_args,title=f'{mode} / {iid}',disagreement=to_pixels(info['disagreement'],image.size),
                              gray_pass=scored,roi=valid,consensus_only=not score_disagreement)
        else: save_prediction_panel(image,pixel,sample/'pseudo_stages.png',title=f'{mode} direct pseudo mask')
        overlay(image,pixel).save(sample/'pseudo_overlay.png')
        for name,mask in [('kmeans_foreground',k),('maskcut_foreground',info['spectral']),('maskcut_union',info['spectral']),
                          ('agreement_foreground',info['agreement_fg']),
                          ('agreement_background',info['agreement_bg'])]:
            Image.fromarray(to_pixels(mask,image.size).astype('uint8')*255).save(sample/(name+'.png'))
        if mode=='hybrid':
            for name in ('gray_pass_foreground','neighborhood_rejected'):
                Image.fromarray(to_pixels(info[name],image.size).astype('uint8')*255).save(sample/(name+'.png'))
            Image.fromarray(to_pixels(info['disagreement'],image.size).astype('uint8')*255).save(sample/'disagreement_candidates.png')
        for j,region in enumerate(maskcut_regions):
            Image.fromarray(to_pixels(region,image.size).astype('uint8')*255).save(sample/f'maskcut_candidate_{j:02d}.png')
        serial={key:value for key,value in info.items() if not isinstance(value,np.ndarray)}
        if route:
            serial['sem_route']=route
        write_json(sample/'selection.json',{'cluster_stats':cluster_stats,'maskcut_cluster_stats':maskcut_stats,
                  'spectral':spectral_info,**serial})
        score_selection=info['score_selection'] or {}
        logs.append(dict(image_id=iid,split=split,mode=mode,kmeans_steps=steps,foreground_fraction=float(pixel.mean()),
            consensus_patches=int(info['agreement_fg'].sum()),disagreement_patches=int(info['disagreement'].sum()),
            kmeans_foreground_patches=int(k.sum()),maskcut_foreground_patches=int(info['spectral'].sum()),
            gray_pass_patches=info['gray_pass_patches'],neighborhood_rejected_patches=info['neighborhood_rejected_patches'],
            promoted_disagreement_patches=info['promoted_disagreement_patches'],
            final_patches=int(final.sum()),candidate_count=len(info['candidates']),accepted_candidates=sum(c['accepted'] for c in info['candidates']),
            otsu_threshold=info['threshold'],score_mode=score_selection.get('applied_mode'),
            score_threshold=score_selection.get('threshold'),background_patches=score_selection.get('background_patches'),
            score_fallback_reason=score_selection.get('fallback_reason'),
            empty=not final.any(),fallback_used=False,seconds=time.perf_counter()-start))
        if route:
            logs[-1].update(sem_label_um=route['label_um'],sem_um_per_px=route['um_per_px'],
                            sem_source=route['source'],dino_long_edge=route['long_edge'],
                            requested_score_mode=image_params.threshold_mode if score_disagreement else None)
        print(f"pseudo {mode}: {iid}, foreground={pixel.mean():.3f}, empty={not final.any()}",flush=True)
    write_csv(out/'diagnostics.csv',logs)
    write_json(meta,{**expected,'image_ids':[r['image_id'] for r in rows],'complete':True})
    return out/'masks'

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='stage',required=True)
    q=sub.add_parser('features'); q.add_argument('--manifest',required=True); q.add_argument('--out-dir',required=True)
    q.add_argument('--dino-repo',required=True); q.add_argument('--dino-weights',required=True); q.add_argument('--device',default='cuda'); q.add_argument('--long-edge',type=int,default=448)
    q.add_argument('--split',choices=['train','test','all'],default='all')
    q=sub.add_parser('generate'); q.add_argument('--manifest',required=True); q.add_argument('--features-dir',required=True); q.add_argument('--out-dir',required=True)
    q.add_argument('--mode',choices=['kmeans','maskcut','hybrid'],default='hybrid'); q.add_argument('--split',choices=['train','test'],default='train'); q.add_argument('--seed',type=int,default=13)
    q.add_argument('--threshold-mode',choices=['fixed_region','fixed_patch','background_patch_mean'],default='fixed_region')
    q.add_argument('--disagreement-policy',choices=['scored','consensus_only'],default='scored')
    a=p.parse_args()
    if a.stage=='features': cache_features(a.manifest,a.out_dir,a.dino_repo,a.dino_weights,a.device,a.long_edge,a.split)
    else: generate(a.manifest,a.features_dir,a.out_dir,a.mode,a.split,a.seed,
                   params=Selection(threshold_mode=a.threshold_mode,disagreement_policy=a.disagreement_policy))
if __name__=='__main__': main()
