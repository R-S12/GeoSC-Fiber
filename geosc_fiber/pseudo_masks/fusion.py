"""Keep branch agreements and score only regions where the branches disagree."""
from dataclasses import dataclass,asdict
import numpy as np
from scipy import ndimage

@dataclass
class Selection:
    otsu_anchor_weight:float=.20
    min_score:float=.50
    max_background_fraction:float=.65
    threshold_mode:str='fixed_region'
    routed_threshold_mode:str|None=None
    disagreement_policy:str='scored'

    def __post_init__(self):
        if not 0<=self.min_score<=1 or not 0<=self.max_background_fraction<=1:
            raise ValueError('Fusion score and neighborhood background thresholds must be between 0 and 1')
        if self.threshold_mode not in ('fixed_region','fixed_patch','background_patch_mean'):
            raise ValueError('threshold_mode must be fixed_region, fixed_patch or background_patch_mean')
        if self.routed_threshold_mode not in (None,'fixed_patch'):
            raise ValueError('routed_threshold_mode must be fixed_patch or omitted')
        if self.disagreement_policy not in ('scored','consensus_only'):
            raise ValueError('disagreement_policy must be scored or consensus_only')

def seeded_otsu(gray,positive=None,negative=None,valid=None,anchor_weight=.2):
    g=np.asarray(gray,float)
    if g.ndim!=2 or not np.isfinite(g).all() or g.min()<0 or g.max()>1: raise ValueError('Expected finite 2D grayscale in [0,1]')
    valid=np.ones(g.shape,bool) if valid is None else np.asarray(valid,bool)
    if not valid.any(): raise ValueError('Empty valid region')
    q=np.clip(np.rint(g*255),0,255).astype('uint8')
    counts=np.bincount(q[valid],minlength=256).astype(float)
    p=counts/counts.sum(); mass=np.cumsum(p); first=np.cumsum(p*np.arange(256)/255)
    denom=mass*(1-mass)
    between=np.divide((first[-1]*mass-first)**2,denom,out=np.zeros(256),where=denom>1e-12)
    between=between/max(between.max(),1e-12)
    bonuses=[]
    for region,is_positive in [(positive,True),(negative,False)]:
        if region is None: continue
        r=np.asarray(region,bool)&valid
        if r.any():
            cumulative=np.cumsum(np.bincount(q[r],minlength=256))/r.sum()
            bonuses.append(1-cumulative if is_positive else cumulative)
    bonus=np.mean(bonuses,axis=0) if bonuses else np.zeros(256)
    score=between+anchor_weight*bonus
    eligible=denom>1e-12
    if not eligible.any(): return float(g[valid].mean()),{'status':'constant_image','threshold':float(g[valid].mean())}
    score[~eligible]=-np.inf
    # Midpoint of the Otsu plateau avoids selecting the darkest edge of an empty bin interval.
    best=np.flatnonzero(np.isclose(score,np.max(score),rtol=1e-8,atol=1e-10))
    threshold=float((best[0]+best[-1])/(2*255))
    return threshold,{'status':'ok','threshold':threshold,'anchor_weight':anchor_weight,
        'positive_anchor_pixels':int((np.asarray(positive,bool)&valid).sum()) if positive is not None else 0,
        'negative_anchor_pixels':int((np.asarray(negative,bool)&valid).sum()) if negative is not None else 0}

def candidate_quality(mask,gray,threshold):
    area=int(mask.sum())
    if not area: return dict(area=0,bright_fraction=0.,gray_contrast=0.,score=0.)
    ring=ndimage.binary_dilation(mask,iterations=2)&~mask
    background=float(gray[ring].mean()) if ring.any() else float(gray.mean())
    mean_gray=float(gray[mask].mean())
    contrast=float(np.clip(.5+mean_gray-background,0,1))
    bright=float((gray[mask]>threshold).mean())
    return dict(area=area,bright_fraction=bright,gray_contrast=contrast,mean_gray=mean_gray,
                score=.5*bright+.5*contrast)


def _patch_scores(gray,otsu_threshold):
    """Score each patch using its brightness and contrast with its in-image ring."""
    yy,xx=np.ogrid[-2:3,-2:3]
    distance=np.abs(yy)+np.abs(xx)
    ring=((distance>=1)&(distance<=2)).astype(float)
    ring_sum=ndimage.convolve(gray,ring,mode='constant',cval=0)
    ring_count=ndimage.convolve(np.ones_like(gray),ring,mode='constant',cval=0)
    ring_mean=np.divide(ring_sum,ring_count,out=gray.copy(),where=ring_count>0)
    contrast=np.clip(.5+gray-ring_mean,0,1)
    return .5*(gray>otsu_threshold)+.5*contrast


def _filter_neighborhood(foreground,max_background_fraction):
    """Evaluate every foreground center against one fixed, in-bounds 3×3 window."""
    kernel=np.ones((3,3),dtype=np.uint8)
    foreground_count=ndimage.convolve(foreground.astype(np.uint8),kernel,mode='constant',cval=0)
    window_count=ndimage.convolve(np.ones_like(foreground,dtype=np.uint8),kernel,mode='constant',cval=0)
    background_fraction=(window_count-foreground_count)/window_count
    return foreground & (background_fraction<=max_background_fraction)

def orient_by_mean_gray(labels,gray):
    """Assign foreground to the unique brightest cluster before any region screening."""
    labels=np.asarray(labels); g=np.asarray(gray,float)
    if labels.shape!=g.shape or g.ndim!=2 or not g.size or not np.isfinite(g).all():
        raise ValueError('Expected matching label and finite grayscale grids')
    stats=[]
    for label in np.unique(labels):
        region=labels==label
        stats.append(dict(cluster=int(label),area=int(region.sum()),area_ratio=float(region.mean()),
                          mean_gray=float(g[region].mean()),selected=False))
    ranked=sorted(stats,key=lambda r:r['mean_gray'],reverse=True)
    if len(ranked)<2 or np.isclose(ranked[0]['mean_gray'],ranked[1]['mean_gray'],rtol=0,atol=1e-8):
        return np.zeros_like(labels,bool),stats
    best=ranked[0]; best['selected']=True
    return labels==best['cluster'],stats


def connected_regions(mask):
    regions,n=ndimage.label(mask,np.ones((3,3)))
    return [regions==i for i in range(1,n+1)]

def fuse(kmeans,spectral_candidates,gray,mode='hybrid',params=None,filter_candidates=True):
    params=params or Selection(); k=np.asarray(kmeans,bool); g=np.asarray(gray,float)
    if k.shape!=g.shape: raise ValueError('Grid size mismatch')
    maskcut_regions=[np.asarray(x,bool) for x in spectral_candidates]
    if any(x.shape!=k.shape for x in maskcut_regions): raise ValueError('Spectral grid mismatch')
    m=np.logical_or.reduce(maskcut_regions) if maskcut_regions else np.zeros_like(k)
    agreement_fg=k&m; agreement_bg=~k&~m; disagreement=k^m
    records=[]; score_selection=None
    if mode=='hybrid' and params.disagreement_policy=='consensus_only':
        final=gray_pass=agreement_fg
        threshold=None
        otsu_info={'status':'not_applied_consensus_only'}
        rule='retain agreed foreground only; all disagreement remains background'
    elif mode=='hybrid':
        threshold=None; otsu_info={'status':'no_disagreement'}
        regions=connected_regions(disagreement)
        if regions:
            threshold,otsu_info=seeded_otsu(g,agreement_fg,agreement_bg,anchor_weight=params.otsu_anchor_weight)
        requested_mode=params.threshold_mode
        applied_mode='fixed_region' if filter_candidates and regions else None
        score_threshold=params.min_score if applied_mode else None
        fallback_reason=None
        patch_scores=None
        accepted_disagreement=np.zeros_like(k)
        if applied_mode and requested_mode!='fixed_region':
            if (requested_mode=='background_patch_mean' or params.routed_threshold_mode=='fixed_patch') and not agreement_bg.any():
                fallback_reason='no_agreed_background'
            else:
                applied_mode=requested_mode
                patch_scores=_patch_scores(g,threshold)
                if requested_mode=='background_patch_mean':
                    score_threshold=float(patch_scores[agreement_bg].mean())
                accepted_disagreement=disagreement&(patch_scores>score_threshold)
        score_selection=dict(requested_mode=requested_mode,applied_mode=applied_mode,
            threshold=score_threshold,background_patches=int(agreement_bg.sum()),
            fallback_reason=fallback_reason)
        for i,region in enumerate(regions):
            quality=candidate_quality(region,g,threshold)
            if patch_scores is None:
                if not filter_candidates or quality['score']>=score_threshold:
                    accepted_disagreement|=region
            else:
                quality['mean_patch_score']=float(patch_scores[region].mean())
            passed=int((region&accepted_disagreement).sum())
            records.append(dict(candidate_id=i,accepted=passed>0,gray_pass_area=passed,**quality))
        gray_pass=agreement_fg|accepted_disagreement
        final=gray_pass
        if filter_candidates and accepted_disagreement.any():
            supported=_filter_neighborhood(gray_pass,params.max_background_fraction)
            final=agreement_fg|(accepted_disagreement&supported)
        for record,region in zip(records,regions):
            record['final_area']=int((final&region).sum())
        rule='preserve agreements; score and neighborhood-filter only disagreement patches' if patch_scores is not None else (
            'preserve agreements; score and neighborhood-filter only disagreement regions')
    elif mode in {'kmeans','maskcut'}:
        final=gray_pass=k if mode=='kmeans' else m
        threshold=None; otsu_info={'status':'not_applied_single_branch'}
        rule='single-branch foreground selected by highest mean patch gray'
    else: raise ValueError(mode)
    neighborhood_rejected=gray_pass&~final
    return final,dict(kmeans=k,spectral=m,agreement_fg=agreement_fg,agreement_bg=agreement_bg,
        gray_pass_foreground=gray_pass,neighborhood_rejected=neighborhood_rejected,
        gray_pass_patches=int(gray_pass.sum()),neighborhood_rejected_patches=int(neighborhood_rejected.sum()),
        promoted_disagreement_patches=int((final&disagreement).sum()) if mode=='hybrid' else 0,
        disagreement=disagreement,threshold=threshold,otsu=otsu_info,candidates=records,
        selection=asdict(params),score_selection=score_selection,
        foreground_pixels=int(final.sum()),empty=not final.any(),
        fallback_used=False,rule=rule)
