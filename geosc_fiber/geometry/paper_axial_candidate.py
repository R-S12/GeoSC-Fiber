"""Optional centreline candidate for a dominant, strongly elongated component.

Strip medians may curve; no straightness or total-curvature eligibility filter.
This is an experimental candidate generator, not an instance-identity proof.
"""
import numpy as np
from scipy import ndimage as ndi

def resample_path(xy,spacing=2.,smooth_sigma=1.):
    dif=np.linalg.norm(np.diff(xy,axis=0),axis=1);good=np.r_[True,dif>1e-8];xy=xy[good]
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    locations=np.linspace(0,arc[-1],max(3,int(arc[-1]/spacing)+1))
    out=np.c_[np.interp(locations,arc,xy[:,0]),np.interp(locations,arc,xy[:,1])]
    if smooth_sigma>0:
        out[1:-1]=ndi.gaussian_filter1d(out,smooth_sigma,axis=0,mode='nearest')[1:-1]
    return out


def axial_candidate(mask, min_axis_ratio=3., min_dominance=.7, bin_width=4., smooth_px=6., terminal_width_fraction=.5, roi=None):
    labels,count=ndi.label(mask,np.ones((3,3)))
    if not count:return None
    areas=np.bincount(labels.ravel());areas[0]=0
    index=int(areas.argmax())
    component=labels==index
    dominance=float(component.sum()/max(1,mask.sum()))
    if dominance<min_dominance or component.sum()<100:return None
    yy,xx=np.nonzero(component)
    xy=np.c_[xx,yy].astype(float)
    origin=xy.mean(0)
    values,vectors=np.linalg.eigh(np.cov(xy.T))
    ratio=float(np.sqrt(values[-1]/max(values[0],1e-12)))
    if ratio<min_axis_ratio:return None
    tangent=vectors[:,-1]
    if tangent[0]<0:tangent=-tangent
    normal=np.array([-tangent[1],tangent[0]])
    u=(xy-origin)@tangent;v=(xy-origin)@normal
    edges=np.arange(float(u.min()),float(u.max())+bin_width,bin_width)
    bins=np.clip(np.searchsorted(edges,u,side='right')-1,0,len(edges)-2)
    order=np.argsort(bins,kind='stable')
    sorted_bins=bins[order]
    cuts=np.searchsorted(sorted_bins,np.arange(len(edges)))
    roi=np.ones_like(mask,bool) if roi is None else np.asarray(roi,bool)
    roi_edge=roi & ~ndi.binary_erosion(roi,border_value=0)
    locations=[];centres=[];widths=[];multimodal=[];clipped=[]
    for j in range(len(edges)-1):
        vals=np.sort(v[order[cuts[j]:cuts[j+1]]])
        if len(vals)<8:continue
        lo,hi=np.quantile(vals,[.02,.98])
        width=hi-lo
        if width<3:continue
        interior=vals[(vals>=lo)&(vals<=hi)]
        maxgap=float(np.diff(interior).max(initial=0))
        locations.append((edges[j]+edges[j+1])/2)
        centres.append(float(np.median(vals)))
        widths.append(float(width))
        multimodal.append(maxgap>max(8.,.2*width))
        pixels=order[cuts[j]:cuts[j+1]]
        clipped.append(bool(roi_edge[yy[pixels],xx[pixels]].any()))
    if len(locations)<10:return None
    locations=np.asarray(locations)
    centres=np.asarray(centres)
    widths=np.asarray(widths)
    multimodal=np.asarray(multimodal)
    clipped=np.asarray(clipped)
    # A thin attached spur can extend beyond the dominant fiber's end in axial
    # projection. Stop at a width-compatible body instead of following those
    # terminal appendages merely to increase length. Interior tapering remains.
    reference_width=float(np.median(widths))
    compatible=(widths>=terminal_width_fraction*reference_width)&~clipped
    # Partial cross-sections near the frame pull a strip's median towards an
    # image corner. Choose the longest fully observed contiguous body interval;
    # this is a visibility criterion, never a preference for small curvature.
    runs,count=ndi.label(compatible)
    if not count:return None
    sizes=np.bincount(runs);sizes[0]=0
    compatible=np.flatnonzero(runs==int(sizes.argmax()))
    if len(compatible)<10:return None
    start,stop=int(compatible[0]),int(compatible[-1])+1
    removed_terminal_strips=int(start+len(locations)-stop)
    locations,centres,widths,multimodal=(v[start:stop] for v in (locations,centres,widths,multimodal))
    if len(locations)<10 or np.mean(multimodal)>.1:return None
    if np.max(np.diff(locations))>3*bin_width:return None
    centres=ndi.gaussian_filter1d(centres,smooth_px/bin_width,mode='nearest')
    path=origin+locations[:,None]*tangent+centres[:,None]*normal
    # Entire path is generated from observed strips; no extrapolation into
    # missing image content, and foreground support remains an explicit gate.
    h,w=mask.shape
    inside_coordinate=(path[:,0]>=0)&(path[:,0]<=w-1)&(path[:,1]>=0)&(path[:,1]<=h-1)
    available=np.flatnonzero(inside_coordinate)
    if len(available)<10:return None
    start,stop=int(available[0]),int(available[-1])+1
    path,locations,widths=path[start:stop],locations[start:stop],widths[start:stop]
    if not inside_coordinate[start:stop].all():return None
    pxy=np.rint(path).astype(int)
    inside=(pxy[:,0]>=0)&(pxy[:,0]<w)&(pxy[:,1]>=0)&(pxy[:,1]<h)
    support=np.zeros(len(path),bool)
    support[inside]=mask[pxy[inside,1],pxy[inside,0]]
    if support.mean()<.9:return None
    path=resample_path(path,spacing=2.,smooth_sigma=1.)
    projection=(path-origin)@tangent
    expected=np.interp(projection,locations,widths)
    return dict(path=path,expected_width_px=expected,component=component,
        diagnostics=dict(method='dominant_component_strip_medians',component_dominance=dominance,
            component_axis_std_ratio=ratio,bin_width_px=bin_width,smooth_sigma_px=smooth_px,
            strip_multimodal_fraction=float(np.mean(multimodal)),path_foreground_support=float(support.mean()),
            terminal_width_fraction=terminal_width_fraction,strip_reference_width_px=reference_width,
            removed_narrow_terminal_strips=removed_terminal_strips,path_extent='width-supported visible body',
            clipped_cross_section_strips=int(clipped.sum()),
            full_cross_section_required=True,
            identity_confirmed=False,short_gaps_extrapolated=False))


