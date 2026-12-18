"""Requested comparison/ablation registry. Alias cases are not counted twice."""
CASES={
    'geosc':dict(pseudo='hybrid',model='decoderfpn',label='GeoSC-Fiber agreement and disagreement fusion + UNet DecoderFPN'),
    'hybrid_unet':dict(pseudo='hybrid',model='unet',label='KMeans + MaskCut + plain UNet, no DecoderFPN'),
    'segformer':dict(pseudo='hybrid',model='segformer',label='Same hybrid pseudo labels + actual SegFormer'),
    'mask2former':dict(pseudo='hybrid',model='mask2former',label='Same hybrid pseudo labels + actual Mask2Former, adapted binary objective'),
    'kmeans_aspp':dict(pseudo='kmeans',model='aspp',label='K-means pseudo-masks + U-Net with ASPP'),
    'kmeans_cbam':dict(pseudo='kmeans',model='cbam',label='K-means pseudo-masks + U-Net with CBAM'),
    'kmeans_ag':dict(pseudo='kmeans',model='attention_gate',label='K-means pseudo-masks + U-Net with Attention Gate'),
    'kmeans_fpn':dict(pseudo='kmeans',model='decoderfpn',label='KMeans pseudo labels + UNet DecoderFPN'),
    'maskcut_fpn':dict(pseudo='maskcut',model='decoderfpn',label='Manuscript spectral branch + UNet DecoderFPN'),
    'kmeans_unet':dict(pseudo='kmeans',model='unet',label='KMeans pseudo labels + plain UNet'),
    'maskcut_unet':dict(pseudo='maskcut',model='unet',label='Manuscript spectral branch + plain UNet'),
    'kmeans_direct':dict(pseudo='kmeans',model=None,label='KMeans only; no UNet or DecoderFPN'),
    'maskcut_direct':dict(pseudo='maskcut',model=None,label='Manuscript spectral branch only; no UNet or DecoderFPN'),
    'hybrid_direct':dict(pseudo='hybrid',model=None,label='Fused pseudo mask only; no segmentation learner'),
}
EXTERNAL=['stego','cutler','u2seg','votecut','cuvler','unsam']
MODULE_COMPARISONS = ('kmeans_aspp', 'kmeans_cbam', 'kmeans_ag')
ARCHITECTURE_CASES = (
    'geosc', 'kmeans_fpn', 'maskcut_fpn', 'hybrid_unet', 'kmeans_unet', 'maskcut_unet',
    *MODULE_COMPARISONS,
)
GROUPS = {
    'architecture': ARCHITECTURE_CASES,
    'direct': ['kmeans_direct', 'maskcut_direct', 'hybrid_direct'],
    'unet_modules': ('kmeans_unet', *MODULE_COMPARISONS),
    'sota': EXTERNAL,
}

def expand(names):
    output=[]
    for name in names:
        for item in GROUPS.get(name,[name]):
            if item not in CASES and item not in EXTERNAL: raise ValueError(f'Unknown experiment: {item}')
            if item not in output: output.append(item)
    return output
