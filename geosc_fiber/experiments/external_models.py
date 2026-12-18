"""Executable adapters for local official STEGO/CutLER/U2Seg/VoteCut/CuVLER/UnSAM.

Run each method in its own upstream-compatible environment. No repositories,
packages or checkpoints are downloaded. No final-test labels are read. Models
are official implementations; binary foreground conversion is explicitly an
adaptation to this fibre task, with semantic mapping fitted on train images only.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

METHODS = ('stego','cutler','u2seg','votecut','cuvler','unsam')
UPSTREAM = {
    'stego':'https://github.com/mhamilton723/STEGO',
    'cutler':'https://github.com/facebookresearch/CutLER',
    'u2seg':'https://github.com/u2seg/U2Seg',
    'votecut':'https://github.com/shahaf-arica/CuVLER',
    'cuvler':'https://github.com/shahaf-arica/CuVLER',
    'unsam':'https://github.com/frank-xwang/UnSAM',
}
VOTE_MODELS=('dino_s16','dinov2_b14','dinov2_s14','dino_b16','dino_s8','dino_b8')

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def read_manifest(path,split):
    path=Path(path).resolve()
    with path.open(encoding='utf-8-sig',newline='') as f: rows=[dict(r) for r in csv.DictReader(f) if r['split']==split]
    if not rows: raise ValueError(f'No {split} images in manifest')
    seen=set()
    for r in rows:
        if split == 'train' and r.get('mask_path'):
            raise ValueError('External training-image inference requires annotation-free train rows')
        iid=r['image_id']
        if not iid or any(c in iid for c in '/\\:*?"<>|') or iid.casefold() in seen: raise ValueError(f'Invalid/duplicate image_id {iid!r}')
        seen.add(iid.casefold())
        for k in ('image_path','roi_path'):
            if r.get(k):
                p=Path(r[k]); r[k]=str((path.parent/p if not p.is_absolute() else p).resolve())
        if not Path(r['image_path']).is_file(): raise FileNotFoundError(r['image_path'])
    return rows

def read_image(row):
    image=np.array(Image.open(row['image_path']).convert('RGB'))
    roi=np.ones(image.shape[:2],bool)
    if row.get('roi_path'):
        roi=np.asarray(Image.open(row['roi_path']).convert('L'))>0
        if roi.shape!=image.shape[:2] or not roi.any(): raise ValueError('Invalid ROI')
        image[~roi]=0
    return image,roi

def write_csv(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    rows=list(rows)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def load_source(name,path):
    path=Path(path).resolve()
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None: raise ImportError(path)
    module=importlib.util.module_from_spec(spec); sys.modules[name]=module; spec.loader.exec_module(module)
    return module

def prepend_repo(repo,method):
    repo=Path(repo).resolve()
    folders={'stego':[repo/'src',repo], 'cutler':[repo/'cutler',repo],
        'cuvler':[repo/'cad',repo], 'u2seg':[repo,repo/'demo'],
        'unsam':[repo/'whole_image_segmentation',repo], 'votecut':[repo]}
    sys.path[:0]=[str(p) for p in folders[method]]
    return repo

@contextmanager
def no_implicit_download(torch):
    """Fail if upstream attempts torch.hub network loading rather than local setup."""
    def blocked(*a,**k): raise RuntimeError('Implicit model download disabled. Supply local checkpoints/repositories.')
    with patch.object(torch.hub,'load_state_dict_from_url',blocked), patch.object(torch.hub,'download_url_to_file',blocked):
        yield

def _tensor_numpy(value):
    if hasattr(value,'detach'): value=value.detach()
    if hasattr(value,'cpu'): value=value.cpu()
    return np.asarray(value)

def torch_load_local(torch,path,weights_only=True):
    try: return torch.load(path,map_location='cpu',weights_only=weights_only)
    except TypeError as exc:
        if 'weights_only' not in str(exc): raise
        # Old official STEGO environments predate this keyword. This still loads
        # only the explicitly supplied local checkpoint, never a remote source.
        return torch.load(path,map_location='cpu')

def prediction_to_labels(prediction,shape,score=.5,output_kind='auto'):
    """Extract raw semantic labels or retained instance masks, never visualizations."""
    h,w=shape
    if output_kind in {'auto','panoptic'} and 'panoptic_seg' in prediction:
        image,info=prediction['panoptic_seg']; image=_tensor_numpy(image)
        if image.shape!=(h,w): raise ValueError('Upstream panoptic output is not original size')
        labels=np.full((h,w),-1,np.int32)
        for entry in info:
            if entry.get('score',1)<score: continue
            # Separate thing/stuff namespaces: category 0 can mean different classes.
            code=int(entry['category_id'])+(1000000 if entry.get('isthing',False) else 0)
            labels[image==entry['id']]=code
        return {'labels':labels,'kind':'panoptic_category_ids','instances':None}
    if output_kind in {'auto','semantic'} and 'sem_seg' in prediction:
        probabilities=_tensor_numpy(prediction['sem_seg'])
        if probabilities.ndim!=3 or probabilities.shape[1:]!=(h,w): raise ValueError('Invalid original-size semantic scores')
        return {'labels':probabilities.argmax(0).astype(np.int32),'kind':'semantic_cluster_ids','instances':None}
    if 'instances' not in prediction: raise ValueError('No instance/semantic/panoptic masks in upstream output')
    instances=prediction['instances'].to('cpu')
    masks=_tensor_numpy(instances.pred_masks).astype(bool)
    scores=_tensor_numpy(instances.scores).astype(float)
    if masks.shape!=(len(scores),h,w): raise ValueError('Upstream instance output is not original size')
    kept=masks[scores>=score]
    return {'labels':None,'kind':'class_agnostic_instances','instances':kept,'scores':scores[scores>=score]}

def _find_config_adder(directory,names):
    """Load the repo's config helper without confusing it with this suite's modules."""
    for file in [Path(directory)/'config.py',Path(directory)/'config'/'__init__.py']:
        if file.is_file():
            module=load_source('_geosc_external_config_'+str(abs(hash(str(file)))),file)
            for name in names:
                function=getattr(module,name,None)
                if callable(function): return function
    raise RuntimeError(f'Official config helper {names} not found in {directory}; supply the corresponding upstream commit')

class DetectronAdapter:
    def __init__(self,args):
        repo=prepend_repo(args.repo,args.method)
        import torch
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
        cfg=get_cfg()
        if args.method=='cutler':
            _find_config_adder(repo/'cutler',('add_cutler_config',))(cfg)
            # Register official CutLER custom backbones/ROI heads used by its configs.
            importlib.import_module('modeling')
            # CutLER has its own modeling.build_model; generic Detectron2's
            # predictor would bypass that implementation.
            DefaultPredictor=importlib.import_module('engine.defaults').DefaultPredictor
        elif args.method=='cuvler':
            _find_config_adder(repo/'cad',('add_cad_config','add_cutler_config','add_cuvler_config'))(cfg)
            importlib.import_module('modeling')
            DefaultPredictor=importlib.import_module('engine.defaults').DefaultPredictor
        elif args.method=='unsam':
            from detectron2.projects.deeplab import add_deeplab_config
            from mask2former import add_maskformer2_config
            cfg.set_new_allowed(True); add_deeplab_config(cfg); add_maskformer2_config(cfg)
        elif args.method=='u2seg':
            origin=Path(importlib.import_module('detectron2').__file__).resolve()
            if not origin.is_relative_to(repo):
                raise RuntimeError('U2Seg needs its official modified detectron2 checkout, not a generic installed detectron2')
        config=Path(args.config).resolve()
        if not config.is_file(): raise FileNotFoundError(config)
        cfg.merge_from_file(str(config)); cfg.defrost()
        cfg.MODEL.WEIGHTS=str(Path(args.checkpoint).resolve()); cfg.MODEL.DEVICE=args.device
        if hasattr(cfg.MODEL,'ROI_HEADS'): cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=args.score
        if hasattr(cfg.MODEL,'RETINANET'): cfg.MODEL.RETINANET.SCORE_THRESH_TEST=args.score
        if args.device=='cpu' and getattr(cfg.MODEL.RESNETS,'NORM','')=='SyncBN':
            cfg.MODEL.RESNETS.NORM='BN'; cfg.MODEL.FPN.NORM='BN'
        cfg.freeze()
        # Most implementations load one final checkpoint; do not allow remote MODEL.WEIGHTS.
        if not Path(cfg.MODEL.WEIGHTS).is_file(): raise FileNotFoundError(cfg.MODEL.WEIGHTS)
        with no_implicit_download(torch): self.predictor=DefaultPredictor(cfg)
        self.args=args

    def __call__(self,image):
        result=self.predictor(image[:,:,::-1].copy())  # official DefaultPredictor expects BGR
        kind='auto' if self.args.method=='u2seg' else 'instances'
        return prediction_to_labels(result,image.shape[:2],self.args.score,kind)

class StegoAdapter:
    def __init__(self,args):
        prepend_repo(args.repo,'stego')
        import torch
        if args.device!='cuda': raise RuntimeError('Official STEGO DinoFeaturizer constructs CUDA modules; run this adapter in its CUDA environment')
        module=load_source('_geosc_official_stego_train',Path(args.repo)/'src'/'train_segmentation.py')
        checkpoint=torch_load_local(torch,args.checkpoint,weights_only=False)
        params=checkpoint['hyper_parameters']; cfg=params['cfg']
        # The full Lightning checkpoint contains the DINO backbone. Its constructor
        # would otherwise download DINO before restoring those same weights.
        state=checkpoint['state_dict']
        backbone={k[len('net.model.'):]:v for k,v in state.items() if k.startswith('net.model.')}
        if not backbone: raise ValueError('STEGO checkpoint lacks net.model.* DINO weights')
        try:
            from omegaconf import OmegaConf
            cfg=OmegaConf.create(OmegaConf.to_container(cfg,resolve=False)); cfg.pretrained_weights=None
        except ImportError: raise RuntimeError('Install the official STEGO dependencies including OmegaConf')
        def local_dino(url,*a,**k):
            if 'dino' not in str(url): raise RuntimeError('Unexpected upstream weight request')
            return backbone
        with patch.object(torch.hub,'load_state_dict_from_url',local_dino):
            self.model=module.LitUnsupervisedSegmenter(params['n_classes'],cfg)
        self.model.load_state_dict(state,strict=True); self.model.eval().to(args.device)
        self.args=args; self.torch=torch

    def __call__(self,image):
        torch=self.torch; size=self.args.resolution
        patch_size=int(self.model.cfg.dino_patch_size)
        size=max(patch_size,round(size/patch_size)*patch_size)
        array=np.asarray(Image.fromarray(image).resize((size,size),Image.Resampling.BILINEAR),np.float32)/255
        array=(array-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        x=torch.from_numpy(array.transpose(2,0,1).copy())[None].to(self.args.device)
        with torch.inference_mode():
            _,code=self.model.net(x)
            if not self.args.no_flip:
                _,flipped=self.model.net(x.flip([3])); code=(code+flipped.flip([3]))/2
            code=torch.nn.functional.interpolate(code,size=image.shape[:2],mode='bilinear',align_corners=False)
            labels=self.model.cluster_probe(code,2,log_probs=True).argmax(1)[0].cpu().numpy()
        return {'labels':labels.astype(np.int32),'instances':None,'kind':'stego_cluster_probe_no_linear_probe'}

def raw_state(torch,path):
    state=torch_load_local(torch,path,weights_only=True)
    for name in ('teacher','state_dict','model'):
        if isinstance(state,dict) and name in state and isinstance(state[name],dict): state=state[name]; break
    return {k.removeprefix('module.').removeprefix('backbone.'):v for k,v in state.items()}

def vote_local_factory(spec,device):
    """Official local DINO architectures, with the feature view used by VoteCut."""
    import torch
    repo=Path(spec['repo']).resolve(); weights=Path(spec['checkpoint']).resolve()
    if not (repo/'hubconf.py').is_file() or not weights.is_file(): raise FileNotFoundError('Each VoteCut backbone needs local repo/hubconf.py and checkpoint')
    with no_implicit_download(torch): model=torch.hub.load(str(repo),spec['arch'],source='local',pretrained=False)
    model.load_state_dict(raw_state(torch,weights),strict=True); model.eval().to(device)
    for p in model.parameters(): p.requires_grad_(False)
    patch_size=int(spec['patch_size'])
    class View(torch.nn.Module):
        def __init__(self): super().__init__(); self.model=model
        def forward(self,x,return_patches=False):
            if spec['family']=='dinov2': return self.model.forward_features(x)['x_norm_patchtokens']
            return self.model(x)
        def get_last_qkv(self,x):
            captured=[]; layer=self.model.blocks[-1].attn
            hook=layer.qkv.register_forward_hook(lambda m,i,o:captured.append(o))
            try: self.model(x)
            finally: hook.remove()
            qkv=captured[-1]; b,n,three_d=qkv.shape; heads=layer.num_heads
            return tuple(qkv.reshape(b,n,3,heads,three_d//(3*heads)).permute(2,0,3,1,4).unbind(0))
    return View(),patch_size

def read_vote_specs(args):
    source=Path(args.vote_models).resolve()
    specs=json.loads(source.read_text(encoding='utf-8-sig'))
    if isinstance(specs,dict): specs=specs.get('models')
    fields={'name','repo','checkpoint'}
    if not isinstance(specs,list) or not specs or any(not isinstance(spec,dict) or not fields<=spec.keys() for spec in specs):
        raise ValueError('Each VoteCut model specification must include name, repo and checkpoint')
    names=[spec['name'] for spec in specs]
    if len(names)!=len(set(names)): raise ValueError('Duplicate VoteCut backbone name')
    if set(names)!=set(VOTE_MODELS) and not args.allow_reduced_vote:
        raise ValueError('Full VoteCut needs all six official models; reduced variants require --allow-reduced-vote and must be named adapted')
    for spec in specs:
        for field in ('repo','checkpoint'):
            p=Path(spec[field])
            spec[field]=str((source.parent/p if not p.is_absolute() else p).resolve())
    return specs


class VoteCutAdapter:
    """Actually runs both official feature-NCut extraction and VoteCut, not a template."""
    def __init__(self,args,rows,out):
        repo=prepend_repo(args.repo,'votecut'); self.args=args; self.out=out
        import torch
        self.torch=torch
        specs=read_vote_specs(args)
        self.names=[spec['name'] for spec in specs]
        self.specs={spec['name']:spec for spec in specs}
        extractor=load_source('_geosc_official_vote_extract',repo/'extract_eig_vecs.py')
        maker=load_source('_geosc_official_vote_create',repo/'create_pseudo_masks.py')
        self.load_eigs=maker.load_eig_vecs
        self.vote=importlib.import_module('votecut.votecut').votecut
        staged=out/'staged_inputs'; staged.mkdir(); paths=[]; self.id_to_name={}
        for i,r in enumerate(rows,1):
            image,_=read_image(r); name=f'{i:012d}'; path=staged/(name+'.JPEG')
            # PNG bytes preserve original pixels; upstream selects by extension, PIL sniffs encoding.
            Image.fromarray(image).save(path,format='PNG'); paths.append(path.as_posix()); self.id_to_name[r['image_id']]=name
        (out/'staged_id_map.json').write_text(json.dumps(self.id_to_name,indent=2),encoding='utf-8')
        def local_model(name,device): return vote_local_factory(self.specs[name],device)
        eig=out/'eigenvectors'; self.eig_dirs=[str(eig/n) for n in self.names]
        with patch.object(extractor,'get_model',local_model),no_implicit_download(torch):
            extractor.extract_eig_vecs(paths,[(n,args.vote_batch) for n in self.names],str(eig),args.device)

    def for_row(self,row,image):
        name=self.id_to_name[row['image_id']]
        with no_implicit_download(self.torch):
            groups=self.load_eigs(self.eig_dirs,self.args.num_eigenvectors,name)
            proposals=self.vote(Image.fromarray(image),groups,Ks=tuple(self.args.vote_ks),tau_m=self.args.vote_tau,device=self.args.vote_device)
        masks=[np.asarray(p['mask'])>0 for p in proposals]
        scores=[int(p.get('cluster_size',0)) for p in proposals]
        if any(m.shape!=image.shape[:2] for m in masks): raise ValueError('Official VoteCut mask size differs')
        return {'labels':None,'kind':'official_votecut_objects','instances':np.stack(masks) if masks else np.zeros((0,*image.shape[:2]),bool),'scores':scores}

def otsu_histogram(hist):
    hist=np.asarray(hist,float); total=hist.sum()
    if total<=0: raise ValueError('No image pixels for mapping calibration')
    p=hist/total; omega=np.cumsum(p); mu=np.cumsum(p*np.arange(256)); overall=mu[-1]
    between=(overall*omega-mu)**2/np.maximum(omega*(1-omega),1e-15)
    return int(np.argmax(between))

def mapping_item(gray,labels,roi):
    sums={}; counts={}
    histogram=np.bincount(gray[roi].astype(np.uint8),minlength=256)
    for ident in np.unique(labels[roi]):
        if ident<0: continue
        values=gray[(labels==ident)&roi]; sums[int(ident)]=float(values.sum()); counts[int(ident)]=len(values)
    return histogram,sums,counts

def mapping_from_stats(items):
    sums=defaultdict(float); counts=defaultdict(int); histogram=np.zeros(256,np.int64)
    for hist,part_sums,part_counts in items:
        histogram+=hist
        for ident,value in part_sums.items(): sums[ident]+=value; counts[ident]+=part_counts[ident]
    threshold=otsu_histogram(histogram)
    means={str(k):sums[k]/counts[k] for k in counts}; chosen=[int(k) for k,v in means.items() if v>threshold]
    if not chosen: raise ValueError('No bright foreground cluster found on train inputs; inspect raw predictions and specify a predeclared mapping')
    return {'foreground_ids':chosen,'rule':'train-only aggregate cluster mean grayscale > Otsu(train grayscale histogram)',
            'otsu_threshold':threshold,'cluster_mean_gray':means,'pixel_counts':{str(k):counts[k] for k in counts}}

def fit_mapping(items):
    """items=(original gray, raw labels, valid ROI); never takes a reference mask."""
    return mapping_from_stats(mapping_item(*item) for item in items)

def binary_result(result,shape,foreground_ids=None):
    if result['labels'] is not None:
        if not foreground_ids: raise ValueError('Semantic methods require train-fitted --mapping or explicit frozen --foreground-ids')
        return np.isin(result['labels'],foreground_ids)
    masks=np.asarray(result['instances'],bool)
    if masks.ndim!=3 or masks.shape[1:]!=shape: raise ValueError('Invalid instance masks')
    return masks.any(axis=0) if len(masks) else np.zeros(shape,bool)

def simple_panel(image,mask,path,title):
    try:
        try: from ..visualization import save_prediction_panel
        except ImportError: from visualization import save_prediction_panel
        save_prediction_panel(image,mask,path,gt=None,title=title)
    except ImportError:
        from PIL import ImageDraw
        overlay=image.copy(); overlay[mask]=(overlay[mask]*.5+np.array([230,55,110])*.5).astype(np.uint8)
        canvas=Image.new('RGB',(image.shape[1]*2,image.shape[0]+30),'white')
        canvas.paste(Image.fromarray(image),(0,30)); canvas.paste(Image.fromarray(overlay),(image.shape[1],30))
        ImageDraw.Draw(canvas).text((5,5),title,fill='black'); canvas.save(path)

def semantic_inference_options(args):
    return dict(config_sha256=sha256(args.config) if args.config else None,
                score=args.score,resolution=args.resolution,no_flip=args.no_flip)


def read_mapping(args):
    mapping=json.loads(Path(args.mapping).read_text(encoding='utf-8-sig'))
    if (mapping.get('method')!=args.method or mapping.get('checkpoint_sha256')!=sha256(args.checkpoint)
            or mapping.get('fit_split')!='train' or mapping.get('label_masks_read') is not False):
        raise ValueError('Mapping must come from the same checkpoint and annotation-free train fitting')
    fitted_options=mapping.get('semantic_inference_options')
    if fitted_options is not None and fitted_options!=semantic_inference_options(args):
        raise ValueError('Mapping used different semantic inference settings; fit it with the same adapter settings')
    ids=mapping.get('foreground_ids')
    if not isinstance(ids,list) or not ids or any(type(i) is not int for i in ids):
        raise ValueError('Mapping must contain nonempty integer foreground_ids')
    return ids


def preflight(args):
    if args.fit_mapping and args.split!='train': raise ValueError('--fit-mapping may use only split=train unlabeled inputs')
    if args.method!='votecut' and not args.checkpoint: raise ValueError('--checkpoint is required')
    if args.method!='votecut' and not Path(args.checkpoint).is_file(): raise FileNotFoundError(args.checkpoint)
    if not Path(args.repo).is_dir(): raise FileNotFoundError(args.repo)
    if args.method in ('cutler','cuvler','u2seg','unsam') and not args.config: raise ValueError('Supply the official model --config YAML matching this checkpoint')
    if args.config and not Path(args.config).is_file(): raise FileNotFoundError(args.config)
    if args.method=='votecut' and not args.vote_models: raise ValueError('--vote-models JSON is required with six local model/checkpoint specifications')
    if args.vote_models and not Path(args.vote_models).is_file(): raise FileNotFoundError(args.vote_models)
    if args.method=='votecut':
        for spec in read_vote_specs(args):
            if (not {'family','arch','patch_size'}<=spec.keys() or spec['family'] not in {'dino','dinov2'}
                    or type(spec['patch_size']) is not int or spec['patch_size'] not in {8,14,16}):
                raise ValueError(f"VoteCut {spec['name']} needs valid family, arch and patch_size")
            for path in (Path(spec['repo'])/'hubconf.py',Path(spec['checkpoint'])):
                if not path.is_file():
                    raise FileNotFoundError(f"VoteCut {spec['name']}: {path}")
    if args.fit_mapping and args.method not in ('stego','u2seg'): raise ValueError('Train-only cluster mapping is for STEGO/U2Seg')
    if sum(bool(value) for value in (args.fit_mapping,args.mapping,args.foreground_ids))>1:
        raise ValueError('Choose exactly one of --fit-mapping, --mapping or --foreground-ids')
    if args.method in ('stego','u2seg') and not (args.fit_mapping or args.mapping or args.foreground_ids):
        raise ValueError('Fit a mapping on unlabeled train inputs first, or specify frozen foreground IDs')
    return read_manifest(args.manifest,args.split)

def parse_arguments(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True); parser.add_argument('--method',choices=METHODS,required=True)
    parser.add_argument('--repo',required=True); parser.add_argument('--checkpoint'); parser.add_argument('--config')
    parser.add_argument('--out-dir',required=True); parser.add_argument('--split',choices=['train','test','dev','legacy_test'],default='test')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda'); parser.add_argument('--score',type=float,default=.5)
    parser.add_argument('--mapping'); parser.add_argument('--foreground-ids',nargs='+'); parser.add_argument('--fit-mapping',action='store_true')
    parser.add_argument('--resolution',type=int,default=320); parser.add_argument('--no-flip',action='store_true')
    parser.add_argument('--vote-models'); parser.add_argument('--vote-batch',type=int,default=1); parser.add_argument('--vote-device',default='cpu',choices=['cpu','cuda'])
    parser.add_argument('--num-eigenvectors',type=int,default=1); parser.add_argument('--vote-ks',type=int,nargs='+',default=[2,3]); parser.add_argument('--vote-tau',type=float,default=.2)
    parser.add_argument('--allow-reduced-vote',action='store_true'); parser.add_argument('--check-only',action='store_true'); parser.add_argument('--keep-going',action='store_true')
    parser.add_argument('--python',default='',help='Re-execute this adapter with the selected upstream environment interpreter')
    args=parser.parse_args(argv)
    if args.foreground_ids:
        try: args.foreground_ids=[int(value) for part in args.foreground_ids for value in part.split(',') if value.strip()]
        except ValueError: parser.error('--foreground-ids expects integers separated by spaces or commas')
    return args


def main(argv=None):
    args=parse_arguments(argv)
    if args.python:
        target=Path(args.python).resolve()
        if not target.is_file(): raise FileNotFoundError('External interpreter does not exist: '+str(target))
        if target!=Path(sys.executable).resolve():
            cli=list(argv if argv is not None else sys.argv[1:]); i=cli.index('--python'); del cli[i:i+2]
            return subprocess.call([str(target),str(Path(__file__).resolve()),*cli])
    rows=preflight(args)
    fg=read_mapping(args) if args.mapping else args.foreground_ids
    if args.check_only:
        required=['numpy','PIL','torch','torchvision']
        required+=['pytorch_lightning','omegaconf'] if args.method=='stego' else ['scipy','sklearn','pydensecrf'] if args.method=='votecut' else ['detectron2']
        presence={}
        for module in required:
            try: presence[module]=importlib.util.find_spec(module) is not None
            except (ImportError,ValueError): presence[module]=False
        print(json.dumps({'status':'paths_checked_not_model_loaded','method':args.method,'repo':args.repo,'n_images':len(rows),
            'package_presence_not_import_test':presence,
            'dependencies':'Install official method environment separately; check-only does not verify model/checkpoint compatibility'},indent=2)); return 0
    out=Path(args.out_dir).resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError('Use a fresh output directory per method/run')
    for name in ('masks','raw_predictions','visualizations'): (out/name).mkdir(parents=True,exist_ok=True)
    if args.method=='stego': adapter=StegoAdapter(args)
    elif args.method=='votecut': adapter=VoteCutAdapter(args,rows,out)
    else: adapter=DetectronAdapter(args)
    stats=[]; calibration=[]; mask_hashes={}; complete=True; start=time.perf_counter()
    for r in rows:
        iid=r['image_id']; t=time.perf_counter()
        try:
            image,roi=read_image(r)
            result=adapter.for_row(r,image) if args.method=='votecut' else adapter(image)
            raw={k:np.asarray(v) for k,v in result.items() if v is not None and k in ('labels','instances','scores')}
            np.savez_compressed(out/'raw_predictions'/(iid+'.npz'),**raw)
            if args.fit_mapping:
                if result['labels'] is None: raise ValueError('This output is not a semantic-cluster map')
                gray=np.asarray(Image.fromarray(image).convert('L'))
                calibration.append(mapping_item(gray,result['labels'],roi))
            else:
                mask=binary_result(result,image.shape[:2],fg)&roi
                mask_path=out/'masks'/(iid+'.png')
                Image.fromarray(mask.astype(np.uint8)*255).save(mask_path)
                mask_hashes[iid]=sha256(mask_path)
                simple_panel(image,mask,out/'visualizations'/(iid+'.png'),args.method)
            stats.append(dict(image_id=iid,status='ok',kind=result['kind'],seconds=time.perf_counter()-t))
        except Exception as e:
            complete=False; stats.append(dict(image_id=iid,status='failed',error=f'{type(e).__name__}: {e}',seconds=time.perf_counter()-t))
            write_csv(out/'image_status.csv',stats)
            if not args.keep_going: raise
    if args.fit_mapping:
        if not complete: raise RuntimeError('Do not freeze a mapping from an incomplete train pass')
        mapping=mapping_from_stats(calibration); mapping.update(method=args.method,checkpoint_sha256=sha256(args.checkpoint),
            fit_split='train',fit_manifest_sha256=sha256(args.manifest),label_masks_read=False,
            semantic_inference_options=semantic_inference_options(args))
        (out/'mapping.json').write_text(json.dumps(mapping,indent=2),encoding='utf-8')
    write_csv(out/'image_status.csv',stats)
    metadata={k:v for k,v in vars(args).items()}; metadata.update(repo_url=UPSTREAM[args.method],status='complete' if complete else 'partial_failure',
        manifest_sha256=sha256(args.manifest),checkpoint_sha256=sha256(args.checkpoint) if args.checkpoint else None,
        config_sha256=sha256(args.config) if args.config else None,
        mapping_sha256=sha256(args.mapping) if args.mapping else None,
        generated_mapping_sha256=sha256(out/'mapping.json') if args.fit_mapping else None,
        vote_models_sha256=sha256(args.vote_models) if args.vote_models else None,
        image_ids=[row['image_id'] for row in rows],mask_sha256_by_image=mask_hashes,
        elapsed_seconds=time.perf_counter()-start,reference_masks_read=False,
        foreground_adaptation='frozen semantic cluster mapping' if args.method in ('stego','u2seg') else 'union of retained official instance/object masks',
        warning='Official model inference adapter, not a completed reproduction or target-domain retraining result')
    try: metadata['repo_commit']=subprocess.check_output(['git','-C',str(Path(args.repo).resolve()),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.SubprocessError): metadata['repo_commit']='unknown'
    (out/'run_manifest.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if complete else 2

if __name__=='__main__':
    try: sys.exit(main())
    except (ImportError,RuntimeError,ValueError,OSError) as exc: sys.exit(f'External method did not finish: {exc}')
