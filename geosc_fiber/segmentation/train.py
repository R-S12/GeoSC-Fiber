"""Train on unannotated-image pseudo masks and select by training loss."""
import argparse
import json
import math
from pathlib import Path
import random
import time
import numpy as np
from PIL import Image
try:
    from ..shared import read_manifest,write_csv,write_json,sha
    from .losses import normalize_loss_config,segmentation_loss
except ImportError:
    from shared import read_manifest,write_csv,write_json,sha
    from losses import normalize_loss_config,segmentation_loss
# Keep the previously exposed loss callable available to existing importers.
from .training_utils import bce_dice_loss, seed_everything, synchronize
from ..pseudo_masks.features import apply_roi

MEAN=np.array([.485,.456,.406],np.float32)
STD=np.array([.229,.224,.225],np.float32)
BEST_SELECTION='min_train_pseudo_loss'


def resolve_checkpoint(training_dir,manifest=None,require_best=False):
    """Verify the checkpoint selected by a completed training run."""
    folder=Path(training_dir)
    config=json.loads((folder/'run_config.json').read_text(encoding='utf-8'))
    if not config.get('complete') or config.get('evaluation_labels_read') is not False:
        raise ValueError('Training provenance is incomplete or does not confirm evaluation-label isolation')
    if manifest is not None and config.get('manifest_sha256')!=sha(manifest):
        raise ValueError('Training checkpoint was produced with a different split manifest')
    selection=config.get('checkpoint_selection')
    if selection==BEST_SELECTION:
        if not isinstance(config.get('best_epoch'),int) or not 1<=config['best_epoch']<=config['epochs']:
            raise ValueError('Invalid selected checkpoint epoch')
        checkpoint=folder/'best.pt'
        expected=config.get('best_checkpoint_sha256')
    elif selection=='fixed_last_epoch' and not require_best:
        checkpoint=folder/'last.pt'
        expected=config.get('checkpoint_sha256')
    else:
        raise ValueError('Train again in a fresh output directory to produce a verified best.pt')
    if not expected or not checkpoint.is_file() or sha(checkpoint)!=expected:
        raise ValueError(f'Missing or changed selected checkpoint: {checkpoint}')
    return checkpoint

def tensor_image(image,size,mean=MEAN,std=STD):
    import torch
    x=np.asarray(image.resize((size,size),Image.Resampling.BILINEAR),np.float32)/255
    return torch.from_numpy(((x-np.asarray(mean,np.float32))/np.asarray(std,np.float32)).transpose(2,0,1).copy())

class TrainingDataset:
    def __init__(self,rows,pseudo_dir,size=512,augment=True,mean=MEAN,std=STD,include_valid=False,supervision_dir=None,
                 exclude_bottom_fraction=0.0):
        if any(r['split']!='train' or r.get('mask_path') for r in rows): raise ValueError('Training must never receive a manually annotated evaluation image')
        self.rows=rows; self.folder=Path(pseudo_dir); self.size=size; self.augment=augment; self.mean=mean; self.std=std
        self.include_valid=include_valid
        self.exclude_bottom_fraction=exclude_bottom_fraction
        self.supervision_dir=Path(supervision_dir) if supervision_dir is not None else None
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        import torch
        r=self.rows[i]
        with Image.open(r['image_path']) as im: image=apply_roi(im.convert('RGB'),r)
        with Image.open(self.folder/(r['image_id']+'.png')) as im:
            mask=im.convert('L')
        if image.size!=mask.size: raise ValueError('Pseudo/image size mismatch')
        if self.supervision_dir is not None:
            return self._partition_sample(r,image,mask)
        valid=None
        if self.include_valid:
            if r.get('roi_path'):
                with Image.open(r['roi_path']) as im: valid=im.convert('L')
            else:
                valid=Image.new('L',image.size,255)
            if self.exclude_bottom_fraction:
                validity=np.asarray(valid).copy()
                validity[math.ceil(image.height*(1-self.exclude_bottom_fraction)):] = 0
                valid=Image.fromarray(validity)
                rgb=np.asarray(image).copy()
                rgb[validity==0] = 0
                image=Image.fromarray(rgb)
        if self.augment:
            for flip in [Image.Transpose.FLIP_LEFT_RIGHT,Image.Transpose.FLIP_TOP_BOTTOM]:
                if random.random()<.5:
                    image=image.transpose(flip); mask=mask.transpose(flip)
                    if valid is not None: valid=valid.transpose(flip)
        y=np.asarray(mask.resize((self.size,self.size),Image.Resampling.NEAREST))>0
        sample=(tensor_image(image,self.size,self.mean,self.std),torch.from_numpy(y.astype(np.float32)[None].copy()))
        if valid is not None:
            valid_array=np.asarray(valid.resize((self.size,self.size),Image.Resampling.NEAREST))>0
            return (*sample,torch.from_numpy(valid_array[None].copy()))
        return sample

    def _partition_sample(self,row,image,mask):
        import torch
        names=('seed_target','seed_mask','soft_target','soft_weight','valid')
        with np.load(self.supervision_dir/'arrays'/(row['image_id']+'.npz'),allow_pickle=False) as saved:
            arrays={key:saved[key].copy() for key in names}
        expected=(image.height,image.width)
        if any(array.shape!=expected for array in arrays.values()):
            raise ValueError('Cached supervision shape differs from original image')
        # Match optional refinement exclusion and manifest ROI in both the loss and input.
        rgb=np.asarray(image).copy(); rgb[~arrays['valid'].astype(bool)]=0
        image=Image.fromarray(rgb)
        maps={key:Image.fromarray(array.astype('float32')) for key,array in arrays.items()}
        if self.augment:
            for flip in (Image.Transpose.FLIP_LEFT_RIGHT,Image.Transpose.FLIP_TOP_BOTTOM):
                if random.random()<.5:
                    image=image.transpose(flip); mask=mask.transpose(flip)
                    maps={key:value.transpose(flip) for key,value in maps.items()}
        output=dict(images=tensor_image(image,self.size,self.mean,self.std),
                    target=torch.from_numpy((np.asarray(mask.resize((self.size,self.size),Image.Resampling.NEAREST))>0).astype('float32')[None].copy()))
        for key,value in maps.items():
            resample=Image.Resampling.BILINEAR if key in ('soft_target','soft_weight') else Image.Resampling.NEAREST
            array=np.array(value.resize((self.size,self.size),resample),copy=True)
            array=(array>.5) if key in ('seed_mask','valid') else np.clip(array,0,1).astype('float32')
            output[key]=torch.from_numpy(array[None].copy())
        output['seed_mask'] &= output['valid']
        output['soft_weight'][output['seed_mask']|~output['valid']]=0
        return output

def fit(manifest,pseudo_dir,out_dir,model_name='decoderfpn',seed=13,epochs=30,batch_size=4,size=512,
        base_channels=32,lr=.001,device='cuda',local_model=None,pretrained=False,loss=None,
        refinement=None,supervision_dir=None):
    import torch
    from torch.utils.data import DataLoader
    try: from .models import build_model
    except ImportError: from models import build_model
    loss_options=normalize_loss_config(loss)
    rows=[r for r in read_manifest(manifest) if r['split']=='train']
    if not rows: raise ValueError('No unannotated training images')
    if size<32 or size%32 or epochs<1 or batch_size<1: raise ValueError('Input size must be >=32 and divisible by32; epochs/batch positive')
    folder=Path(pseudo_dir).resolve(); metadata=json.loads((folder.parent/'pseudo_metadata.json').read_text(encoding='utf-8'))
    if metadata.get('split')!='train' or not metadata.get('complete') or metadata.get('manifest_sha256')!=sha(manifest): raise ValueError('Pseudo provenance is incomplete, mismatched or from evaluation')
    if set(metadata.get('image_ids',[]))!={r['image_id'] for r in rows}: raise ValueError('Pseudo train IDs differ from manifest')
    positive=0
    for r in rows:
        with Image.open(folder/(r['image_id']+'.png')) as im: positive+=int((np.asarray(im)>0).any())
    if not positive: raise ValueError('All training pseudo masks empty: diagnose selection; strict fusion will not invent a fallback foreground')
    out=Path(out_dir)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Training output exists: {out}')
    refinement_options=None; supervision_metadata=None
    if loss_options['name']=='partition_refine':
        try: from .refinement import make_cache,normalize_refinement_config
        except ImportError: from refinement import make_cache,normalize_refinement_config
        refinement_options=normalize_refinement_config(refinement)
        supervision_dir=make_cache(manifest,folder,supervision_dir or out.parent/'supervision',refinement_options)
        supervision_metadata=Path(supervision_dir)/'metadata.json'
        supervision_info=json.loads(supervision_metadata.read_text(encoding='utf-8'))
        if not any(item['diagnostic'].get('reliable_fg_pixels',0)+item['diagnostic'].get('reliable_bg_pixels',0)>0
                   for item in supervision_info['artifacts'].values()):
            raise ValueError('No effective supervision in any training image. Inspect refinement diagnostics and seed maps; no model was trained.')
        records=[item['diagnostic'] for item in supervision_info['artifacts'].values()]
        if not any(record.get('reliable_fg_pixels',0)>0 for record in records):
            raise ValueError('No reliable foreground supervision in the training set. Inspect seed maps; an all-background model will not be trained.')
        has_background=any(record.get('reliable_bg_pixels',0)>0 for record in records)
        has_soft_background=(loss_options['soft_weight']>0 and any(record.get('graph_bg_inside_coarse_fg',0)>0 for record in records))
        if not has_background and not has_soft_background:
            raise ValueError('No effective background supervision in the training set. Inspect seed maps before training.')
    elif supervision_dir is not None or refinement is not None:
        raise ValueError('Refinement settings/supervision_dir require loss.name=partition_refine')
    out.mkdir(parents=True,exist_ok=True); seed_everything(seed); dev=torch.device(device)
    model=build_model(model_name,base_channels,local_model=local_model,pretrained=pretrained).to(dev)
    mean,std=model.input_mean,model.input_std
    use_baseline_roi=loss_options.get('use_valid_roi',False)
    data=TrainingDataset(rows,folder,size,mean=mean,std=std,
        include_valid=loss_options['name']!='bce_dice' or use_baseline_roi,supervision_dir=supervision_dir,
        exclude_bottom_fraction=loss_options.get('exclude_bottom_fraction',0.0))
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(data,batch_size=batch_size,shuffle=True,num_workers=0,generator=generator)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    config=dict(model=model_name,base_channels=base_channels,local_model=str(local_model) if local_model else None,pretrained=pretrained,
        seed=seed,epochs=epochs,batch_size=batch_size,input_size=size,learning_rate=lr,
        normalization={'mean':mean,'std':std},model_implementation=model.experiment_info,manifest_sha256=sha(manifest),pseudo_metadata_sha256=sha(folder.parent/'pseudo_metadata.json'),
        pseudo_rule_version=metadata.get('rule_version'),
        loss=loss_options,
        train_images=len(rows),empty_train_images=len(rows)-positive,checkpoint_selection=BEST_SELECTION,
        evaluation_labels_read=False,implementation='source-guided strict-consensus GeoSC suite v2',parameters=sum(p.numel() for p in model.parameters()),complete=False)
    if supervision_metadata is not None:
        config.update(refinement=refinement_options,supervision_directory=str(Path(supervision_dir).resolve()),
                      supervision_metadata_sha256=sha(supervision_metadata))
    write_json(out/'run_config.json',config); logs=[]
    best_loss=float('inf'); best_epoch=0
    for epoch in range(1,epochs+1):
        model.train(); loss_total=0.; dice_total=0.; count=0; component_totals={}; effective_batches=0
        synchronize(torch,dev); start=time.perf_counter()
        for batch in loader:
            supervision=None
            if isinstance(batch,dict):
                images,targets=batch['images'],batch['target']; valid=batch['valid'].to(dev)
                supervision={key:batch[key].to(dev) for key in ('seed_target','seed_mask','soft_target','soft_weight')}
            else:
                images,targets=batch[:2]
                valid=batch[2].to(dev) if len(batch)==3 else None
            images,targets=images.to(dev),targets.to(dev); optimizer.zero_grad(set_to_none=True)
            logits=model(images)
            arguments=dict(images=images,valid=valid,options=loss_options,mean=mean,std=std)
            if supervision is not None: arguments['supervision']=supervision
            objective,components=segmentation_loss(logits,targets,**arguments)
            if not torch.isfinite(objective): raise FloatingPointError('Nonfinite training loss')
            active=(supervision is None or float(components['seed_fraction'].detach())>0 or
                    (loss_options['soft_weight']>0 and float(components['soft_fraction'].detach())>0))
            if use_baseline_roi:
                active=bool(valid.any())
            if active:
                objective.backward(); optimizer.step(); effective_batches+=1
            with torch.no_grad():
                pred=torch.sigmoid(logits)>=.5; dims=(1,2,3)
                dice=(2*(pred*targets).sum(dims)+1)/(pred.sum(dims)+targets.sum(dims)+1)
            loss_total+=float(objective.item())*len(images); dice_total+=float(dice.sum().item()); count+=len(images)
            for key,value in components.items():
                component_totals[key]=component_totals.get(key,0.)+float(value.detach().item())*len(images)
        synchronize(torch,dev)
        if not effective_batches:
            raise ValueError('No effective supervision remains after resizing. Inspect refinement diagnostics and seed/soft maps before training.')
        train_loss=loss_total/count
        logs.append(dict(epoch=epoch,train_loss=train_loss,pseudo_dice=dice_total/count,seconds=time.perf_counter()-start))
        logs[-1].update({key:value/count for key,value in component_totals.items()})
        if train_loss<best_loss:
            best_loss,best_epoch=train_loss,epoch
            torch.save({'state_dict':model.state_dict(),'config':config,'epoch':epoch,'torch_version':str(torch.__version__)},out/'best.pt')
        write_csv(out/'training_log.csv',logs)
        print(f"{model_name} seed={seed} epoch={epoch}/{epochs} loss={loss_total/count:.5f} pseudo_dice={dice_total/count:.4f}",flush=True)
    torch.save({'state_dict':model.state_dict(),'config':config,'epoch':epochs,'torch_version':str(torch.__version__)},out/'last.pt')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4)); axes[0].plot([r['epoch'] for r in logs],[r['train_loss'] for r in logs]); axes[0].set(title='Pseudo-supervised training loss',xlabel='Epoch')
    axes[1].plot([r['epoch'] for r in logs],[r['pseudo_dice'] for r in logs]); axes[1].set(title='Training pseudo Dice (not manual accuracy)',xlabel='Epoch')
    fig.tight_layout(); fig.savefig(out/'training_curves.png',dpi=160); plt.close(fig)
    config.update(complete=True,checkpoint_sha256=sha(out/'last.pt'),best_checkpoint_sha256=sha(out/'best.pt'),
                  best_epoch=best_epoch,best_train_loss=best_loss)
    write_json(out/'run_config.json',config)
    return out/'best.pt'

def predict(manifest,checkpoint,out_dir,device='cuda',split='test',threshold=.5,local_model=None):
    import torch
    from torch.nn import functional as F
    try:
        from .models import build_model
        from ..visualization import save_prediction_panel,overlay
    except ImportError:
        from models import build_model
        from visualization import save_prediction_panel,overlay
    rows=[r for r in read_manifest(manifest) if r['split']==split]
    if not rows: raise ValueError('No annotated evaluation images; prepare actual labels, or predict --split train for unlabeled visualization only')
    checkpoint=Path(checkpoint).resolve()
    checkpoint_hash=sha(checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True); c=saved['config']
    if c.get('implementation')!='source-guided strict-consensus GeoSC suite v2': raise ValueError('Checkpoint comes from a different model implementation')
    model=build_model(c['model'],c['base_channels'],local_model=local_model or c.get('local_model'),pretrained=False).to(device)
    model.load_state_dict(saved['state_dict'],strict=True); model.eval(); dev=torch.device(device)
    out=Path(out_dir); (out/'masks').mkdir(parents=True,exist_ok=True); records=[]
    write_json(out/'results_manifest.json',{'complete':False})
    for r in rows:
        iid=r['image_id']; start=time.perf_counter()
        with Image.open(r['image_path']) as im: image=im.convert('RGB')
        model_image=apply_roi(image,r)
        bottom_fraction=c.get('refinement',{}).get('exclude_bottom_fraction',
            c.get('loss',{}).get('exclude_bottom_fraction',0))
        if bottom_fraction:
            cutoff=int(math.ceil(image.height*(1-bottom_fraction)))
            array=np.asarray(model_image).copy(); array[cutoff:]=0; model_image=Image.fromarray(array)
        x=tensor_image(model_image,c['input_size'],c['normalization']['mean'],c['normalization']['std']).unsqueeze(0).to(device)
        synchronize(torch,dev); before=time.perf_counter()
        with torch.inference_mode():
            logits=model(x); synchronize(torch,dev); forward=time.perf_counter()-before
            probability=F.interpolate(torch.sigmoid(logits),size=(image.height,image.width),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
        pred=probability>=threshold
        if r.get('roi_path'):
            valid=np.asarray(Image.open(r['roi_path']).convert('L'))>0; pred&=valid
        if bottom_fraction: pred[cutoff:]=False
        mask_path=out/'masks'/(iid+'.png')
        Image.fromarray(pred.astype('uint8')*255).save(mask_path)
        sample=out/'final_results'/iid; sample.mkdir(parents=True,exist_ok=True)
        Image.fromarray(pred.astype('uint8')*255).save(sample/'segmentation_mask.png')
        Image.fromarray(np.clip(probability*255,0,255).astype('uint8')).save(sample/'probability.png')
        overlay(image,pred).save(sample/'overlay.png')
        save_prediction_panel(image,pred,sample/'prediction_panel.png',title=c['model']+' / '+iid)
        records.append(dict(image_id=iid,split=split,forward_seconds=forward,pipeline_seconds=time.perf_counter()-start,
                            foreground_fraction=float(pred.mean()),mask_sha256=sha(mask_path)))
    write_csv(out/'inference_timing.csv',records)
    write_json(out/'results_manifest.json',{'complete':True,'checkpoint_path':str(checkpoint),'checkpoint_sha256':checkpoint_hash,
        'checkpoint_epoch':saved['epoch'],'checkpoint_selection':c.get('checkpoint_selection'),
        'manifest_sha256':sha(manifest),'split':split,'manual_reference_masks_read':False,'threshold':threshold,'images':records})
    return out/'masks'


def verify_test_predictions(manifest,checkpoint,predictions,threshold):
    folder=Path(predictions)
    provenance=json.loads((folder/'results_manifest.json').read_text(encoding='utf-8'))
    ids={r['image_id'] for r in read_manifest(manifest) if r['split']=='test'}
    records=provenance.get('images',[])
    expected=dict(complete=True,split='test',manifest_sha256=sha(manifest),
                  checkpoint_sha256=sha(checkpoint),threshold=threshold,manual_reference_masks_read=False)
    if (any(provenance.get(key)!=value for key,value in expected.items())
            or len(records)!=len(ids) or {r['image_id'] for r in records}!=ids):
        raise ValueError('Predictions are incomplete or use a different checkpoint, test set or threshold. Run predict again.')
    for record in records:
        mask=folder/'masks'/(record['image_id']+'.png')
        if not mask.is_file() or record.get('mask_sha256')!=sha(mask):
            raise ValueError(f'Missing or changed predicted mask: {mask}. Run predict again.')
    return folder/'masks'

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('train'); q.add_argument('--manifest',required=True); q.add_argument('--pseudo-dir',required=True); q.add_argument('--out-dir',required=True)
    q.add_argument('--model',default='decoderfpn'); q.add_argument('--seed',type=int,default=13); q.add_argument('--epochs',type=int,default=30)
    q.add_argument('--batch-size',type=int,default=4); q.add_argument('--size',type=int,default=512); q.add_argument('--base-channels',type=int,default=32); q.add_argument('--lr',type=float,default=.001)
    q.add_argument('--device',default='cuda'); q.add_argument('--local-model'); q.add_argument('--pretrained',action='store_true')
    q.add_argument('--loss',choices=['bce_dice','patch_boundary','partition_refine'],default='bce_dice')
    q.add_argument('--supervision-dir'); q.add_argument('--refinement-json',help='JSON file with refinement settings')
    q=sub.add_parser('predict'); q.add_argument('--manifest',required=True); q.add_argument('--checkpoint',required=True); q.add_argument('--out-dir',required=True)
    q.add_argument('--device',default='cuda'); q.add_argument('--split',choices=['train','test'],default='test'); q.add_argument('--threshold',type=float,default=.5); q.add_argument('--local-model')
    a=p.parse_args(); d=vars(a).copy(); d.pop('command')
    if a.command=='train':
        d['model_name']=d.pop('model'); d['loss']={'name':d['loss']}
        settings=d.pop('refinement_json')
        if settings: d['refinement']=json.loads(Path(settings).read_text(encoding='utf-8-sig'))
        fit(**d)
    else: predict(**d)
if __name__=='__main__': main()
