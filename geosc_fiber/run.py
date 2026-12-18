"""One entry point for the user's requested experiments, with explicit stages."""
import argparse
from dataclasses import fields
import json
from pathlib import Path
import subprocess
import sys
try:
    from .shared import ROOT,write_json,sha,read_manifest
    from .experiments.experiments import CASES, EXTERNAL, GROUPS, MODULE_COMPARISONS, expand
    from .measurement.sem_routing import load_routes
except ImportError:
    from shared import ROOT,write_json,sha,read_manifest
    from experiments import CASES, EXTERNAL, GROUPS, MODULE_COMPARISONS, expand
    from sem_routing import load_routes

def config_load(path):
    p=Path(path).resolve(); c=json.loads(p.read_text(encoding='utf-8-sig'))
    for key in ['manifest','features_dir','output_root','dino_repo','dino_weights','pseudo_root','pseudo_source_snapshot']:
        if c.get(key):
            x=Path(c[key]); c[key]=str((x if x.is_absolute() else p.parent/x).resolve())
    for name, value in c.get('model_paths', {}).items():
        if value:
            c['model_paths'][name] = str((p.parent / value).resolve())
    for options in c.get('external', {}).values():
        for key in ('repo', 'checkpoint', 'config', 'mapping', 'vote_models'):
            if options.get(key):
                options[key] = str((p.parent / options[key]).resolve())
        interpreter = options.get('python')
        if interpreter and ('/' in interpreter or '\\' in interpreter):
            options['python'] = str((p.parent / interpreter).resolve())
    sem_settings=c.get('sem_scale',{})
    if sem_settings.get('manual_csv'):
        sem_settings['manual_csv']=str((p.parent/sem_settings['manual_csv']).resolve())
    return c

def external_command(c,method,split,out_dir):
    options=c.get('external',{}).get(method)
    if not options: raise ValueError(f'Set external.{method} paths in configuration before running this official model')
    argv=[options.get('python') or sys.executable, '-m', 'geosc_fiber.experiments.external_models','--method',method,'--manifest',c['manifest'],'--out-dir',str(out_dir),'--split',split]
    for key in ['repo','checkpoint','config','mapping','vote_models','foreground_ids']:
        if options.get(key) is not None:
            value=options[key]
            if key=='foreground_ids' and isinstance(value,list): value=','.join(map(str,value))
            argv.extend(['--'+key.replace('_','-'),str(value)])
    argv.extend(options.get('arguments',[]))
    return argv

def external(c,method,seed,check=False,split='test',out_override=None):
    out=Path(out_override) if out_override else Path(c['output_root'])/'results'/method/f'seed_{seed}'/'predictions'
    argv=external_command(c,method,split,out)
    if check: argv.append('--check-only')
    subprocess.run(argv,check=True,cwd=ROOT)
    return out/'masks'

def check_pseudo_rule(directory,manifest,rule_version,split,features_dir=None,sem_settings=None,
                      expected_selection=None,expected_mode=None):
    metadata=json.loads((directory/'pseudo_metadata.json').read_text(encoding='utf-8'))
    if (not metadata.get('complete') or metadata.get('rule_version')!=rule_version
            or metadata.get('manifest_sha256')!=sha(manifest) or metadata.get('split')!=split):
        raise ValueError('Pseudo masks use an old or mismatched rule/split. Generate them in a new output directory.')
    if expected_selection is not None and (metadata.get('selection')!=expected_selection
            or metadata.get('mode')!=expected_mode or metadata.get('filter_candidates') is not True):
        raise ValueError('Pseudo masks use different selection settings. Generate them in a new output directory.')
    if sem_settings and sem_settings.get('enabled'):
        rows=[r for r in read_manifest(manifest) if r['split']==split]
        _,report=load_routes(manifest,features_dir,split,rows,sem_settings)
        if metadata.get('sem_route_report_sha256')!=sha(report):
            raise ValueError('Pseudo masks use a different SEM routing plan. Generate them in a new output directory.')

def run_cases(c,names,seeds,stages,keep_going=False):
    try:
        from .pseudo_masks.pseudo import resolve_selection,selection_signature,generate
        from .segmentation.train import fit,predict,resolve_checkpoint,verify_test_predictions
        from .evaluation.evaluation import evaluate,aggregate
        from .segmentation.losses import normalize_loss_config
        from .segmentation.train_visualization import export_training_predictions
        from .experiments.experiment_inputs import pseudo_directory,verify_reused_pseudo
        from .segmentation.refinement import make_cache,verify_cache,normalize_refinement_config
    except ImportError:
        from pseudo import resolve_selection,selection_signature,generate
        from train import fit,predict,resolve_checkpoint,verify_test_predictions
        from evaluation import evaluate,aggregate
        from losses import normalize_loss_config
        from train_visualization import export_training_predictions
        from experiment_inputs import pseudo_directory,verify_reused_pseudo
        from refinement import make_cache,verify_cache,normalize_refinement_config
    root=Path(c['output_root']); statuses=[]
    sem_settings=c.get('sem_scale',{})
    routed=bool(sem_settings.get('enabled'))
    for name in expand(names):
        for seed in seeds:
            out=root/'results'/name/f'seed_{seed}'
            try:
                if 'visualize_train' in stages and (name in EXTERNAL or not CASES[name]['model']):
                    raise ValueError('visualize_train requires a locally trained model, e.g. --cases geosc')
                if 'refine' in stages and (name in EXTERNAL or not CASES[name]['model']):
                    raise ValueError('refine requires a locally trained model and loss.name=partition_refine')
                if set(stages)=={'visualize_train'}:
                    trained=json.loads((out/'training'/'run_config.json').read_text(encoding='utf-8'))
                    if normalize_loss_config(trained.get('loss'))!=normalize_loss_config(c.get('loss')):
                        raise ValueError('Checkpoint training used a different loss; use its matching configuration')
                    if normalize_loss_config(trained.get('loss'))['name']=='partition_refine' and normalize_refinement_config(trained.get('refinement'))!=normalize_refinement_config(c.get('refinement')):
                        raise ValueError('Checkpoint training used different refinement settings')
                    export_training_predictions(c['manifest'],out/'training',out/'train_predictions',
                        device=c.get('device','cuda'),threshold=c.get('threshold',.5),
                        expected_model=CASES[name]['model'],expected_seed=seed)
                    statuses.append(dict(case=name,seed=seed,status='completed',stages=stages))
                    continue
                if name in EXTERNAL:
                    if any(s in stages for s in ['pseudo','train']):
                        print(f'{name}: official transfer inference; local GeoSC train/pseudo stages do not apply',flush=True)
                    masks=out/'predictions'/'masks'
                    if 'predict' in stages: masks=external(c,name,seed)
                else:
                    case=CASES[name]; mode=case['pseudo']; pseudo_out=pseudo_directory(c,mode,seed)
                    masks=out/'predictions'/'masks'
                    parameters=resolve_selection(c.get('selection'),routed)
                    loss_options=normalize_loss_config(c.get('loss'))
                    partition=loss_options['name']=='partition_refine'
                    refinement_options=normalize_refinement_config(c.get('refinement')) if partition else None
                    supervision_out=root/'supervision'/mode/f'seed_{seed}'/'train'
                    if 'refine' in stages and not partition:
                        raise ValueError('refine requires loss.name=partition_refine; use config_partition.json')
                    rule_version,expected_selection=selection_signature(mode,parameters,routed=routed)
                    rule_args=(c['features_dir'],sem_settings,expected_selection,mode)
                    pg=dict(params=parameters,clusters=c.get('clusters',2),kmeans_iterations=c.get('kmeans_iterations',50),
                        tau=c.get('tau',.15),spatial_weight=c.get('spatial_weight',.05),
                        sem_settings=sem_settings,expected_long_edge=c.get('feature_size'))
                    if 'pseudo' in stages and case['model']:
                        if c.get('reuse_pseudo_readonly'):
                            verify_reused_pseudo(c,pseudo_out)
                            check_pseudo_rule(pseudo_out,c['manifest'],rule_version,'train',*rule_args)
                            print(f'{name} seed={seed}: reusing verified read-only pseudo labels {pseudo_out}',flush=True)
                        else:
                            generate(c['manifest'],c['features_dir'],pseudo_out,mode,'train',seed,**pg)
                    if partition and any(stage in stages for stage in ('refine','train')):
                        verify_reused_pseudo(c,pseudo_out)
                        check_pseudo_rule(pseudo_out,c['manifest'],rule_version,'train',*rule_args)
                        make_cache(c['manifest'],pseudo_out/'masks',supervision_out,refinement_options)
                    if 'train' in stages and case['model']:
                        verify_reused_pseudo(c,pseudo_out)
                        check_pseudo_rule(pseudo_out,c['manifest'],rule_version,'train',*rule_args)
                        model=case['model']; model_path=c.get('model_paths',{}).get(model)
                        rate_key = 'unet' if name in MODULE_COMPARISONS else model
                        learning_rate = c.get('learning_rates', {}).get(rate_key, c.get('learning_rate', .001))
                        saved_config=out/'training'/'run_config.json'
                        signature=dict(model=model,seed=seed,epochs=c.get('epochs',30),batch_size=c.get('batch_size',4),input_size=c.get('input_size',512),
                            base_channels=c.get('base_channels',32),learning_rate=learning_rate,
                            manifest_sha256=sha(c['manifest']),pseudo_metadata_sha256=sha(pseudo_out/'pseudo_metadata.json'),local_model=str(model_path) if model_path else None,pretrained=bool(model_path))
                        if partition:
                            signature.update(refinement=refinement_options,supervision_metadata_sha256=sha(supervision_out/'metadata.json'))
                        if saved_config.exists():
                            saved=json.loads(saved_config.read_text(encoding='utf-8'))
                            if (not saved.get('complete') or not (out/'training'/'last.pt').is_file()
                                    or any(saved.get(k)!=v for k,v in signature.items())
                                    or normalize_loss_config(saved.get('loss'))!=loss_options):
                                raise ValueError('Existing training is incomplete or uses different settings. Change output_root for a new run.')
                            if saved.get('checkpoint_sha256')!=sha(out/'training'/'last.pt'): raise ValueError('Existing checkpoint hash differs')
                            resolve_checkpoint(out/'training',c['manifest'],require_best=True)
                            print(f'{name} seed={seed}: reusing verified completed training',flush=True)
                        else:
                            fit(c['manifest'],pseudo_out/'masks',out/'training',model,seed,
                                epochs=c.get('epochs',30),batch_size=c.get('batch_size',4),size=c.get('input_size',512),
                                base_channels=c.get('base_channels',32),lr=learning_rate,
                                device=c.get('device','cuda'),local_model=model_path,pretrained=bool(model_path),loss=loss_options,
                                refinement=refinement_options,supervision_dir=supervision_out if partition else None)
                    if case['model'] and any(stage in stages for stage in ('train','visualize_train')):
                        export_training_predictions(c['manifest'],out/'training',out/'train_predictions',
                            device=c.get('device','cuda'),threshold=c.get('threshold',.5),
                            expected_model=case['model'],expected_seed=seed)
                    if case['model'] and any(stage in stages for stage in ('predict','evaluate')):
                        verify_reused_pseudo(c,pseudo_out)
                        trained=json.loads((out/'training'/'run_config.json').read_text(encoding='utf-8'))
                        if normalize_loss_config(trained.get('loss'))!=loss_options:
                            raise ValueError('Checkpoint training used a different loss; use its matching configuration')
                        if partition:
                            if normalize_refinement_config(trained.get('refinement'))!=refinement_options:
                                raise ValueError('Checkpoint training used different refinement settings')
                            verify_cache(c['manifest'],pseudo_out/'masks',supervision_out,refinement_options)
                            if trained.get('supervision_metadata_sha256')!=sha(supervision_out/'metadata.json'):
                                raise ValueError('Checkpoint training used different soft supervision')
                        pseudo_metadata=pseudo_out/'pseudo_metadata.json'
                        if routed or pseudo_metadata.is_file():
                            check_pseudo_rule(pseudo_out,c['manifest'],rule_version,'train',*rule_args)
                        if routed:
                            if trained.get('pseudo_metadata_sha256')!=sha(pseudo_metadata):
                                raise ValueError('Checkpoint training used different routed pseudo labels')
                        checkpoint=resolve_checkpoint(out/'training',c['manifest'],require_best=True)
                        threshold=c.get('threshold',.5)
                        if 'predict' in stages:
                            predict(c['manifest'],checkpoint,out/'predictions',c.get('device','cuda'),threshold=threshold)
                        if 'evaluate' in stages:
                            masks=verify_test_predictions(c['manifest'],checkpoint,out/'predictions',threshold)
                    elif not case['model']:
                        masks=out/'direct_prediction'/'masks'
                        if 'predict' in stages:
                            masks=generate(c['manifest'],c['features_dir'],out/'direct_prediction',mode,'test',seed,**pg)
                        if 'evaluate' in stages:
                            check_pseudo_rule(out/'direct_prediction',c['manifest'],rule_version,'test',*rule_args)
                if 'evaluate' in stages: evaluate(c['manifest'],masks,out/'evaluation',name,seed)
                statuses.append(dict(case=name,seed=seed,status='completed',stages=stages))
            except Exception as e:
                statuses.append(dict(case=name,seed=seed,status='failed',error=f'{type(e).__name__}: {e}'))
                write_json(root/'run_status.json',statuses)
                if not keep_going: raise
                print(f'{name} failed: {e}',file=sys.stderr,flush=True)
    write_json(root/'run_status.json',statuses)
    if 'evaluate' in stages and any(r['status']=='completed' for r in statuses): aggregate(root/'results',root/'tables')
    if any(r['status']=='failed' for r in statuses): raise SystemExit(2)

def main():
    p=argparse.ArgumentParser(description=__doc__); s=p.add_subparsers(dest='command',required=True)
    s.add_parser('list')
    q=s.add_parser('prepare'); q.add_argument('args',nargs=argparse.REMAINDER)
    q=s.add_parser('features'); q.add_argument('--config',required=True); q.add_argument('--split',choices=['train','test','all'],default='all')
    q=s.add_parser('configure'); q.add_argument('--config',required=True)
    for key in ('manifest','features-dir','output-root','dino-repo','dino-weights'): q.add_argument('--'+key,required=True)
    q=s.add_parser('run'); q.add_argument('--config',required=True); q.add_argument('--cases',nargs='+',default=['geosc'])
    q.add_argument('--seeds',default='13'); q.add_argument('--stages',default='pseudo,train,predict,evaluate'); q.add_argument('--keep-going',action='store_true')
    q=s.add_parser('check-external'); q.add_argument('--config',required=True); q.add_argument('--method',choices=EXTERNAL,required=True)
    a=p.parse_args()
    if a.command=='list':
        print(json.dumps({'local':CASES,'official_methods':EXTERNAL,'groups':GROUPS},ensure_ascii=False,indent=2)); return
    if a.command=='prepare':
        arguments=a.args[1:] if a.args and a.args[0]=='--' else a.args
        subprocess.run([sys.executable, '-m', 'geosc_fiber.data', *arguments], cwd=ROOT, check=True); return
    if a.command=='configure':
        target=Path(a.config).resolve()
        if target.exists(): raise FileExistsError(f'Configuration exists: {target}')
        c=config_load(ROOT / 'configs' / 'geosc.json')
        for key in ('manifest','features_dir','output_root','dino_repo','dino_weights'):
            c[key]=str(Path(getattr(a,key)).resolve())
        write_json(target,c); print(target); return
    c=config_load(a.config)
    if a.command=='features':
        try: from .pseudo_masks.pseudo import cache_features
        except ImportError: from pseudo import cache_features
        cache_features(c['manifest'],c['features_dir'],c['dino_repo'],c['dino_weights'],
                       c.get('device','cuda'),c.get('feature_size',448),a.split,c.get('sem_scale',{}))
    elif a.command=='check-external': external(c,a.method,13,True)
    else:
        stages=a.stages.split(',')
        if not set(stages)<=set(['pseudo','refine','train','predict','evaluate','visualize_train']): p.error('Invalid stage')
        run_cases(c,a.cases,[int(x) for x in a.seeds.split(',')],stages,a.keep_going)
if __name__=='__main__': main()
