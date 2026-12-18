import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

def read_manifest(path):
    path=Path(path).resolve()
    with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    ids=set(); hashes={}
    for r in rows:
        ident=r['image_id']
        if not ident or any(c in ident for c in '/\\:*?"<>|') or ident.casefold() in ids: raise ValueError('Unsafe or duplicate image_id')
        ids.add(ident.casefold())
        if r['split'] not in {'train','test'}: raise ValueError('This protocol uses train=unannotated and test=annotated only')
        for key in ['image_path','mask_path','roi_path']:
            if r.get(key):
                p=Path(r[key]); r[key]=str((p if p.is_absolute() else path.parent/p).resolve())
        if not Path(r['image_path']).is_file(): raise FileNotFoundError(r['image_path'])
        if r['split']=='train' and r.get('mask_path'): raise ValueError('Annotated data must be evaluation only')
        if r['split']=='test' and (not r.get('mask_path') or not Path(r['mask_path']).is_file()): raise ValueError('Evaluation requires an actual manual reference mask')
        h=r.get('pixel_sha256') or r.get('sha256')
        if h and h in hashes and hashes[h]!=r['split']: raise ValueError('Identical image occurs in train and evaluation')
        if h: hashes[h]=r['split']
    return rows

def write_csv(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); rows=list(rows)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
