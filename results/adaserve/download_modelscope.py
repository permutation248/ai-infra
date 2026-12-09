#!/usr/bin/env python3
"""Download Qwen's official ModelScope files, pinning and verifying every file."""
import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import quote
import requests

def download(model, dest):
    root = dest / model.split('/')[-1].lower()
    root.mkdir(parents=True, exist_ok=True)
    url = f'https://modelscope.cn/api/v1/models/{model}/repo/files'
    r = requests.get(url, params={'Revision':'master','Recursive':'true'}, timeout=45)
    r.raise_for_status()
    data = r.json()
    assert data.get('Success'), data
    files = [f for f in data['Data']['Files'] if f['Type']=='blob' and
             (f['Path'].endswith(('.safetensors','.json','.txt','.model')) or f['Path']=='LICENSE')]
    manifest = {'model_id':model, 'metadata_url':r.url, 'provider':'official Qwen ModelScope mirror',
                'metadata':data, 'files':[]}
    for f in files:
        path = root / f['Path']
        path.parent.mkdir(parents=True, exist_ok=True)
        path_url=f"https://modelscope.cn/models/{model}/resolve/{f['Revision']}/{quote(f['Path'])}"
        success=False
        for attempt in range(4):
            try:
                if not path.exists() or path.stat().st_size != f['Size']:
                    with requests.get(path_url,stream=True,timeout=(30,180)) as res:
                        res.raise_for_status()
                        tmp=path.with_name(path.name+'.part')
                        with tmp.open('wb') as out:
                            for chunk in res.iter_content(8*1024*1024): out.write(chunk)
                        assert tmp.stat().st_size==f['Size'], (tmp.stat().st_size,f['Size'])
                        tmp.replace(path)
                sha=hashlib.sha256()
                with path.open('rb') as inp:
                    for chunk in iter(lambda:inp.read(8*1024*1024),b''):sha.update(chunk)
                assert sha.hexdigest()==f['Sha256'],f'SHA256 mismatch {path}'
                success=True
                break
            except Exception as e:
                print(json.dumps({'model':model,'file':f['Path'],'attempt':attempt,'error':str(e)}),flush=True)
                if attempt==3: raise
                time.sleep(2**attempt)
        assert success
        manifest['files'].append({'path':f['Path'],'revision':f['Revision'],'sha256':f['Sha256'],'size':f['Size'],'url':path_url})
        print(json.dumps({'model':model,'file':f['Path'],'bytes':f['Size'],'status':'verified'}),flush=True)
        (root/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return model

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('models',nargs='+')
    a=p.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for model in pool.map(lambda m:download(m,a.destination),a.models): print('COMPLETED',model,flush=True)
