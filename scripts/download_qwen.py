import concurrent.futures, hashlib, json, pathlib, subprocess, time, urllib.request
base = pathlib.Path('/root/autodl-tmp/ai-infra')
dest = base / 'models/Qwen3-0.6B'
dest.mkdir(parents=True, exist_ok=True)
api = 'https://modelscope.cn/api/v1/models/Qwen/Qwen3-0.6B/repo/files?Revision=master&Recursive=true'
meta = json.load(urllib.request.urlopen(api, timeout=60))
(dest / 'download_manifest.json').write_text(json.dumps({'source': api, 'fetched_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'metadata': meta}, indent=2))
files = [f for f in meta['Data']['Files'] if f['Type'] == 'blob' and f['Path'] != '.gitattributes']
def download(f):
    out = dest / f['Path']
    rev = f['Revision']
    url = f'https://www.modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/{rev}/{f["Path"]}'
    part = out.with_suffix(out.suffix+'.part')
    if not out.exists():
        subprocess.run(['curl','-fL','--retry','4','--retry-delay','2','--connect-timeout','20','--max-time','1800','-C','-','-o',str(part),url], check=True)
        part.replace(out)
    digest = hashlib.file_digest(out.open('rb'), 'sha256').hexdigest()
    assert out.stat().st_size == f['Size'], (f['Path'],'size mismatch')
    assert digest == f['Sha256'], (f['Path'],'hash mismatch',digest,f['Sha256'])
    print(json.dumps({'file':f['Path'],'bytes':f['Size'],'sha256':digest,'revision':rev}),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(download, files))
(base/'status/qwen3-0.6b.ready').write_text('All files verified against official ModelScope SHA256 metadata\n')
print('MODEL_DOWNLOAD_VERIFIED',flush=True)
