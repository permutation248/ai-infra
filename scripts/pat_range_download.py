import concurrent.futures
import hashlib
import os
import sys
import time
import urllib.request
import zipfile

url, dest = sys.argv[1:3]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 16
headers = {"Range": "bytes=0-0", "Accept-Encoding": "identity"}
with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
    actual_url = r.url
    total = int(r.headers["Content-Range"].split("/")[-1])
tmp = dest + ".download"
fd = os.open(tmp, os.O_CREAT | os.O_RDWR, 0o644)
os.ftruncate(fd, total)
chunk = 4 * 1024 * 1024
tasks = [(a, min(a + chunk, total) - 1) for a in range(0, total, chunk)]
start = time.time()
def get(part):
    a, b = part
    for attempt in range(4):
        try:
            req = urllib.request.Request(actual_url, headers={"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=60) as r:
                assert r.status == 206, r.status
                data = r.read()
            assert len(data) == b - a + 1, (a, b, len(data))
            os.pwrite(fd, data, a)
            return len(data)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)
done = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    for f in concurrent.futures.as_completed([pool.submit(get, p) for p in tasks]):
        done += f.result()
        print(f"download {done}/{total} bytes {done/(time.time()-start)/1024**2:.2f} MiB/s", flush=True)
os.close(fd)
os.replace(tmp, dest)
if dest.endswith(".whl"):
    with zipfile.ZipFile(dest) as z:
        bad = z.testzip()
        assert bad is None, bad
with open(dest, "rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
print("SHA256", digest, dest, flush=True)
