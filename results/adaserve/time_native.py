#!/usr/bin/env python3
import datetime,json,resource,subprocess,sys,time
from pathlib import Path
start=time.monotonic();start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()
r=subprocess.run(sys.argv[2:]);usage=resource.getrusage(resource.RUSAGE_CHILDREN)
Path(sys.argv[1]).write_text(json.dumps({'started_utc':start_utc,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'wall_seconds':time.monotonic()-start,'user_cpu_seconds':usage.ru_utime,'system_cpu_seconds':usage.ru_stime,'max_rss_kib':usage.ru_maxrss,'exit_code':r.returncode,'scope':'Native child process, including model loading; GPU lock queue time excluded; no GPU-memory measurement.'},indent=2)+'\n')
sys.exit(r.returncode if r.returncode>=0 else 128-r.returncode)
