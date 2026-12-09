import os,pathlib,subprocess,requests
base=pathlib.Path('/root/autodl-tmp/ai-infra')
p=base/'results/adaserve/rustup-init'
r=requests.get('https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init',timeout=120)
r.raise_for_status();p.write_bytes(r.content);p.chmod(0o755)
env=dict(os.environ,CARGO_HOME=str(base/'envs/adaserve-cargo'),RUSTUP_HOME=str(base/'envs/adaserve-rustup'),RUSTUP_DIST_SERVER='https://rsproxy.cn',RUSTUP_UPDATE_ROOT='https://rsproxy.cn/rustup')
subprocess.run([str(p),'-y','--no-modify-path','--profile','minimal','--default-toolchain','1.82.0'],env=env,check=True)
