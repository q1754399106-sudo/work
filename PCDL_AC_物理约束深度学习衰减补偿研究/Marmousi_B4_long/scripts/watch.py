import subprocess,sys,time
from pathlib import Path
for ep in (30,50,100,150,180):
    while not Path(f'out/X3_{ep}.json').exists():
        if time.time()-Path('train.log').stat().st_mtime>1200:raise RuntimeError('check train.log')
        time.sleep(10)
    subprocess.run([sys.executable,'scripts/report.py'],check=True)
    if ep in (30,180):subprocess.run([sys.executable,'scripts/verify.py',str(ep)],check=True)
