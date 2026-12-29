"""After downloading all M6 release files, run python scripts/restore_assets.py <directory>."""
from pathlib import Path
import hashlib,shutil,sys,json,zipfile,tempfile
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if __name__=='__main__':
    root=Path(sys.argv[1])
    meta=json.loads(Path('config/release.json').read_text(encoding='utf8'))
    for f,a in meta['files'].items():
        p=root/f
        if digest(p)!=a:raise ValueError(f)
    for k in meta['zip']:
        with tempfile.TemporaryFile() as out:
            for f in sorted(meta['files']):
                if f==k or f.startswith(k+'.'):
                    with (root/f).open('rb') as r:shutil.copyfileobj(r,out)
            out.seek(0)
            if hashlib.file_digest(out,'sha256').hexdigest()!=meta['zip'][k]:raise ValueError(k)
            with zipfile.ZipFile(out) as z:
                for m in z.infolist():
                    dest=Path(m.filename)
                    if not dest.resolve().is_relative_to(Path.cwd()) or dest.parts[0] not in ['data','reference56','checkpoints']:raise ValueError(dest)
                    if dest.exists():
                        with z.open(m) as r:
                            if hashlib.file_digest(r,'sha256').hexdigest()!=digest(dest):raise FileExistsError(dest)
                    else:z.extract(m)
            print('restored',k)
