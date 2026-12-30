from pathlib import Path
import zipfile
here=Path(__file__).resolve().parents[1]
base=here.parent/'baseline'
files=[]
for pat in ('*.md','*.png','scripts/*.py','results/*.csv','results/*.json','results/*.npy','weights/*.pt'):
    files.extend(here.glob(pat))
for pat in ('T10_1/*.py','T10_1/full_*.pt','T10_1/*_9?.npy','T10_1/field_meta.json','T10_1/scores.csv',
            'T10/*.py','T10/mixed_*.pt','T10_validation/*.py','T10_validation/viking*.npz',
            'M6_PhysicsCoupled/data/*','Section_v1/evaluate.py','Section_v1/sha256.csv','Section_v1/*/section.npz',
            'T6_Parallel/scripts/*.py','T9_*/*.py'):
    files.extend((p for p in base.glob(pat) if p.is_file() and 'local_' not in p.name))
target=here/'T102.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as out:
    for p in sorted(set(files)):
        assert p.suffix.lower() not in ('.segy','.sgy') and not ('field' in p.name and p.suffix in ('.npy','.npz','.png'))
        out.write(p,p.relative_to(here.parent))
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    print(len(z.namelist()),target.stat().st_size)

