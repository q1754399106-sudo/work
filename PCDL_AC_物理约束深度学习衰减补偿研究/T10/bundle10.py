from pathlib import Path
import zipfile
from importlib.metadata import version
here=Path(__file__).resolve().parent
root=here.parent
(here/'requirements.txt').write_text(''.join(k+'=='+version(k).split('+')[0]+'\n' for k in ('numpy','scipy','torch','matplotlib','Pillow')))
files=[f for f in here.rglob('*') if f.suffix in ('.py','.csv','.pt','.npy','.npz','.md','.png','.txt') and not f.stem.endswith(('_preview','_check'))]
for sub,names in [
    ('T9_0',['model.py','benchmark.py','physics_91.pt','physics_92.pt','physics_93.pt']),
    ('T6_Parallel/scripts',['physics_ops.py','datasets.py']),
    ('T9_1',['deep.py','test_sections.py','tf_91.pt','tf_92.pt','tf_93.pt']),
    ('T9_2',['lateral.py','score92.py']+[f'{mode}_{s}.pt' for mode in ('open','full') for s in (91,92,93)]),
    ('T9_3',['refine.py','score93.py','probe.py','probe.csv','paired.csv']),
    ('Section_v1',['evaluate.py','sha256.csv'])]:
    files.extend(root/sub/n for n in names)
for name in ('control','marmousi'):
    files.extend(root/'Section_v1'/name/n for n in ('section.npz','observed.npy'))
    files.extend(root/'T9_3'/name/f'T93_{s}.npy' for s in (91,92,93))
    files.append(root/'T9_3'/name/'scores.csv')
with zipfile.ZipFile(here/'T10.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f,f.relative_to(root))
with zipfile.ZipFile(here/'T10.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),(here/'T10.zip').stat().st_size)
