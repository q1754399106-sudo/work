"""Bundle only files used by T9.2, including the immutable reference inputs."""
import zipfile
from pathlib import Path
import numpy as np
from importlib.metadata import version

here=Path(__file__).resolve().parent
root=here.parent
(here/'requirements.txt').write_text(''.join(k+'=='+version(k).split('+')[0]+'\n' for k in ('numpy','scipy','torch','matplotlib','Pillow')))
files=[f for f in here.rglob('*') if f.suffix in ('.py','.csv','.pt','.npy','.md','.png','.txt') and not f.stem.endswith(('_preview','_check'))]
files.extend(root/'T9_0'/n for n in ('model.py','benchmark.py','physics_91.pt','physics_92.pt','physics_93.pt'))
files.extend(root/'T6_Parallel/scripts'/n for n in ('physics_ops.py','datasets.py'))
files.extend(root/'T9_1'/n for n in ('deep.py','test_sections.py','tf_91.pt','tf_92.pt','tf_93.pt'))
files.extend(root/'Section_v1'/n for n in ('evaluate.py','sha256.csv'))
for name in ('control','marmousi'):
    files.extend(root/'Section_v1'/name/n for n in ('section.npz','observed.npy'))
    files.extend(root/'T9_1'/name/f'T91_{s}.npy' for s in (91,92,93))
with zipfile.ZipFile(here/'T9_2.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f,f.relative_to(root))
with zipfile.ZipFile(here/'T9_2.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),(here/'T9_2.zip').stat().st_size)
