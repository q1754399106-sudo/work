from pathlib import Path
import zipfile
base=Path(__file__).resolve().parent
root=base.parent
files=[p for p in base.iterdir() if p.suffix in ('.py','.csv','.pt','.png','.md','.json')
       and not p.stem.endswith('_preview') and p.name not in ('field.png','inspect101.py','refresh.py','screen.py')]
files.extend(p for p in base.glob('*.npy') if not p.name.startswith('local_'))
for folder,patterns in [
    ('M6_PhysicsCoupled/data',['LICENSE','README','SOURCES.md','viking_initial_vp_12.5m.npy']),
    ('Section_v1',['evaluate.py','sha256.csv','README.md','*/section.npz','*/observed.npy']),
    ('T6_Parallel/scripts',['physics_ops.py','datasets.py']),
    ('T9_0',['model.py','benchmark.py']),
    ('T9_1',['deep.py','test_sections.py']),
    ('T9_2',['lateral.py','score92.py']),
    ('T9_3',['refine.py','score93.py','probe.py','predict93.py']),
    ('T10',['fit10.py','mixed10.py','joint.py','mixed_*.pt','probe.csv','paired.csv','*/T10_*.npy','requirements.txt']),
    ('T10_validation',['validation.py','field.py','standard.csv','external.csv','field.csv','repeat.csv','field_meta.json','viking_*.npz'])
]:
    for pattern in patterns:
        paths=list((root/folder).glob(pattern))
        assert paths,pattern
        files.extend(paths)
with zipfile.ZipFile(base/'T10_1.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in files:z.write(p,p.relative_to(root))
with zipfile.ZipFile(base/'T10_1.zip') as z:
    assert z.testzip() is None
    assert not any('local_' in n or n.endswith(('field.png','.segy')) for n in z.namelist())
    print(len(z.namelist()),(base/'T10_1.zip').stat().st_size)

