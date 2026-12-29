from pathlib import Path
import zipfile
base=Path(__file__).resolve().parent
root=base.parent
files=[p for p in base.iterdir() if p.suffix in ('.py','.csv','.pt','.png','.md','.json')
       and not p.stem.endswith('_preview') and p.name!='field.png']
files.extend(base/f'fold_{cond}.npz' for cond in ['ar','white'])
for folder,patterns in [
    ('M6_PhysicsCoupled/data',['LICENSE','README','SOURCES.md','viking_initial_vp_12.5m.npy']),
    ('Section_v1',['evaluate.py','sha256.csv','README.md','*/section.npz']),
    ('T6_Parallel/scripts',['physics_ops.py','datasets.py']),
    ('T9_0',['model.py','benchmark.py','physics_*.pt']),
    ('T9_1',['deep.py','test_sections.py','tf_*.pt']),
    ('T9_2',['lateral.py','score92.py','open_*.pt','full_*.pt']),
    ('T9_3',['refine.py','score93.py','probe.py','predict93.py','single_*.pt','*/T93_*.npy']),
    ('T10',['fit10.py','mixed10.py','joint.py','mixed_*.pt','joint_*.pt','probe.csv','*/T10_*.npy','requirements.txt','predict10.py'])
]:
    for pattern in patterns:
        paths=list((root/folder).glob(pattern))
        assert paths,pattern
        files.extend(paths)
with zipfile.ZipFile(base/'T10_validation.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in files:z.write(p,p.relative_to(root))
with zipfile.ZipFile(base/'T10_validation.zip') as z:
    assert z.testzip() is None
    assert not any(n.endswith(('field.png','field_local.npz','.segy')) for n in z.namelist())
    print(len(z.namelist()),(base/'T10_validation.zip').stat().st_size)
