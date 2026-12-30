from pathlib import Path
import zipfile,tempfile
home=Path(__file__).resolve().parents[1]
target=home/'T103.zip'
files=[]
for pat in ['*.md','*.png','scripts/*.py','results/**/*.csv','results/**/*.json','results/**/*.py','results/**/*_example.npz']:
    files+=list(home.glob(pat))
for pat in ['T102_WeakCoherent/scripts/*.py','T102_WeakCoherent/results/summary.csv','baseline/T10_1/*.py','baseline/T10_1/full_*.pt','baseline/T10_1/field_meta.json','baseline/T10/*.py','baseline/T10_validation/*.py','baseline/T10_validation/viking*.npz','baseline/M6_PhysicsCoupled/data/*','baseline/Section_v1/evaluate.py','baseline/Section_v1/sha256.csv','baseline/Section_v1/*/section.npz','baseline/T6_Parallel/scripts/*.py','baseline/T9_*/*.py']:
    files+=list(home.parent.glob(pat))
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in sorted(set(files)):
        assert 'cache' not in p.parts and p.suffix not in ('.sgy','.segy')
        assert 'field' not in p.name or p.suffix in ('.py','.json')
        if p.is_file():z.write(p,p.relative_to(home.parent))
with tempfile.TemporaryDirectory(dir=home/'cache') as folder:
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        z.extractall(folder)
    import sys
    sys.path.insert(0,str(Path(folder)/home.name/'scripts'))
    from model103 import run,np,BASE
    from data103 import cases
    assert Path(folder).resolve() in BASE.resolve().parents
    for name,i,y,t,d,q in cases():
        if name=='held_ar_0.65':
            out,diag=run(y)
            assert diag['accepted'] and np.isfinite(out).all() and out.shape==y.shape
            print('Replay OK',diag['z'],out.shape,target.stat().st_size)
            break
