from pathlib import Path
import zipfile
p=Path(__file__).resolve().parent
with zipfile.ZipFile(p/'A7_Section_v1.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    files=[f for f in p.iterdir() if f.suffix in ('.py','.npy','.csv','.log','.png','.md')]
    files+=[p.parent/'Section_v1'/'sha256.csv']
    for c in ['control','marmousi']:
        files.extend([p.parent/'Section_v1'/c/f for f in ['section.npz','observed.npy']])
        files.append(p.parent/'A6_v1'/f'{c}_A6.1_0.npy')
    for f in files:z.write(f,f.relative_to(p.parent))
with zipfile.ZipFile(p/'A7_Section_v1.zip') as z:
    print(len(z.namelist()),z.testzip())
