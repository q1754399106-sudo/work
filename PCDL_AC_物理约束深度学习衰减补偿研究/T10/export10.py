"""Export only inference dependencies, without any source-tree imports or training initializers."""
import ast
import zipfile
from pathlib import Path
here=Path(__file__).resolve().parent
text="""\"\"\"T10 standalone inference. Generated from the project modules by export10.py.\"\"\"
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
from typing import Union,Optional
import math
import argparse
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
DT=.002
SEEDS=(91,92,93)
"""
for path,symbols in [
 ('T6_Parallel/scripts/physics_ops.py','build_attenuation_matrix'),
 ('T9_0/model.py','operators prepare scan BiSSM Residual T90'),
 ('T9_1/deep.py','inverse ramp TF Correction'),
 ('T9_2/lateral.py','band smooth shifts warp propagate aggregate context Refiner protection'),
 ('T9_3/refine.py','power'),
 ('T10/joint.py','Noise whiten precision wavelet Inversion load10 tiled invert'),
 ('T10/predict10.py','predict')]:
    src=(here.parent/path).read_text(encoding='utf-8-sig')
    lines=src.splitlines()
    for node in ast.parse(src).body:
        if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in symbols.split():
            start=min([node.lineno]+[x.lineno for x in node.decorator_list])-1
            part='\n'.join(lines[start:node.end_lineno])
            if node.name=='Inversion':
                part=part.replace('def __init__(self,init_seed=None):','def __init__(self):')
                start=part.index('        if init_seed is None:')
                end=part.index('        self.noise=Noise()')
                part=part[:start]+'''        self.encoder=T90('physics')
        self.dual=Correction()
        self.edge=Refiner('full')
        self.dip=Refiner('open')
'''+part[end:]
            if node.name=='load10':
                part=part.replace("variant='joint'","variant='mixed'")
            text+='\n\n'+part+'\n'
text+='\n'+src[src.index("if __name__=='__main__'"):]
compile(text,'t10_cpu.py','exec')
(here/'t10_cpu.py').write_text(text,encoding='utf-8')
with zipfile.ZipFile(here/'T10_inference.zip','w',zipfile.ZIP_DEFLATED) as z:
    for filename in ['t10_cpu.py','mixed_91.pt','mixed_92.pt','mixed_93.pt','QUICKSTART.md']:
        z.write(here/filename,filename)
