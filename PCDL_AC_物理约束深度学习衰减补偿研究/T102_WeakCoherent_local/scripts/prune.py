from pathlib import Path
here=Path(__file__).resolve().parent
s=(here.parents[1]/'baseline/T10/joint.py').read_text(encoding='utf-8-sig')
s='from joint import *\n\n'+s[s.index('class Inversion'):s.index('def load10')]
s=s.replace('24,4,5','24,2,5').replace('        hfscale=power(hf).add(.001).sqrt()','')
s=s[:s.index('        delta,detail')]+'''        delta,gate=self.gates(inputs.permute(2,0,1)).permute(1,2,0)
        mixing=(g0+.35*gate.tanh()).clamp(0,1)
        low=torch.lerp(d,e,mixing)+.3*local*delta.tanh()
        return dc(low,1),None
'''
(here/'slim.py').write_text(s,encoding='utf8')
