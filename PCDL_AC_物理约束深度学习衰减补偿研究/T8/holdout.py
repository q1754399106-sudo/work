import torch
import json
from run import ROOT, T8, WaveMamba, evaluate

torch.set_num_threads(2)
net, old = T8(), WaveMamba()
for model, folder in [(net, ROOT), (old, ROOT.parent/"T7_WaveMamba")]:
    model.load_state_dict(torch.load(folder/"weights.pt", weights_only=True))
    model.eval()
results = {q:evaluate(net,old,q,2000) for q in (40,50)}
(ROOT/'holdout.json').write_text(json.dumps(results, indent=2))
for q, table in results.items():
    for key, row in table.items():
        print(q,key,*[round(v,4) for v in row.values()])
