import single
from single import Path
single.out=Path('repeat')
single.out.mkdir(exist_ok=True)
for seed in [62002,62003]:
    for src in ['-3','0','3']:single.train(src,'S',seed=seed)
