from eval import *
root=Path(sys.argv[1]);data=Path(sys.argv[2])
tr=batches(root/'train.npz',32);va=batches(root/'val.npz',8)
for arch in ['M2','M4']:
    for seed in cfg['pilot']:
        name=f'pilot_{arch}_budget_{seed}'
        fit(arch,'budget',seed,tr,va,'pilot',34,4)
        evaluate(name,data,'pilot')
