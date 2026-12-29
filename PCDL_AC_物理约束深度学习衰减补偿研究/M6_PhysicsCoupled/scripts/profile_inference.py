from eval import *
@t.no_grad()
def profile(stage):
    x=features(t.tensor(np.load('data/'+stage+'.npz')['D_obs'][:1],device=dev))
    rows=[]
    for arch in ['M2','M4']:
        for arm in ['base','full']:
            for seed in cfg[stage]:
                net=loadnet(f'{stage}_{arch}_{arm}_{seed}')
                for _ in range(5):net(x)
                t.cuda.synchronize()
                ts=[]
                for _ in range(30):
                    start=time.perf_counter();net(x);t.cuda.synchronize()
                    ts.append(1000*(time.perf_counter()-start))
                rows.append(dict(model=arch+'_'+arm,seed=seed,median_ms=np.median(ts),p95_ms=np.quantile(ts,.95)))
    save(Path('results',stage+'_latency.csv'),rows)
if __name__=='__main__':profile(sys.argv[1])
