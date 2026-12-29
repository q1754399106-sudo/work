from assess101 import *
def run(s):
    net=restore101(s)
    rows=[r for r in read(OUT/f'sections_T101_{s}.csv') if not (r['section'].startswith('viking') and r['model']=='T101')]
    for name in ['viking_white','viking_ar']:
        d=viking(name=='viking_ar')
        reg=(*edge_masks(d),*weak_areas(d))
        z,_=predict(net,d['observed'])
        rows.append(score_one(name,d,s,'T101',z,reg))
        np.save(OUT/f'{name}_{s}.npy',z)
        print(s,name,flush=True)
    save(f'sections_T101_{s}',rows)
    volve(s)
if __name__=='__main__':run(int(sys.argv[1]))
