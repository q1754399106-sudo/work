"""Atomic, create-only GitHub sync for the completed round. Never force-update main."""
import subprocess,json,hashlib,time,gzip
from queue_h import ROOT,WORK,inputs,check,ROWS,freeze,digest
BASE='repos/q1754399106-sudo/work/git/'
PREFIX='PCDL_AC_物理约束深度学习衰减补偿研究/06_M3有效性与断层保护验证/'
def api(route,method='GET',body=None):
    args=['gh','api',BASE+route,'--method',method]
    if body is not None: args+=['--input','-']
    raw=None if body is None else json.dumps(body).encode('utf8')
    r=subprocess.run(args,input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
    if r.returncode:raise RuntimeError(r.stderr.decode(errors='replace')[:300])
    return json.loads(r.stdout)

def publish():
    assert json.loads((WORK/'progress.json').read_text())['phase'] in ('ready','published')
    freeze()
    check(ROWS)
    with gzip.open(ROOT/'results/metrics.json.gz','rt',encoding='utf-8') as fp:
        metrics=json.load(fp)
    assert [v['row'] for v in metrics]==ROWS
    files=inputs()+[ROOT/f for f in ('RESULTS_ZH.md','README.md','results/h1.png','results/h2.png','results/fidelity.png','results/sections.png','results/metrics.json.gz','results/freeze.json')]
    assert digest(ROOT/'results/freeze.json')==digest(WORK/'freeze.json')
    import base64
    entries=[]
    head=api('ref/heads/main')['object']['sha']
    tree=api('commits/'+head)['tree']['sha']
    listing=api('trees/'+tree+'?recursive=1')
    assert not listing['truncated']
    old={x['path']:x['sha'] for x in listing['tree'] if x['path'].startswith(PREFIX) and x['type']=='blob'}
    intended={}
    for p in files:
        raw=p.read_bytes()
        assert 0<len(raw)<12000000
        path=PREFIX+p.relative_to(ROOT).as_posix()
        intended[path]=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if old: continue
        entry=dict(path=path,mode='100644',type='blob')
        if p.suffix in ('.png','.gz'):
            sha=api('blobs','POST',dict(content=base64.b64encode(raw).decode(),encoding='base64'))['sha']
            assert sha==intended[path]
            entry['sha']=sha
        else: entry['content']=raw.decode('utf8')
        entries.append(entry)
    if old:
        if old!=intended:raise RuntimeError('Target already exists with different content. No overwrite.')
        return head
    new=api('trees','POST',dict(base_tree=tree,tree=entries))
    found={x['path']:x['sha'] for x in api('trees/'+new['sha']+'?recursive=1')['tree'] if x['path'].startswith(PREFIX) and x['type']=='blob'}
    assert intended==found
    commit=api('commits','POST',dict(tree=new['sha'],parents=[head],message='PCDL-AC 第六轮：M3 恢复精度和断层保护验证，含源码和配对结果'))['sha']
    api('refs/heads/main','PATCH',dict(sha=commit,force=False))
    assert api('ref/heads/main')['object']['sha']==commit
    return commit

if __name__=='__main__':
    for i in range(6):
        try:
            sha=publish()
            (WORK/'commit.txt').write_text(sha,encoding='utf8')
            print('Verified',sha)
            break
        except Exception as exc:
            print(str(exc),flush=True)
            if i==5: raise
            time.sleep(30*(i+1))
