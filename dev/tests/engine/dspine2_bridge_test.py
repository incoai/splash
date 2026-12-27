import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

header=(Path(__file__).parents[1]/'fixtures/model-configs/qwen4-35b-a3b/dspine2.header').read_bytes()
meta=json.loads(header[8:])
def bf(x):
    u=np.asarray(x,'f').view('uint32')
    return ((u+32767+((u>>16)&1)) & np.uint32(0xffff0000)).view('f')
def norm(x): return bf(x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-6))
def put(key,x):
    t=meta['bridge.'+key]
    ty={'F32':'f','I64':'i8','I32':'i4','BOOL':'?','BF16':'u2'}[t['dtype']]
    m=np.memmap(path,dtype=ty,mode='r+',offset=len(header)+t['data_offsets'][0],shape=tuple(t['shape']))
    m[:]=bf(x).view('uint32')>>16 if ty=='u2' else x

with tempfile.TemporaryDirectory() as root:
    path=Path(root)/'model.safetensors'
    with path.open('wb') as f:
        f.write(header)
        f.truncate(len(header)+1217461496)
    ids=np.full((1024,256),-1)
    ids[7,:2]=[9200,9999]; ids[43,0]=9300
    put('cluster_token_ids',ids); put('cluster_valid_mask',ids>=0)
    put('cluster_is_novel',(ids==9200)|(ids==9300)); put('core_ids',np.arange(8192))
    put('write_scales',.25); put('steer_scales',.5); put('read_res_scales',.5)
    eye=np.eye(512,2048,dtype='f')
    for key in ['pfx_q','pfx_k','pfx_v','adj_v','gate_q','gate_e']: put(key+'.weight',eye*.25)
    h=bf(np.random.default_rng(47).uniform(.5,1.5,(3,2048)))
    inp=h.tobytes(); expected=[]; u=0
    for i in range(4):
        def weight(k,x): put(f'{k}.{i}.weight',x)
        for key in ['read_norms','state_norms','emb_norms']: weight(key,1)
        router=np.zeros((1024,2048),'f'); router[7,0]=2; router[43,0]=1
        weight('cluster_routers',router)
        weight('read_gate',eye[:384]); weight('read_down',eye[:384]); weight('read_up',eye[:384].T)
        weight('ctx_mods',eye*.25); weight('steer_e_projs',eye*.25)
        weight('write_projs',np.tile(np.eye(512),(4,1)))
        weight('steer_out_projs',np.tile(np.eye(1024),(2,1)))
        hn=norm(h); a=hn[:2,0]
        q=bf(a+bf(.5*bf(a*a/(1+np.exp(-a)))))
        tokens=np.r_[np.arange(8192),9200,9300]
        scores=np.zeros((2,len(tokens)),'f'); scores[:,-2:]=q[:,None]*[3,2]
        p=np.exp(6.25*(scores-scores.max(1,keepdims=True)))
        p=bf(p/p.sum(1,keepdims=True))
        vals=((tokens%7-3)/8).astype('f')
        def mix(v): return bf(bf(p[:,:8192]@v[:8192])+p[:,8192:]@v[8192:])
        e=np.full_like(h,.5); e[1:]=mix(vals)[:,None]; e[1:,0]=mix(np.ones_like(vals))
        k=norm(e)[:,:512]*.25; q=hn[:,:512]*.25
        scores=np.einsum('ihd,jhd->hij',q.reshape(3,8,64),k.reshape(3,8,64))/8
        dist=np.arange(3)[:,None]-np.arange(3)
        scores-=.25*2**(np.arange(8)[:,None,None]/7)*dist
        p=np.tril(np.exp(scores)); p/=p.sum(-1,keepdims=True)
        agg=np.einsum('hij,jhd->ihd',p,k.reshape(3,8,64)).reshape(3,512)
        u=.5*u+(agg+k)/(1+np.exp(-q-k))
        h=bf(h+.25*np.sqrt((h*h).mean(-1,keepdims=True))*np.tile(bf(u*(1+np.tanh(q))),(1,4)))
        steer=np.tile(np.hstack([k,bf(u)]),(1,2))*.5
        expected.append(np.concatenate([x.ravel() for x in [e,u,h,steer]]))
    got=np.frombuffer(subprocess.check_output([sys.argv[1],root],input=inp),'f').reshape(4,-1)
    for i,d in enumerate(abs(got-expected)):
        print('hop',i,'max',d.max(),'rmse',np.sqrt((d*d).mean()))
        assert d.max()<.01 and np.sqrt((d*d).mean())<.0005
