"""Analytic b8: zero layer residuals; nonzero bridge embeddings and causal tail."""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

header=(Path(__file__).parents[1]/'fixtures/model-configs/qwen4-35b-a3b/dspine2.header').read_bytes()
meta=json.loads(header[8:])
def bf(x):
    u=np.asarray(x,'f').view('uint32')
    return ((u+32767+((u>>16)&1)) & np.uint32(0xffff0000)).view('f')
def norm(x): return bf(x/np.sqrt((x*x).sum()/2048+1e-6))
def put(key,value):
    t=meta[key]
    m=np.memmap(path,dtype='u2',mode='r+',offset=len(header)+t['data_offsets'][0],shape=tuple(t['shape']))
    if isinstance(value,tuple):
        r,c,v=value
        m[r,c]=bf(v).view('uint32')>>16
    else: m[:]=bf(value).view('uint32')>>16

with tempfile.TemporaryDirectory() as root:
    path=Path(root)/'model.safetensors'
    with path.open('wb') as f:
        f.write(header); f.truncate(len(header)+1217461496)
    eye=np.eye(8,dtype='f'); r=np.arange(8)
    slots=np.zeros((6,2048),'f'); slots[:,:8]=(eye[1:7]+.5)*32
    slots[2,:8]=eye[3]*32
    slots[5,:8]=eye[6]*32
    put('slot_init.slot_embed',slots); put('norm.weight',.125)
    put('bridge.innov_norm.weight',1)
    put('bridge.innov_down.weight',(r,r,.03125)); put('bridge.innov_up.weight',(r,r,.25))
    for name in ['h','embed','lm','pfx']: put('tail_corrector.'+name+'_norm.weight',1)
    for name,col,factor in [('gate_proj',2048,.03125),('up_proj',4096,.03125),('down_proj',0,2),
                            ('pfx_q',0,.03125),('pfx_k',0,.03125),('pfx_v',0,.25),('pfx_o',0,.5)]:
        put('tail_corrector.'+name+'.weight',(r,r+col,factor))
    raw=[norm(eye[7])/8]+[norm(bf(x[:8]/np.sqrt(np.float32(2048))))/8 for x in slots]
    expected=[]; cur=7; keys=[]; values=[]
    for i,h in enumerate(raw):
        e=eye[cur]; diff=e-(eye[0] if i else eye[7])
        a=norm(diff)/32
        m=bf(h+bf(.25*bf(a/(1+np.exp(-a)))))
        g=norm(e)/32
        m=bf(m+bf(2*bf(g*g/(1+np.exp(-g)))))
        q=norm(m)/32; keys.append(q); values.append(norm(m)/4)
        scores=np.array(keys)@q/np.sqrt(128)-.25*np.arange(i,-1,-1)
        p=np.exp(scores-scores.max()); p/=p.sum()
        x=bf(m+bf(.5*bf(p@values)))
        cur=x.argmax(); confidence=1/(np.exp(x-x.max()).sum()+1016*np.exp(-x.max()))
        expected.append([cur,confidence,*x])
    assert any(x.argmax()!=y[0] for x,y in zip(raw,expected))
    assert len({y[0] for y in expected})>1
    assert any(.01<y[1]<.99 for y in expected)
    got=np.loadtxt(subprocess.check_output([sys.argv[1],root]).splitlines())
    print('uncorrected', [int(x.argmax()) for x in raw], 'confidence',got[:,1])
    print('expected',np.array(expected)[:,0],'actual',got[:,0])
    np.testing.assert_array_equal(got[:,0],np.array(expected)[:,0])
    np.testing.assert_allclose(got[:,1:],np.array(expected)[:,1:],atol=.0001,rtol=.00001)
    print('7 greedy tokens, confidence and 56 corrected coordinates OK')
