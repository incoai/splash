"""MLX-style vectorized oracle; packed pages are generated from known values."""
import subprocess
import sys
import numpy as np

rng = np.random.default_rng(71)
def bf(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u+32767+((u>>16)&1)) & np.uint32(0xffff0000)).view(np.float32)

def rand(*shape):
    return bf(rng.normal(size=shape)*.25)

qg, k, v = rand(7,16,512), rand(7,2,256), rand(7,2,256)
qn, kn, scale, sink = rand(256), rand(256), rand(16,256), rand(16)
payload = bytearray(b''.join(x.tobytes() for x in (qg,k,v,qn,kn,scale,sink)))
angles = np.arange(131070,131077,dtype='f')[:,None,None] * (1/np.power(np.float32(1e7),np.arange(32,dtype='f')/32))
def prep(x,w):
    y = bf(x/np.sqrt(np.mean(x*x,-1,keepdims=True)+1e-6)*(1+w))
    z = (y[...,:32]+1j*y[...,32:64])*np.exp(1j*angles)
    return bf(np.concatenate((z.real,z.imag,y[...,64:]),-1))

q = bf(prep(qg[...,:256],qn)*bf(1+scale))
def group(x):
    return np.repeat(x,8,axis=1)
def attention(keys,values,causal):
    s = np.einsum('ihd,jhd->ihj',q,group(keys))/16
    if causal:
        s = np.where(np.tri(7,dtype=bool)[:,None,:],s,-np.inf)
    lse = np.logaddexp.reduce(s,axis=-1)
    p = np.exp(s-lse[...,None])
    return lse, np.einsum('ihj,jhd->ihd',p if causal else bf(p),group(values))

lb, ob = attention(prep(k,kn),v,True)
def plane(nv,transpose):
    if nv:
        codes = rng.integers(16,size=(2,32,256),dtype='uint8')
        data = codes[...,::2] | (codes[...,1::2]<<4)
        sc = rng.choice(np.array([1,24,32,40],dtype='uint8'),(2,32,16))
        mult = np.where(sc==1,2**-9,2.**(sc.astype(int)//8-7))
        x = np.array([0,.5,1,1.5,2,3,4,6])[codes%8]*np.where(codes>=8,-1,1)*mult.repeat(16,-1)
    else:
        data = rng.integers(-127,128,(2,32,256),dtype='int8')
        sc = rng.uniform(.001,.01,(2,32,1)).astype('f')
        x = sc*data
    return (data.swapaxes(1,2) if transpose else data).tobytes(), sc.tobytes(), bf(x[:,[31,0,13]].swapaxes(0,1))

expected = []
for nv in (True,False):
    for major in (True,False):
        kd,ks,kp = plane(nv,False)
        vd,vs,vp = plane(nv,not major)
        payload.extend(kd+vd+ks+vs)
        lp,op = attention(kp,vp,False)
        for warm in (False,True):
            l = np.logaddexp(lb,lp) if warm else lb
            total = np.logaddexp(l,sink)
            o = np.exp(lb-total)[...,None]*ob
            if warm:
                o += np.exp(lp-total)[...,None]*op
            heads = bf(o/(1+np.exp(-qg[...,256:])))
            stats = np.concatenate([1/(1+np.exp(l-sink)),np.tanh(.1*l)],-1)
            expected.append((heads,stats))
actual = np.frombuffer(subprocess.check_output([sys.argv[1]],input=payload),np.float32).reshape(8,-1)
for i,(heads,stats) in enumerate(expected):
    err = abs(actual[i,:heads.size]-heads.ravel())
    se = abs(actual[i,heads.size:]-stats.ravel()).max()
    print(i,'head max',err.max(),'rms',np.sqrt(np.mean(err**2)),'stats max',se)
    assert err.max() <= .008 and np.sqrt(np.mean(err**2)) < .0003 and se < .001
