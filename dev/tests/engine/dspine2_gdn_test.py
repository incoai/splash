"""Compare native triangular substitution to a batched 7x7 WY matrix inverse."""
import numpy as np
import subprocess
import sys

rng = np.random.default_rng(430)
def bf(x):
    u = np.asarray(x, 'f').view('uint32')
    return ((u+32767+((u>>16)&1)) & np.uint32(0xffff0000)).view('f')

def rand(*shape):
    return rng.normal(size=shape).astype('f')*.3

def heads(x):
    y = x.reshape(7,16,128)
    return np.repeat(y / np.sqrt((y*y).sum(-1,keepdims=True)+1e-6),2,1).transpose(1,0,2)

state = rand(32,128,128)
payload = bytearray(state.tobytes())
expected = []
for wy in (False, True):
    c = 8192 if wy else 2048
    x, w = bf(rand(10,c)), rand(c,4)
    z, norm = bf(rand(7,32,128)), rand(128)+1
    a,b,bias,logA = bf(rand(7,32)),bf(rand(7,32)),rand(32),rand(32)
    a[0,0] = 25
    for item in (x,w,z,norm,a,b,bias,logA):
        payload.extend(item.tobytes())
    for n in range(4):
        seq = x.copy()
        seq[:3-n] = 0
        windows = np.lib.stride_tricks.sliding_window_view(seq,4,axis=0)
        y = (windows*w).sum(-1)
        y = y/(1+np.exp(-y))
        q = heads(y[:,:2048])
        s = bf(state).swapaxes(1,2) if n else np.zeros_like(state)
        out = bf(q) @ s
        if wy:
            k = heads(y[:,2048:4096])
            v = y[:,4096:].reshape(7,32,128).transpose(1,0,2)
            cg = np.cumsum((-np.exp(logA)*np.logaddexp(0,a+bias)).T,axis=1)
            beta = 1/(1+np.exp(-b.T[:,:,None]))
            decay = np.tril(np.exp(cg[:,:,None]-cg[:,None,:]),-1)
            eye = np.eye(7,dtype='f')
            lower = (k @ k.swapaxes(1,2))*beta*decay
            ecg = np.exp(cg[:,:,None])
            delta = np.linalg.solve(eye+lower,(v-(bf(k) @ s)*ecg)*beta)
            out = out*ecg + ((q @ k.swapaxes(1,2))*(decay+eye)) @ delta
        out = out.transpose(1,0,2)/np.sqrt(np.float32(128))
        gated = bf(out/np.sqrt((out*out).mean(-1,keepdims=True)+1e-6)*norm/(1+np.exp(-z)))
        expected.append(np.stack([out,gated]))

got = np.frombuffer(subprocess.check_output([sys.argv[1]],input=payload),'f').reshape(8,2,7,32,128)
for i, ref in enumerate(expected):
    raw,gate = abs(ref-got[i])
    rms = np.sqrt(np.mean(gate**2))
    print(('readonly','inblock_wy')[i//4], 'boundary',i%4,'raw max',raw.max(),'gate RMSE',rms)
    assert raw.max()<3e-5 and gate.max()<=.016 and rms<.0002
