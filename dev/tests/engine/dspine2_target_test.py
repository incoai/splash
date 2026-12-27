"""Independent GGUF v3 metadata walk and vectorized Q5_K/Q8_0 oracle."""
import struct, subprocess, sys
import numpy as np

def integer(f,n=8): return int.from_bytes(f.read(n),'little')
def string(f): return f.read(integer(f))
def skip(f,t,n=1):
    if t==8:
        for _ in range(n): f.seek(integer(f),1)
    elif t==9:
        for _ in range(n): skip(f,integer(f,4),integer(f))
    else: f.seek(n*[1,1,2,2,4,4,4,1,0,0,8,8,8][t],1)

def check(f):
    assert f.read(8)==b'GGUF\x03\0\0\0'
    count,meta=integer(f),integer(f)
    align=32
    for _ in range(meta):
        key,t=string(f),integer(f,4)
        if key==b'general.alignment': align=integer(f,4)
        else: skip(f,t)
    offsets={}
    for _ in range(count):
        name=string(f)
        dims=[integer(f) for _ in range(integer(f,4))]
        ty,off=integer(f,4),integer(f)
        if name in (b'token_embd.weight',b'output.weight'):
            assert dims==[2048,248320]
            offsets[ty]=off
    start=(f.tell()+align-1)//align*align
    def row(ty,i):
        size={8:2176,13:1408}[ty]
        f.seek(start+offsets[ty]+i*size)
        a=np.frombuffer(f.read(size),'u1').reshape(-1,34 if ty==8 else 176)
        d=a[:,:2].view('<f2').astype('f')
        if ty==8: x=d*a[:,2:].view('i1')
        else:
            m=a[:,2:4].view('<f2').astype('f')
            sc=a[:,4:16].reshape(-1,3,4)
            lo,hi,bits=sc.transpose(1,0,2)
            scales=np.hstack([lo%64,bits%16+16*(lo//64)])
            mins=np.hstack([hi%64,bits//16+16*(hi//64)])
            fifth=np.unpackbits(a[:,16:48,None],axis=-1,bitorder='little').transpose(0,2,1)
            packed=a[:,48:].reshape(-1,4,32)
            codes=np.stack([packed%16,packed//16],axis=2).reshape(-1,8,32)+16*fifth
            x=(d*scales)[:,:,None]*codes-(m*mins)[:,:,None]
        u=x.ravel().view('uint32')
        return ((u+32767+((u>>16)&1)) & np.uint32(0xffff0000)).view('f')
    ids=[0,1,12345,65537,248077,248319]
    ref=np.stack([row(t,i) for t in [13,8] for i in ids])
    scores=np.stack([row(8,(j*237+19)%248320) for j in range(1024)]).astype('d')@ref[2]
    data=np.frombuffer(subprocess.check_output(sys.argv[1:]),'f')
    rows=data[:-1024].reshape(12,2048)
    np.testing.assert_array_equal(rows,ref)
    print('Q5_K and Q8_0: 24576 BF16 values exact')
    got=data[-1024:]
    np.testing.assert_allclose(got,scores,atol=2e-5,rtol=2e-5)
    top=np.argsort(-scores)[:10]
    np.testing.assert_array_equal(np.argsort(-got)[:10],top)
    print('1024 scores max error',abs(got-scores).max(),'top 10 identical; winner',int(top[0]*237+19))

with open(sys.argv[2],'rb') as f: check(f)
