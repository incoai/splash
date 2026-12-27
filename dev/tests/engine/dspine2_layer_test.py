"""Full-width sparse checkpoint; analytic uniform attention and rank-one GDN."""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

header = (Path(__file__).parents[1]/'fixtures/model-configs/qwen4-35b-a3b/dspine2.header').read_bytes()
meta = json.loads(header[8:])
rng = np.random.default_rng(293)
def bf(x):
    u = np.asarray(x,'f').view('uint32')
    return ((u+32767+((u>>16)&1)) & np.uint32(0xffff0000)).view('f')
def silu(x): return x/(1+np.exp(-x))
def norm(x): return bf(x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-6))
def put(name,value):
    t=meta[name]
    dtype='f' if t['dtype']=='F32' else 'uint16'
    a=np.memmap(path,mode='r+',dtype=dtype,shape=tuple(t['shape']),offset=len(header)+t['data_offsets'][0])
    if isinstance(value,tuple):
        rows,cols,v=value
        a[rows,cols]=bf(v).view('uint32')>>16
    else: a[:]=value if dtype=='f' else bf(value).view('uint32')>>16

with tempfile.TemporaryDirectory() as root:
    path=Path(root)/'model.safetensors'
    with path.open('wb') as f:
        f.write(header)
        f.truncate(len(header)+1217461496)
    H=2048
    x=bf(rng.uniform(.25,1,(3,H)))
    ctx=bf(rng.normal(size=H)*.1)
    expected=[]
    put('norm.weight',1.)
    for l in range(5):
        p=f'layers.{l}.'
        def diag(key,n,fac=1,mod=H):
            r=np.arange(n)
            put(p+key,(r,r%mod,fac))
        for key in ['input_layernorm.weight','post_attention_layernorm.weight']: put(p+key,1.)
        def conv(key,h):
            base=np.broadcast_to(np.array([[1,.25],[.5,-.125]],'f')[:,:,None],(2,2,H))
            put(p+key+'_conv.base_kernel',base)
            diag(key+'_conv.kernel_projection.weight',512,.125)
            coeff=bf(h[:,:512]*.125).reshape(3,4,128).repeat(16,-1)
            def apply(i,u):
                prev=np.vstack([np.zeros_like(u[:1]),u[:-1]])
                return bf((base[i,0]+coeff[:,2*i])*u+(base[i,1]+coeff[:,2*i+1])*prev)
            return apply(0,h),lambda u:apply(1,u)
        hn,finish=conv('attn',norm(x))
        # Q,K,V and gate logits zero; one prefix value .25 and one sink.
        diag('qsa_reader.o_proj.weight',H)
        diag('qsa_reader.o_adapt_down.weight',256)
        diag('qsa_reader.o_adapt_up.weight',H,.5,256)
        ao=bf(.125/np.arange(3,6,dtype='f')[:,None])*np.ones_like(x)
        ao=bf(ao+bf(.5*bf(silu(ao))))
        if l>=2:
            diag('gdn_reader.q_proj.weight',H)
            put(p+'gdn_reader.conv_q_weight',[0,0,0,1])
            put(p+'gdn_reader.norm.weight',1.)
            diag('gdn_reader.out_proj.weight',H)
            q=silu(hn.reshape(3,16,128))
            q=bf(q/np.sqrt((q*q).sum(-1,keepdims=True)+1e-6))
            raw=q.sum(-1).repeat(2,1)[:,:16]*.125/np.sqrt(np.float32(128))
            if l>=3: raw*=np.array([.5,.25,.125],'f')[:,None]
            go=bf(.5*raw/np.sqrt(raw*raw+1e-6)).repeat(128,1)
            diag('clsm_gate.h_down.weight',128,.25)
            put(p+'clsm_gate.s_down.weight',np.eye(128,32,dtype='f'))
            put(p+'clsm_gate.s_down.bias',.125)
            put(p+'clsm_gate.base_scale',.375)
            diag('clsm_gate.gate_up.weight',H,.5,128)
            stats=np.zeros((3,128),'f')
            stats[:,:16]=1/np.arange(3,6,dtype='f')[:,None]
            stats[:,16:32]=np.tanh(.1*np.log(np.arange(2,5,dtype='f')))[:,None]
            dyn=np.tile(bf(silu(hn[:,:128]*.25+stats+.125))*.5,(1,16))
            ao=bf(ao+bf(go*(.375+.5*np.tanh(dyn))))
        mid=bf(x+finish(ao))
        h,finish=conv('mlp',norm(mid))
        diag('mlp.gate_proj.weight',H,.5)
        diag('mlp.up_proj.weight',H,.25)
        diag('mlp.down_proj.weight',H)
        out=bf(mid+finish(bf(silu(.5*h)*(.25*h))))
        next_h=bf(out+ctx) if l<4 else out
        expected.append([mid,out,next_h,norm(next_h)])
    data=subprocess.check_output([sys.argv[1],root],input=x.tobytes()+ctx.tobytes())
    diff=abs(np.frombuffer(data,'f').reshape(5,4,3,H)-np.array(expected))
    for l,d in enumerate(diff):
        print('layer',l,'max',d.max(),'RMSE',np.sqrt((d*d).mean()))
        assert d.max()<=.016 and np.sqrt((d*d).mean())<.0005
