"""Independent NumPy sparse-projection oracle for the Tencent b8 draft entry."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

H = 2048
fixture = Path(__file__).parents[1] / 'fixtures/model-configs/qwen4-35b-a3b/dspine2.header'
header = fixture.read_bytes()
meta = json.loads(header[8:])
rng = np.random.default_rng(701)


def bf(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 32767 + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def norm(x, w):
    return bf(x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6) * w)


def silu(x):
    return bf(x / (1 + np.exp(-x)))


def run(root):
    path = root / 'model.safetensors'
    with path.open('wb') as f:
        f.write(header)
        f.truncate(len(header) + 1217461496)

    def put(key, x):
        spec = meta[key]
        dtype = np.float32 if spec['dtype'] == 'F32' else np.uint16
        dest = np.memmap(path, dtype=dtype, mode='r+', shape=tuple(spec['shape']),
                         offset=len(header) + spec['data_offsets'][0])
        dest[:] = x if dtype == np.float32 else bf(x).view(np.uint32) >> 16
        return x if dtype == np.float32 else bf(x)

    def scale(key):
        return put(key, rng.choice([.5, 1., 1.5], H))

    # Each row samples two independently permuted coordinates. The oracle
    # computes gathers rather than repeating the native dense GEMV.
    def matrix(key, gate=None):
        m, n = meta[key]['shape']
        a = rng.integers(n, size=m)
        b = (a + n//2) % n
        w = np.zeros((m, n), np.float32)
        w[np.arange(m), a] = .375
        w[np.arange(m), b] = -.25
        put(key, w)
        return lambda x: bf((x[a]*.375 - x[b]*.25) * (1 if gate is None else gate))

    inputs = bf(rng.normal(size=(7, H)))
    e, prev, *aux = inputs
    rms = np.sqrt(np.mean(e*e))
    cat = np.concatenate([norm(x, scale(f'aux_fusion.norms.{i}.weight')) for i,x in enumerate(aux)])
    z = silu(matrix('aux_fusion.down.weight')(cat))
    fused = bf(prev + matrix('aux_fusion.up.weight')(z))

    def pair(prefix):
        return np.concatenate([norm(e, scale(prefix+'.enorm.weight')),
                               norm(fused, scale(prefix+'.hnorm.weight'))])

    mtp = matrix('mtp_slot0.eh_proj.weight', scale('mtp_slot0.gate'))(pair('mtp_slot0'))
    latent = silu(matrix('slot_init.down.weight')(pair('slot_init'))).reshape(6, 512)
    up = np.zeros((6, 512, H), np.float32)
    up[:, np.arange(H)%512, np.arange(H)] = .5
    put('slot_init.up', up)
    tail = bf(np.tile(latent, (1,4))*.5)
    embed = put('slot_init.slot_embed', rng.normal(size=(6,H)))
    taps = np.vstack([*aux, prev])
    base = matrix('context_proj.weight')(taps.ravel())
    logits = put('layer_fusion_weights', rng.normal(size=(5,6)).astype(np.float32))
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    residual = bf(bf(prob/prob.sum(axis=1, keepdims=True)) @ taps)
    ctx = norm(bf(base + residual), scale('context_norm.weight'))
    delta = np.stack([matrix(f'layers.{i}.ctx_inject_proj.weight',
                             scale(f'layers.{i}.ctx_inject_gate'))(ctx[i]) for i in range(5)])
    ln = scale('layers.0.input_layernorm.weight')
    cold = np.vstack([e, bf(rms*embed)])
    warm = bf(np.vstack([bf(e+mtp), bf(rms*(embed+tail))]) + delta[0])
    actual = subprocess.check_output([sys.argv[1], root], input=inputs.tobytes())
    actual = np.frombuffer(actual, np.float32).reshape(2,20,H)
    for i, slots in enumerate([cold, warm]):
        expected = np.vstack([fused if i else prev, delta if i else np.zeros_like(delta), slots, norm(slots, ln)])
        diff = abs(actual[i] - expected)
        print('valid', bool(i), 'values', diff.size, 'max_abs', diff.max(), 'RMSE', np.sqrt(np.mean(diff**2)))
        assert np.isfinite(diff).all() and diff.max() <= .03125 and np.sqrt(np.mean(diff**2)) < .001


with tempfile.TemporaryDirectory() as folder:
    run(Path(folder))
