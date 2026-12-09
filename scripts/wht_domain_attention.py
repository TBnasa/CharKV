import numpy as np
rng = np.random.default_rng(0)

def wht(x, block=64):
    x = np.asarray(x, dtype=np.float32)
    d = x.shape[-1]; shape = x.shape
    if d & (d-1):                      # block-64 for d in {192,320} like OASIS
        x = x.reshape(*shape[:-1], d//block, block)
        return wht(x).reshape(*shape)
    y = x.copy(); h = 1
    while h < d:
        y = y.reshape(*shape[:-1], d//(2*h), 2, h)
        a = y[...,0,:]; b = y[...,1,:]
        y = np.stack((a+b, a-b), axis=-2).reshape(*shape)
        h <<= 1
    return y / np.sqrt(d)

def _wht_blocked(y, block):
    d = y.shape[-1]
    return wht(y.reshape(*y.shape[:-1], d//block, block)).reshape(*y.shape[:-1], d)

def q4(c):
    s = np.abs(c).max(-1, keepdims=True)/7.0
    s = np.where(s == 0, 1e-8, s)
    return np.clip(np.round(c/s), -8, 7)*s

d, n, H = 256, 512, 4
q = rng.normal(size=(n, H, d)).astype(np.float32)
k = rng.normal(size=(n, H, d)).astype(np.float32)
v = rng.normal(size=(n, H, d)).astype(np.float32)
signs = rng.choice([-1.0, 1.0], size=d).astype(np.float32)

W  = lambda x: wht(x*signs)      # forward
Wt = lambda x: wht(x)*signs      # transpose (WHT is its own inverse)

def attn(qq, kk, vv):
    s = np.einsum('thd,shd->hts', qq, kk)/np.sqrt(d)
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s); p /= p.sum(-1, keepdims=True)
    return np.einsum('hts,shd->thd', p, vv)

ref = attn(q, k, v)

# path A: today's OASIS prefill (dequant back to the original domain, then F16 attention)
kA = Wt(q4(W(k))); vA = Wt(q4(W(v)))
A  = attn(q, kA, vA)

# path B: proposed, attention entirely in the WHT domain
kB = q4(W(k)); vB = q4(W(v))
B  = Wt(attn(W(q), kB, vB))

def rep(name, x, y):
    d1 = np.abs(x-y).max()
    cos = float((x.ravel()@y.ravel())/(np.linalg.norm(x)*np.linalg.norm(y)))
    print(f"{name:34s} max|Δ|={d1:.6f}  cos={cos:.9f}")

print(f"orthogonality |Wt(W(x))-x| = {np.abs(Wt(W(k))-k).max():.3e}")
rep("float vs A (quant error, today)", ref, A)
rep("float vs B (quant error, prop)",  ref, B)
rep("A vs B  (domain difference)",     A,   B)
