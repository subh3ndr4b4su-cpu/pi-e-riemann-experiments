import numpy as np
rng=np.random.default_rng(7)
pi=np.load("pi.npy"); e=np.load("e.npy"); N=len(pi)

def MI_bits(X,Y):
    """plug-in mutual information I(X;Y) in bits, alphabets 0..9."""
    J=np.bincount(10*X+Y,minlength=100).reshape(10,10).astype(float)
    J/=J.sum(); px=J.sum(1,keepdims=True); py=J.sum(0,keepdims=True)
    with np.errstate(divide='ignore',invalid='ignore'):
        term=J*np.log2(J/(px@py))
    return np.nansum(term)

print("=== Mutual information between simultaneous digits  I(pi_n ; e_n) ===")
print(f"  I(pi ; e)                         = {MI_bits(pi,e):.6f} bits")
print(f"  I(pi ; shuffled-e)  [bias floor]  = {MI_bits(pi, rng.permutation(e)):.6f} bits")
print(f"  I(pi ; independent-random)        = {MI_bits(pi, rng.integers(0,10,N).astype(np.uint8)):.6f} bits")
print(f"  I(pi ; (pi+3)%10)   [POS control] = {MI_bits(pi, (pi+3)%10):.6f} bits   (should be ~3.3219)")
print(f"  I(pi ; pi)          [POS control] = {MI_bits(pi, pi):.6f} bits   (should be ~3.3219)")

print("\n=== Lagged cross-MI  I(pi_n ; e_(n+lag))  — any offset correlation? ===")
for lag in range(-3,4):
    if lag>=0: a,b=pi[:N-lag], e[lag:]
    else: a,b=pi[-lag:], e[:N+lag]
    print(f"  lag {lag:+d}: {MI_bits(a,b):.6f} bits")

print("\n=== Prediction of the PAIR stream  H(next pair | prev k pairs), per digit ===")
pair=(10*pi+e).astype(np.int64)  # alphabet 100
def cond_H_per_digit(seq,k,alpha_digits=2):
    n=len(seq)
    if k==0:
        c=np.bincount(seq).astype(float); p=c[c>0]/c.sum(); return -(p*np.log2(p)).sum()/alpha_digits,1
    ctx=np.zeros(n-k,dtype=np.int64)
    for j in range(k): ctx=ctx*100+seq[j:n-k+j]
    nxt=seq[k:]; order=np.argsort(ctx,kind='stable'); cs=ctx[order]; ns=nxt[order]
    bnd=np.flatnonzero(np.diff(cs))+1; st=np.concatenate(([0],bnd)); en=np.concatenate((bnd,[len(cs)]))
    tot=len(ctx); H=0.0
    for s,ei in zip(st,en):
        c=np.unique(ns[s:ei],return_counts=True)[1].astype(float); p=c/c.sum(); H+=(ei-s)/tot*(-(p*np.log2(p)).sum())
    return H/alpha_digits,len(st)
for k in range(0,3):
    h,nc=cond_H_per_digit(pair,k); print(f"  k={k}: {h:.4f} bits/digit   ({nc} contexts)   [ceiling log2(10)=3.3219]")
