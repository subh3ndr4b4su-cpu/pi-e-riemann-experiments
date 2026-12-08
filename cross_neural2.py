import numpy as np
rng=np.random.default_rng(3)
pi=np.load("pi.npy"); e=np.load("e.npy")

def oh(x): # (m,) digits -> (m,10)
    o=np.zeros((len(x),10),np.float32); o[np.arange(len(x)),x]=1.0; return o

def train(inp, tgt, name, hidden=64, epochs=8, bs=512, lr=3e-3):
    # SAME-POSITION map: predict tgt[n] from inp[n]
    tr=slice(0,300_000); te=slice(300_000,360_000)
    Xo=oh(inp[tr].astype(np.int64)); yt=tgt[tr].astype(np.int64)
    Xte=oh(inp[te].astype(np.int64)); yte=tgt[te].astype(np.int64)
    W1=rng.normal(0,0.3,(10,hidden)).astype(np.float32);b1=np.zeros(hidden,np.float32)
    W2=rng.normal(0,0.3,(hidden,10)).astype(np.float32);b2=np.zeros(10,np.float32)
    S={};t=0
    for P in ('W1','b1','W2','b2'): S[P]=[0,0]
    def fwd(xo):
        h=np.maximum(0,xo@W1+b1);z=h@W2+b2;z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True);return h,p
    m=len(Xo)
    for ep in range(epochs):
        idx=rng.permutation(m)
        for s in range(0,m,bs):
            bi=idx[s:s+bs];xo=Xo[bi];yy=yt[bi];h,p=fwd(xo);t+=1
            dz=p.copy();dz[np.arange(len(bi)),yy]-=1;dz/=len(bi)
            gW2=h.T@dz;gb2=dz.sum(0);dh=(dz@W2.T)*(h>0);gW1=xo.T@dh;gb1=dh.sum(0)
            for P,g in [('W1',gW1),('b1',gb1),('W2',gW2),('b2',gb2)]:
                st=S[P];st[0]=0.9*st[0]+0.1*g;st[1]=0.999*st[1]+0.001*g*g
                upd=lr*(st[0]/(1-0.9**t))/(np.sqrt(st[1]/(1-0.999**t))+1e-8)
                if P=='W1':W1-=upd
                elif P=='b1':b1-=upd
                elif P=='W2':W2-=upd
                else:b2-=upd
    _,pte=fwd(Xte);acc=(pte.argmax(1)==yte).mean()
    print(f"  {name}: test acc={acc*100:6.2f}%")

print("Same-position maps. random-guess = 10.00%")
print("[POS control] the harness MUST learn a deterministic map:")
train(pi,(pi+3)%10, "  predict (pi_n+3)%10  from  pi_n")
train(pi, pi,       "  predict  pi_n         from  pi_n  (identity)")
print("[the real test] is e_n a function of pi_n?")
train(pi, e,        "  predict  e_n          from  pi_n")
