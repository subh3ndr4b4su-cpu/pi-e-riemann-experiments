import numpy as np
rng=np.random.default_rng(11)
z=np.load("zeros.npy"); M=len(z)
print(f"Loaded {M} real zeta zeros. first={z[0]:.6f} last={z[-1]:.3f}\n")

# ---- unfold using the known mean density N_bar(t) = t/2pi (log(t/2pi)-1) + 7/8 ----
def Nbar(t): return t/(2*np.pi)*(np.log(t/(2*np.pi))-1)+7/8
u=Nbar(z); s=np.diff(u)               # unfolded spacings, mean ~1
s=s[s>0]
print(f"[B] SPACING STATISTICS (unfolded; mean spacing={s.mean():.4f}, should be ~1)")
# GUE Wigner surmise vs Poisson
def gue(x): return (32/np.pi**2)*x**2*np.exp(-4*x**2/np.pi)
def poi(x): return np.exp(-x)
frac_small=(s<0.5).mean()
# expected fraction <0.5
xs=np.linspace(0,0.5,500)
print(f"  fraction of spacings < 0.5:   observed={frac_small:.3f}")
print(f"                                 GUE predicts ~{np.trapezoid(gue(xs),xs):.3f}  (level repulsion)")
print(f"                                 Poisson predicts ~{np.trapezoid(poi(xs),xs):.3f}  (no repulsion)")
# histogram compare
edges=np.linspace(0,3,13); c,_=np.histogram(s,edges,density=True)
mid=0.5*(edges[1:]+edges[:-1])
print("   s     obs    GUE    Poisson")
for m,co in zip(mid,c): print(f"  {m:.2f}  {co:5.3f}  {gue(m):5.3f}  {poi(m):5.3f}")

print("\n[C] SEQUENTIAL PREDICTABILITY of unfolded spacings (can prev 3 predict next?)")
def r2(sv,k=3):
    X=np.stack([sv[i:len(sv)-k+i] for i in range(k)],1); y=sv[k:]
    n=len(y); ntr=int(n*0.8)
    A=np.hstack([X[:ntr],np.ones((ntr,1))]); coef,*_=np.linalg.lstsq(A,y[:ntr],rcond=None)
    Ate=np.hstack([X[ntr:],np.ones((n-ntr,1))]); pred=Ate@coef
    ss_res=((y[ntr:]-pred)**2).sum(); ss_tot=((y[ntr:]-y[:ntr].mean())**2).sum()
    return 1-ss_res/ss_tot
print(f"  R^2 predicting next spacing (REAL order)     = {r2(s):+.4f}")
print(f"  R^2 on SHUFFLED spacings     [control]       = {r2(rng.permutation(s)):+.4f}")
print("  (>0 on real, ~0 on shuffled => the zero SEQUENCE carries correlations; digits had exactly 0)")

print("\n[D] DO THE ZEROS ENCODE THE PRIMES?  spectrum  S(t)=Σ cos(γ_n t)  at t=log(m)")
# damping to sharpen with finite zeros
w=np.exp(-(z/z[-1])**2*2.0)
def S(t): return np.abs(np.sum(w*np.exp(1j*z*t)))
# control: fake 'zeros' = Poisson process with same mean density (no arithmetic content)
zc=np.sort(rng.uniform(z[0],z[-1],M))
wc=np.exp(-(zc/zc[-1])**2*2.0)
def Sc(t): return np.abs(np.sum(wc*np.exp(1j*zc*t)))
def isprimepow(m):
    for p in range(2,m+1):
        if m%p==0:
            q=m
            while q%p==0:q//=p
            return q==1
    return False
rows=[]
for m in range(2,31):
    t=np.log(m); rows.append((m,isprimepow(m),S(t),Sc(t)))
mx=max(r[2] for r in rows)
print("   m   prime-power?   S(real)/max   S(control)/max")
for m,pp,sr,sc in rows:
    tag="PRIME POW" if pp else "composite"
    bar="#"*int(30*sr/mx)
    print(f"  {m:>2}   {tag:>10}    {sr/mx:5.3f}  {sc/mx:5.3f}  {bar}")
