import mpmath as mp, numpy as np, time, os
mp.mp.dps=15
M=1500
t0=time.time(); zeros=np.empty(M)
for n in range(1,M+1):
    zeros[n-1]=float(mp.zetazero(n).imag)
    if n%200==0:
        np.save("zeros.npy", zeros[:n])   # incremental save: never lose progress
        print(f"  {n}/{M} zeros, {time.time()-t0:.0f}s (saved)", flush=True)
np.save("zeros.npy", zeros)
print(f"done: {M} zeros in {time.time()-t0:.0f}s; first={zeros[0]:.6f} last={zeros[-1]:.4f}", flush=True)
