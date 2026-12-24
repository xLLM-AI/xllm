import numpy as np

def make_grid(N, shift):
    base = np.linspace(1.0, 0.0, N+1).astype(np.float64)
    sig = shift*base/(1.0+(shift-1.0)*base)
    return 1.0 - sig

def spectral_gate(x_cur, x_ref, grid, power):
    T,H,W = grid
    x = x_cur.reshape(x_cur.shape[0], T, H, W, -1)
    r = x_ref.reshape(x_ref.shape[0], T, H, W, -1)
    Xc = np.fft.rfftn(x, axes=(1,2,3)); Xr = np.fft.rfftn(r, axes=(1,2,3))
    diff = Xc - Xr
    ft = np.fft.fftfreq(T); fh = np.fft.fftfreq(H); fw = np.fft.rfftfreq(W)
    FT, FH, FW = np.meshgrid(ft, fh, fw, indexing='ij')
    rad = np.sqrt(FT**2+FH**2+FW**2); fmax=np.sqrt(0.75)
    w = (rad/fmax)**power
    num = np.sum(w[None,:,:,:,None]*np.abs(diff)**2)
    den = np.sum(w[None,:,:,:,None]*np.abs(Xr)**2)
    return float(np.sqrt(num/(den+1e-12)))

def run(dim, N=50, shift=12.0, threshold=0.3, power=3.0, max_reuse=4, tau_max=8.0, field='a', seed=0, latency=0.03, use_raic=True, use_sgve=True):
    rng = np.random.default_rng(seed)
    D,T,H,W = dim; rows=T*H*W; grid=(T,H,W)
    x0 = rng.standard_normal((1,rows,D)).astype(np.float32)
    # structured target: correlated spatially (low+high freq) to mimic video latent
    x1 = (rng.standard_normal((1,rows,D)) + 0.5*np.roll(x0,1,axis=1)).astype(np.float32)
    tgrid = make_grid(N, shift)
    if field == 'a':
        a = lambda t: 1.0 + 0.6*np.sin(2.0*np.pi*t + 0.4)
        vel = lambda x,t,k: a(t)*(x1-x)
    elif field == 'b':  # steeper mid-time change
        a = lambda t: 1.0 + 0.9*np.sin(3.0*np.pi*t)
        vel = lambda x,t,k: a(t)*(x1-x)
    elif field == 'c':  # nonlinear in x + time
        a = lambda t: 1.0 + 0.6*np.sin(2.0*np.pi*t + 0.4)
        vel = lambda x,t,k: a(t)*(x1-x) + 0.4*np.sin(np.pi*t)*np.tanh(x*0.7)
    elif field == 'd':  # change near end (scene switch late)
        a = lambda t: 1.0 + 1.5*np.exp(-((t-0.75)/0.12)**2)
        vel = lambda x,t,k: a(t)*(x1-x)
    elif field == 'e':  # rectified linear
        vel = lambda x,t,k: (x1-x0)
    elif field == 'f':  # random smooth time modulation high freq
        a = lambda t: 1.0 + 0.5*np.sin(6.0*np.pi*t)*np.exp(-4*t)
        vel = lambda x,t,k: a(t)*(x1-x)
    x = x0.copy()
    for k in range(N-1):
        x = x + (tgrid[k+1]-tgrid[k])*vel(x,tgrid[k],k)
    ref_final = x

    x = x0.copy(); hist=[]; refresh=reuse=corr=seg_reuse=0; cons_reuse=0
    last_ref_state=None; pending=None; decisions=[]
    for k in range(N-1):
        t=tgrid[k]; dt=tgrid[k+1]-tgrid[k]
        need=False; reason=''; vest=None; g=None
        if not hist:
            need=True; reason='cache_not_ready'; g=0.0
        else:
            g=spectral_gate(x,last_ref_state,grid,power)
            if not np.isfinite(g): need=True; reason='gate_invalid'
            elif g>threshold: need=True; reason='spectral'
        if not need:
            if len(hist)<2: need=True; reason='insufficient_history'
            elif cons_reuse>=max_reuse: need=True; reason='max_reuse'
            else:
                (ta,xa,va),(tb,xb,vb)=hist[-2],hist[-1]
                dth=tb-ta
                tau=(t-tb)/dth if abs(dth)>1e-9 else float('nan')
                if not np.isfinite(tau) or tau<0 or tau>tau_max:
                    need=True; reason='time_invalid'
                else:
                    vest = (vb + tau*(vb-va)) if use_sgve else vb
                    if not np.isfinite(vest).all(): need=True; reason='estimate_invalid'
        if need:
            v=vel(x,t,k); refresh+=1; cons_reuse=0
            if use_raic and hist and seg_reuse>0:
                (tr,xr,vr)=hist[-1]
                c = xr + 0.5*(t-tr)*(vr+v) - x
                if np.isfinite(c).all():
                    pending=c; corr+=1; x_corr=x+c
                else: x_corr=x
            else:
                pending=None; x_corr=x
            seg_reuse=0
            hist.append((t,x_corr.copy(),v.copy())); hist=hist[-2:]
            last_ref_state=x_corr.copy(); branch='refresh'
        else:
            v=vest; reuse+=1; seg_reuse+=1; cons_reuse+=1; pending=None; branch='reuse'
        x=x+dt*v
        if pending is not None:
            x=x+pending; pending=None
        decisions.append((k,branch,reason,round(g,3) if g is not None else None))
    err=float(np.sqrt(np.mean((x-ref_final)**2))); ref=float(np.sqrt(np.mean(ref_final**2)))
    time_ratio=(refresh*1.0+reuse*latency)/N
    return dict(rel=err/ref, refresh=refresh, reuse=reuse, corr=corr, speedup=1.0/time_ratio, decisions=decisions)

if __name__=='__main__':
    dim=(8,10,6,5)
    for field in ['a','b','c','d','e','f']:
        line=[field]
        for mr in [2,3,4,6,8]:
            for raic,sgve in [(True,True),(False,True),(True,False),(False,False)]:
                r=run(dim,field=field,max_reuse=mr,use_raic=raic,use_sgve=sgve,seed=3)
                line.append(f"mr{mr}{'R' if raic else '-'}{'S' if sgve else '-'}:{r['rel']:.3f}/{r['speedup']:.2f}x")
        print(' '.join(line))
