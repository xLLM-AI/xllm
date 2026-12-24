import numpy as np
from sim_proto2 import make_grid, spectral_gate

def run(dim, field='a', estimator='e1', max_reuse=4, tau_max=8.0, gamma=0.5, threshold=0.3, power=3.0, N=50, shift=12.0, seed=3, use_raic=True, latency=0.03):
    rng=np.random.default_rng(seed); D,T,H,W=dim; rows=T*H*W; grid=(T,H,W)
    x0=rng.standard_normal((1,rows,D)).astype(np.float32)
    x1=(rng.standard_normal((1,rows,D))+0.5*np.roll(x0,1,axis=1)).astype(np.float32)
    tgrid=make_grid(N,shift)
    if field=='a': vel=lambda x,t: (1+0.6*np.sin(2*np.pi*t+0.4))*(x1-x)
    elif field=='b': vel=lambda x,t: (1+0.9*np.sin(3*np.pi*t))*(x1-x)
    elif field=='c': vel=lambda x,t: (1+0.6*np.sin(2*np.pi*t+0.4))*(x1-x)+0.4*np.sin(np.pi*t)*np.tanh(x*0.7)
    elif field=='d': vel=lambda x,t: (1+1.5*np.exp(-((t-0.75)/0.12)**2))*(x1-x)
    elif field=='f': vel=lambda x,t: (1+0.5*np.sin(6*np.pi*t)*np.exp(-4*t))*(x1-x)
    elif field=='g': # two frequency smooth
        vel=lambda x,t: (1.0+0.4*np.sin(2*np.pi*t)+0.3*np.cos(np.pi*t))*(x1-x)
    x=x0.copy()
    for k in range(N-1):
        x=x+(tgrid[k+1]-tgrid[k])*vel(x,tgrid[k])
    ref=x
    x=x0.copy(); hist=[]; refresh=reuse=seg_reuse=cons=0; last_ref=None; pending=None
    for k in range(N-1):
        t=tgrid[k]; dt=tgrid[k+1]-tgrid[k]
        need=False; g=None
        if not hist: need=True; g=0.0
        else:
            g=spectral_gate(x,last_ref,grid,power)
            if not np.isfinite(g) or g>threshold: need=True
        if not need:
            if len(hist)<2: need=True
            elif cons>=max_reuse: need=True
            else:
                (ta,xa,va),(tb,xb,vb)=hist[-2],hist[-1]
                dth=tb-ta; tau=(t-tb)/dth if abs(dth)>1e-9 else np.nan
                if not np.isfinite(tau) or tau<0 or tau>tau_max: need=True
                else:
                    if estimator=='e1':
                        v=vb
                    elif estimator=='e2':
                        v=vb+tau*(vb-va)
                    elif estimator=='e3':
                        v=vb+gamma*tau*(vb-va)
                    elif estimator=='e4':
                        d2=dth*dth
                        s_state=2*(xb-xa-dth*va)/d2 if d2>1e-12 else 0
                        v=vb+(t-tb)*s_state
                    elif estimator=='e5': # state-guided slope with damping
                        d2=dth*dth
                        s_state=2*(xb-xa-dth*va)/d2 if d2>1e-12 else 0
                        v=vb+gamma*(t-tb)*s_state
                    elif estimator=='e6': # secant blend with state-based avg velocity residual
                        v=vb+gamma*np.clip(tau,0,2.0)*(vb-va)
                    if not np.isfinite(v).all(): need=True
        if need:
            v=vel(x,t); refresh+=1; cons=0
            if use_raic and hist and seg_reuse>0:
                (tr,xr,vr)=hist[-1]
                c=xr+0.5*(t-tr)*(vr+v)-x
                if np.isfinite(c).all():
                    pending=c; x_corr=x+c
                else: x_corr=x
            else: pending=None; x_corr=x
            seg_reuse=0; hist.append((t,x_corr.copy(),v.copy())); hist=hist[-2:]; last_ref=x_corr.copy()
        else:
            reuse+=1; seg_reuse+=1; cons+=1; pending=None
        x=x+dt*v
        if pending is not None: x=x+pending; pending=None
    rel=float(np.sqrt(np.mean((x-ref)**2))/np.sqrt(np.mean(ref**2)))
    return rel, refresh, reuse, 1.0/((refresh+reuse*latency)/N)

if __name__=='__main__':
    dim=(8,10,6,5)
    for field in ['a','b','c','d','f','g']:
        print("== field",field)
        for est in ['e1','e2','e3','e4','e5','e6']:
            vals=[]
            for mr in [2,3,4,6]:
                r,rf,ru,sp=run(dim,field=field,estimator=est,max_reuse=mr,gamma=0.5)
                vals.append(f"mr{mr}:{r:.3f}")
            print(f"  {est}: "+" ".join(vals))
