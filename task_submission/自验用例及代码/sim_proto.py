import numpy as np

def make_grid(N, shift):
    base = np.linspace(1.0, 0.0, N+1).astype(np.float64)
    sig = shift*base/(1.0+(shift-1.0)*base)
    return 1.0 - sig

def spectral_gate(x_cur, x_ref, grid, power):
    # x shape [B, rows, D], rows = T*H*W
    T,H,W = grid
    x = x_cur.reshape(x_cur.shape[0], T, H, W, -1)
    r = x_ref.reshape(x_ref.shape[0], T, H, W, -1)
    # rfftn over (T,H,W) per feature
    Xc = np.fft.rfftn(x, axes=(1,2,3))
    Xr = np.fft.rfftn(r, axes=(1,2,3))
    diff = Xc - Xr
    # radial frequency weights
    ft = np.fft.fftfreq(T)  # [-0.5,0.5)
    fh = np.fft.fftfreq(H)
    fw = np.fft.rfftfreq(W)
    FT, FH, FW = np.meshgrid(ft, fh, fw, indexing='ij')
    rad = np.sqrt(FT**2 + FH**2 + FW**2)
    fmax = np.sqrt(0.5**2+0.5**2+0.5**2)
    w = (rad/fmax)**power
    num = np.sum(w[None,:,:,:,None] * np.abs(diff)**2)
    den = np.sum(w[None,:,:,:,None] * np.abs(Xr)**2)
    return float(np.sqrt(num/(den+1e-12)))

def run(dim, N=50, shift=12.0, threshold=0.3, power=3.0, max_reuse=8, tau_max=4.0, field='w', seed=0, latency=0.03):
    rng = np.random.default_rng(seed)
    D = dim[0]; T = dim[1]; H = dim[2]; W = dim[3]
    rows = T*H*W
    x0 = rng.standard_normal((1, rows, D)).astype(np.float32)
    x1 = rng.standard_normal((1, rows, D)).astype(np.float32)
    grid=(T,H,W)
    tgrid = make_grid(N, shift)
    # smooth target: x1 slightly correlated to x0? keep independent noise-ish
    def velocity(x, t, k):
        one_minus_t = max(1.0 - t, 1e-3)
        base = (x1 - x)/one_minus_t  # exact rectified flow
        if field == 'const':
            return base
        if field == 'w':  # time-varying speed
            w = 1.0 + 0.5*np.sin(2.2*np.pi*t + 0.3)
            return w*base
        if field == 'w2':
            w = 1.0 + 0.8*np.sin(3.0*np.pi*t)
            return w*base
        # 'nl': nonlinear in x
        w = 1.0 + 0.5*np.sin(2.2*np.pi*t + 0.3)
        return w*base + 0.5*np.sin(np.pi*t)*np.tanh(x*0.5)

    # reference
    x = x0.copy()
    for k in range(N-1):
        v = velocity(x, tgrid[k], k)
        x = x + (tgrid[k+1]-tgrid[k])*v
    x_ref_final = x

    # accelerated
    x = x0.copy()
    hist = []  # list of (t, state_gen, vel_gen)
    refresh_count = 0; reuse_count = 0; corr_count = 0
    seg_reuse = 0
    last_ref_state = None
    pending_corr = None
    prev_branch_refresh = None
    consecutive_reuse = 0
    decisions=[]
    for k in range(N-1):
        t = tgrid[k]
        dt = tgrid[k+1]-tgrid[k]
        need_refresh = False; reason=''
        v_est = None
        # gate
        if not hist:
            need_refresh=True; reason='cache_not_ready'; g=None
        elif hist:
            g = spectral_gate(x, last_ref_state, grid, power)
            if not np.isfinite(g):
                need_refresh=True; reason='gate_invalid'
            elif g > threshold:
                need_refresh=True; reason='spectral'
        if not need_refresh:
            if len(hist) < 2:
                need_refresh=True; reason='insufficient_history'
            elif consecutive_reuse >= max_reuse:
                need_refresh=True; reason='max_reuse'
            else:
                (ta, xa, va),(tb, xb, vb) = hist[-2], hist[-1]
                dt_h = tb-ta
                tau = (t - tb)/dt_h if abs(dt_h)>1e-9 else float('nan')
                if not np.isfinite(tau) or tau < 0 or tau > tau_max:
                    need_refresh=True; reason='time_invalid'
                else:
                    v_est = vb + tau*(vb-va)
                    if not np.isfinite(v_est).all():
                        need_refresh=True; reason='estimate_invalid'
        if need_refresh:
            v = velocity(x, t, k)
            refresh_count += 1
            consecutive_reuse = 0
            # RAIC if previous segment had reuse
            if hist and seg_reuse > 0:
                (tr, xr, vr) = hist[-1]
                corr = xr + 0.5*(t - tr)*(vr + v) - x
                if np.isfinite(corr).all():
                    pending_corr = corr
                    corr_count += 1
                    x_corr_state = x + corr
                else:
                    x_corr_state = x
            else:
                pending_corr = None
                x_corr_state = x
            seg_reuse = 0
            hist.append((t, x_corr_state.copy(), v.copy()))
            if len(hist) > 2: hist = hist[-2:]
            last_ref_state = x_corr_state.copy()
            branch='refresh'
        else:
            v = v_est
            reuse_count += 1; seg_reuse += 1
            consecutive_reuse += 1
            pending_corr = None
            branch='reuse'
        x = x + dt*v
        if pending_corr is not None:
            x = x + pending_corr
            pending_corr = None
        decisions.append((k, branch, reason, g))

    err = float(np.sqrt(np.mean((x - x_ref_final)**2)))
    ref = float(np.sqrt(np.mean(x_ref_final**2)))
    rel = err/ref
    # nominal PSNR mapping: assume output range normalized; compare relative
    time_ratio = (refresh_count*1.0 + reuse_count*latency)/N
    return dict(rel_err=rel, refresh=refresh_count, reuse=reuse_count, corr=corr_count,
                speedup=1.0/time_ratio, decisions=decisions)

if __name__ == '__main__':
    dim=(8, 10, 6, 5)
    for field in ['const','w','w2','nl']:
        for mr in [3,4,6,8,12]:
            r = run(dim, field=field, max_reuse=mr, seed=1)
            print(field, 'max_reuse', mr, 'rel_err=%.4f'%r['rel_err'], 'speedup=%.2fx'%r['speedup'], 'refresh', r['refresh'], 'reuse', r['reuse'], 'corr', r['corr'])
    r = run(dim, field='w', max_reuse=8, seed=1)
    print([ (k,b,rs, None if g is None else round(g,3)) for k,b,rs,g in r['decisions']])
