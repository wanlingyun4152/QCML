"""Three independent small starts per geometry; no intergeometry warm start.
Seed0 is retained only when the whole locked label-quality protocol passes.
"""
from pathlib import Path
import csv
import itertools
import time
import numpy as np
from .common import write, sha


def optimize_start(ansatz,ham,ci,E_FCI,seed,optimizer,thresholds,out):
    from scipy.optimize import minimize
    out=Path(out);out.mkdir(exist_ok=False)
    theta0=np.random.default_rng(seed).normal(0,optimizer['init_scale'],size=ansatz.nparams)
    np.save(out/'initial_theta.npy',theta0,allow_pickle=False)
    calls=0;accepted=0;start=time.perf_counter()
    f=(out/'history.tsv').open('w',encoding='utf-8',newline='')
    w=csv.writer(f,delimiter='\t');w.writerow(['evaluation','seconds','E_Eh','gradient_inf','quadrature_order'])
    it=(out/'iterations.tsv').open('w',encoding='utf-8',newline='')
    wi=csv.writer(it,delimiter='\t');wi.writerow(['iteration','evaluation','seconds','E_Eh','gradient_inf'])
    latest={}
    def fun(x):
        nonlocal calls,latest
        e,g=ansatz.value_grad(x);calls+=1
        if not np.isfinite(e) or not np.isfinite(g).all():
            raise RuntimeError('Nonfinite VQE objective')
        latest={'E':e,'g':float(abs(g).max())}
        w.writerow([calls,time.perf_counter()-start,e,latest['g'],max(ansatz.last_quadrature['orders_last_to_first'])]);f.flush()
        return e,g
    def callback(x):
        nonlocal accepted
        accepted+=1
        wi.writerow([accepted,calls,time.perf_counter()-start,latest['E'],latest['g']]);it.flush()
        np.save(out/'latest_theta.npy',x,allow_pickle=False)
    try:
        opt=minimize(fun,theta0,method=optimizer['method'],jac=True,callback=callback,
                     options={k:optimizer[k] for k in ('maxiter','ftol','gtol','maxls','maxcor')})
    finally:
        f.close();it.close()
    e,g=ansatz.value_grad(opt.x);state=ansatz.state(opt.x);norm=float(state@state);gmax=float(abs(g).max());ss=ham.spin_square(state)
    delta=float(e-E_FCI);fidelity=float((state@ci)**2/((state@state)*(ci@ci)))
    checks={'optimizer_success':bool(opt.success),'gradient_lt_1e_5':gmax<thresholds['gradient_inf'],
            'norm':abs(norm-1)<thresholds['norm_error'],'S2':abs(ss)<thresholds['abs_S2'],
            'variational_reference':delta>=thresholds['min_variational_gap_Eh'],
            'label_energy_error':delta<=thresholds['max_label_gap_Eh'],
            'finite':bool(np.isfinite(state).all() and np.isfinite(g).all() and np.isfinite(e))}
    checks={k:bool(v) for k,v in checks.items()}
    np.savez_compressed(out/'optimized.npz',theta=opt.x,state_ci=state)
    row={'seed':seed,'n_parameters':ansatz.nparams,'E_total_Eh':float(e),'E_full_FCI_Eh':float(E_FCI),
         'delta_Eh':delta,'norm2':norm,'S2':ss,'gradient_inf':gmax,'fidelity_to_full_FCI':fidelity,
         'optimizer_success':bool(opt.success),'optimizer_status':int(opt.status),'optimizer_message':str(opt.message),
         'iterations':int(opt.nit),'evaluations':int(opt.nfev),'seconds':time.perf_counter()-start,
         'checks':checks,'quality_passed':all(checks.values()),'initial_theta_sha256':sha(out/'initial_theta.npy'),
         'optimized_sha256':sha(out/'optimized.npz'),'gradient_quadrature':ansatz.last_quadrature,
         'FCI_used_as_initial_state':False,'cross_geometry_warm_start':False}
    write(out/'result.json',row)
    return row,np.array(opt.x),np.array(state)


def label_quality(results,thetas,states,thresholds):
    if len(results)!=3 or [r['seed'] for r in results]!=[0,1,2] or len(thetas)!=3 or len(states)!=3:
        raise ValueError('Require exactly seeds 0/1/2')
    pairs=[]
    for a,b in itertools.combinations(range(3),2):
        dt=np.asarray(thetas[a])-np.asarray(thetas[b]);sa,sb=np.asarray(states[a]),np.asarray(states[b])
        pairs.append({'seeds':[a,b],'energy_difference_Eh':abs(results[a]['E_total_Eh']-results[b]['E_total_Eh']),
                      'parameter_RMSE':float(np.sqrt(np.mean(dt*dt))),
                      'parameter_max_abs':float(abs(dt).max()),
                      'state_overlap_squared':float((sa@sb)**2/((sa@sa)*(sb@sb)))})
    spread=max(r['E_total_Eh'] for r in results)-min(r['E_total_Eh'] for r in results)
    checks={'all_seed_quality_checks':all(r['quality_passed'] for r in results),
            'energy_repeatability':spread<=thresholds['seed_energy_spread_Eh'],
            'parameter_repeatability':max(p['parameter_RMSE'] for p in pairs)<=thresholds['seed_parameter_rmse'],
            'state_repeatability':min(p['state_overlap_squared'] for p in pairs)>=thresholds['seed_min_overlap_squared']}
    checks={k:bool(v) for k,v in checks.items()}
    return {'checks':checks,'passed':all(checks.values()),'pairs':pairs,'energy_spread_Eh':float(spread),
            'selected_seed':0 if all(checks.values()) else None,
            'selection_rule':'fixed seed0, not the lowest noisy seed energy; all three must pass',
            'global_uniqueness_proven':False,'cross_geometry_continuity_proven':False}


def build_parameter_map(ops,labels):
    return [{'parameter_index':i,'layer':0,'base_index':i,'label':label,
             'terms':[{'word':[list(t) for t in w],'coefficient':float(c)} for w,c in sorted(op.terms.items())]}
            for i,(op,label) in enumerate(zip(ops,labels))]
