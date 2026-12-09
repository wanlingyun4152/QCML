"""Numerical definitions from SI S1.3, S2.4 and S5.3. Times must use the same units."""
import numpy as np

def amplitude_errors(target,prediction,valid_mask):
    y,p=np.asarray(target,dtype=float),np.asarray(prediction,dtype=float)
    m=np.asarray(valid_mask,dtype=bool)
    if y.ndim!=2 or y.shape!=p.shape or y.shape!=m.shape or not len(y) or np.any(m.sum(1)==0):
        raise ValueError("Expected matching arrays and at least one valid coordinate per sample")
    if not (np.isfinite(y[m]).all() and np.isfinite(p[m]).all()):raise ValueError("Nonfinite valid amplitude")
    err=np.zeros(y.shape);err[m]=p[m]-y[m];sse=(err*err).sum(1);n=m.sum(1)
    return {"pooled_RMSE":float(np.sqrt(sse.sum()/n.sum())),"sample_MSE":float(np.mean(sse/n)),
            "weighted_batch_objective":float(np.mean(sse)),"unweighted_batch_objective":float(np.mean(sse/n))}

def parameter_variation(theta):
    """One task, fixed orbital order and generator convention; theta contains valid columns only."""
    a=np.asarray(theta,dtype=float)
    if a.ndim!=2 or min(a.shape)<1 or a.shape[0]<2 or not np.isfinite(a).all():raise ValueError("Invalid geometry-by-amplitude matrix")
    return float(a.var(axis=0,ddof=1).sum())

def workflow_times(n_label,m,t_vqe,t_ft,t_desc,t_infer,t_state_obs,t_pre=0):
    """M additional geometries exclude adaptation labels. Reused pretraining: t_pre=0."""
    if not all(isinstance(n,(int,np.integer)) and n>=0 for n in (n_label,m)):
        raise ValueError("Counts must be nonnegative integers")
    costs=np.asarray([t_vqe,t_ft,t_desc,t_infer,t_state_obs,t_pre],dtype=float)
    if not np.isfinite(costs).all() or (costs<0).any():raise ValueError("Invalid time")
    per=t_desc+t_infer+t_state_obs
    setup=t_pre+n_label*t_vqe+t_ft
    return {"qcml":setup+m*per,"direct_vqe":m*t_vqe,
            "incremental_break_even":setup/(t_vqe-per) if t_vqe>per else None}
