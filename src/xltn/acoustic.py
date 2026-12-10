"""Limited GMMHMM adapter: explicit topology, floored M-step and aligned diagnostics.
Uses hmmlearn 0.3.3 private E/M hooks; version pinned and focused integration tested.
"""
import time,pickle
import numpy as np
from hmmlearn.hmm import GMMHMM
from sklearn.cluster import KMeans

class FlooredGMMHMM(GMMHMM):
 def _do_mstep(self,stats):
  super()._do_mstep(stats)
  self.covars_=np.maximum(self.covars_,self.variance_floor)
  self.weights_=np.maximum(self.weights_,1e-8);self.weights_/=self.weights_.sum(axis=1,keepdims=True)
  self.startprob_=np.r_[1.,np.zeros(self.n_components-1)]
  self.transmat_=np.where(self.allowed_transitions,self.transmat_,0)
  totals=self.transmat_.sum(axis=1,keepdims=True)
  if np.any(totals<=0):raise ValueError('Empty transition row')
  self.transmat_/=totals

def fit_gmmhmm(sequences,states,mixtures,config,regularization_factor=1):
 if not sequences or any(len(x)<states for x in sequences):raise ValueError('Too few frames for temporal state initialization')
 X=np.vstack(sequences);lengths=[len(x) for x in sequences];d=X.shape[1];p=config
 h=FlooredGMMHMM(n_components=states,n_mix=mixtures,covariance_type='diag',n_iter=p['max_iter'],tol=p['delta_ll_per_frame'],random_state=p['seed'],init_params='',params='tmcw',weights_prior=1+.01*regularization_factor,means_weight=.001*regularization_factor,covars_prior=0,covars_weight=.01*regularization_factor,min_covar=p['variance_floor'])
 h.variance_floor=p['variance_floor']*regularization_factor;h.allowed_transitions=np.eye(states,dtype=bool)|np.eye(states,k=1,dtype=bool);h.startprob_=np.r_[1.,np.zeros(states-1)];h.transmat_=np.eye(states)*.6+np.eye(states,k=1)*.4;h.transmat_[-1,-1]=1.;h.weights_=np.ones((states,mixtures))/mixtures;h.means_=np.empty((states,mixtures,d));h.covars_=np.empty((states,mixtures,d));init_start=time.perf_counter()
 for state in range(states):
  pool=np.vstack([np.array_split(x,states)[state] for x in sequences]);km=KMeans(mixtures,n_init=3,random_state=p['seed']).fit(pool);h.means_[state]=km.cluster_centers_;h.covars_[state]=np.maximum(pool.var(axis=0),h.variance_floor);counts=np.bincount(km.labels_,minlength=mixtures)+.01;h.weights_[state]=counts/counts.sum()
 h._init(X,lengths);h._check();init_seconds=time.perf_counter()-init_start;history=[];stable_count=0;previous_parameters=None;start=time.perf_counter();reason='iteration_cap'
 for iteration in range(p['max_iter']+1):
  stats,ll=h._do_estep(X,lengths);mass=stats['post_mix_sum'];pars=np.r_[h.means_.ravel(),h.covars_.ravel(),h.weights_.ravel(),h.transmat_.ravel()];change=float(np.max(abs(pars-previous_parameters))) if previous_parameters is not None else None;delta=(float(ll)-history[-1]['total_log_likelihood'])/len(X) if history else None
  if not np.isfinite(ll) or not np.isfinite(pars).all() or h.covars_.min()<=0:raise ValueError('Nonfinite/invalid model')
  history.append(dict(em_updates=iteration,total_log_likelihood=float(ll),log_likelihood_per_frame=float(ll/len(X)),delta_ll_per_frame=delta,max_parameter_change=change,min_covariance=float(h.covars_.min()),mean_covariance=float(h.covars_.mean()),min_weight=float(h.weights_.min()),weights=h.weights_.tolist(),state_effective_frames=stats['post_sum'].tolist(),mixture_effective_frames=mass.tolist(),min_mixture_effective_frames=float(mass.min())))
  if p.get('capture_gaussian_parameters', False):
   history[-1]['gaussian_means'] = h.means_.tolist()
   history[-1]['gaussian_variances'] = h.covars_.tolist()
  # MAP + flooring: call this stable, never ML-converged. Track true data LL only.
  if delta is not None and abs(delta)<=p['delta_ll_per_frame'] and change<=p['parameter_tolerance']:stable_count+=1
  else:stable_count=0
  if stable_count>=p['patience']:reason='map_parameter_stable';break
  if iteration==p['max_iter']:break
  previous_parameters=pars.copy();h._do_mstep(stats);h._check()
 fit_seconds=time.perf_counter()-start;score=h.score(X,lengths);posterior=h.predict_proba(X,lengths);decode=h.decode(sequences[0],algorithm='viterbi');finalmass=np.array(history[-1]['mixture_effective_frames']);collapse=bool(finalmass.min()<p['collapse_effective_frames']);roundtrip=pickle.loads(pickle.dumps(h));error=abs(roundtrip.score(X,lengths)-score)
 if not np.isfinite(score) or not np.isfinite(decode[0]) or error>1e-8 or not np.allclose(h.transmat_.sum(1),1) or not np.allclose(h.weights_.sum(1),1) or np.any(h.transmat_[~h.allowed_transitions]!=0):raise ValueError('Final model health/roundtrip failure')
 return h,dict(status='FAIL' if collapse else 'PASS',error='component_occupancy_below_one_frame' if collapse else '',states=states,mixtures=mixtures,dimension=d,utterances=len(lengths),frames=len(X),lengths=lengths,init_seconds=init_seconds,fit_seconds=fit_seconds,em_updates=len(history)-1,stopping_reason=reason,history=history,min_effective_frames=float(finalmass.min()),support_warning=bool(finalmass.min()<d),final_total_log_likelihood=float(score),save_load_abs_error=float(error),regularization_factor=regularization_factor,parameter_count=states*(mixtures*2*d+mixtures-1)+(states-1),topology='self/next, learned allowed transitions, fixed start0, final absorbing; forward sums over final states',objective_note='data likelihood only; MAP penalty not computed; floored regularized M-step is not pure ML EM')
