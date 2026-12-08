"""Read-only measurements of the actual RSL-RL 3.2.0 update path."""
import math

import torch


def gaussian_kl(old_mean, old_std, new_mean, new_std):
    """KL from the behavior distribution to the current diagonal Gaussian."""
    variance_ratio = (old_std / new_std).square()
    return (torch.log(new_std/old_std)
            + .5 * (variance_ratio + ((old_mean-new_mean)/new_std).square() - 1)).sum(-1)


def gae_targets(reward, done, value, last, gamma, lam):
    advantage = torch.zeros_like(last)
    returns = torch.empty_like(value)
    for i in range(len(value)-1, -1, -1):
        nxt = last if i==len(value)-1 else value[i+1]
        continuation = (~done[i].bool()).float()
        td = reward[i] + gamma*nxt*continuation - value[i]
        advantage = td + gamma*lam*continuation*advantage
        returns[i] = advantage + value[i]
    return returns


def log_prob(action, mean, std):
    return (-.5 * ((action-mean)/std).square() - std.log() - .5*math.log(2*math.pi)).sum(-1)


def decimate(values, count=512):
    flat = values.flatten()
    return flat[::max(1, flat.numel()//count)][:count]


def distribution(values):
    flat = values.detach().float().flatten()
    finite = torch.isfinite(flat)
    mask = torch.where(finite, flat, 0)
    sample = decimate(mask)
    qs = torch.quantile(sample, torch.tensor([.01,.5,.95,.99],device=flat.device))
    n, lo, hi, avg, *q = torch.cat((
        (~finite).sum().float()[None], mask.min()[None], mask.max()[None], mask.mean()[None], qs
    )).cpu().tolist()
    return {"nonfinite":int(n), "min":lo, "max":hi, "mean":avg, "sample_quantiles_01_50_95_99":q}


def policy_on(policy, obs):
    policy._update_distribution(policy.actor_obs_normalizer(policy.get_actor_obs(obs)))
    return policy.action_mean.detach().clone(), policy.action_std.detach().clone(), policy.evaluate(obs).detach().clone()


class PPOAudit:
    """Observe upstream storage and losses without replacing gradients or consuming RNG."""
    def __init__(self, algorithm, probe, bridge):
        self.alg = algorithm
        self.bridge = bridge
        self.probe = probe
        self.policy = algorithm.policy
        assert not self.policy.is_recurrent and algorithm.symmetry is None and algorithm.rnd is None
        with torch.no_grad():
            self.reference = policy_on(self.policy, probe)
            self.previous = self.reference
            self.base_params = [v.detach().clone() for v in self.policy.parameters()]
            self.base_norms = self.norm_buffers()
        self.update_log = None
        self.first_rollout = None
        self.timeout_proof = None
        self.updates = 0
        self.install_rollout_observers()

    def norm_buffers(self):
        return {name:tuple(getattr(normalizer,a).detach().clone() for a in ("_mean","_var","count"))
                for name,normalizer in (("actor",self.policy.actor_obs_normalizer),
                                        ("critic",self.policy.critic_obs_normalizer))}

    def install_rollout_observers(self):
        alg = self.alg
        native_step, native_returns = alg.process_env_step, alg.compute_returns

        def step(obs, reward, done, extras):
            first = self.first_rollout is None
            timeout = extras["time_outs"].bool()
            need_timeout = self.timeout_proof is None and bool(timeout.any())
            idx = alg.storage.step
            if first or need_timeout:
                transition = alg.transition
                value_before = transition.values.squeeze(1).clone()
                action_before = transition.actions.clone()
                old_logp = transition.actions_log_prob.clone()
                old_mean, old_std = transition.action_mean.clone(), transition.action_sigma.clone()
                old_state = transition.observations.clone()
            native_step(obs, reward, done, extras)
            st = alg.storage
            if first or need_timeout:
                reward_target = reward + alg.gamma*value_before*timeout
                error = (st.rewards[idx].squeeze(1)-reward_target).abs().max().item()
                assert error < 5e-6
                assert torch.equal(st.actions[idx],action_before)
                assert all(torch.equal(st.observations[name][idx],x) for name,x in old_state.items())
                assert torch.equal(st.dones[idx].squeeze(1).bool(),done.bool())
                assert torch.equal(st.actions_log_prob[idx].squeeze(1),old_logp)
                logerr = (old_logp-log_prob(action_before,old_mean,old_std)).abs().max().item()
                assert logerr < 2e-4
                if first:
                    native = self.bridge.first_actions
                    assert native is not None
                    sent, executed = native
                    assert torch.equal(sent, action_before)
                    assert torch.equal(executed,action_before.clamp(-1,1))
                    self.first_rollout={"stored_raw_actions":True,"observations_match":True,
                                        "executed_matches_clip":True,"gaussian_log_prob_max_abs_error":logerr,
                                        "reward_adjustment_max_abs_error":error}
                if need_timeout:
                    assert bool(done.bool()[timeout].all())
                    self.timeout_proof={"rollout_update":self.updates+1,"rollout_step":idx+1,
                                        "timeout_rows":int(timeout.sum()),"timeouts_mark_done":True,
                                        "reward_bootstrap_max_abs_error":error,
                                        "bootstrap":"gamma * rollout-time V(s_t) following installed upstream PPO"}
        def returns(obs):
            native_returns(obs)
            st = alg.storage
            if self.updates==0 or (self.timeout_proof and "gae_max_abs_error" not in self.timeout_proof):
                target=gae_targets(st.rewards,st.dones,st.values,self.policy.evaluate(obs).detach(),alg.gamma,alg.lam)
                error=(st.returns-target).abs().max().item()
                assert error < 5e-6
                adv=target-st.values
                adv=(adv-adv.mean())/(adv.std()+1e-8)
                adv_error=(st.advantages-adv).abs().max().item()
                assert adv_error < 5e-6
                current=self.first_rollout if not self.timeout_proof else self.timeout_proof
                current.update(gae_max_abs_error=error,normalized_advantage_max_abs_error=adv_error)
        alg.process_env_step=step
        alg.compute_returns=returns

    def audit_update(self, native_update):
        alg = self.alg
        storage = alg.storage
        policy = self.policy
        original_generator = storage.mini_batch_generator
        original_log_prob = policy.get_actions_log_prob
        native_clip = torch.nn.utils.clip_grad_norm_
        rows, samples, gradients, rates = [], [], [], []
        actor_grad,critic_grad=[],[]
        current = None
        with torch.no_grad():
            values = {k:distribution(getattr(storage,k)) for k in ("rewards","values","advantages","returns")}
            flat = storage.observations.flatten(0,1)
            subset = flat[::max(1,len(flat)//1024)][:1024]
            observation_ranges={}
            for name,key,normalizer in (("actor","state",policy.actor_obs_normalizer),
                                        ("critic","privileged_state",policy.critic_obs_normalizer)):
                raw=flat[key]
                ranges=distribution(normalizer(subset[key]))
                lo=normalizer(raw.amin(0)).min().item()
                hi=normalizer(raw.amax(0)).max().item()
                observation_ranges[name]=ranges|{"actual_min":lo,"actual_max":hi}

        def minibatches(*args, **kwargs):
            nonlocal current
            for batch in original_generator(*args,**kwargs):
                current = batch
                yield batch

        def measure(actions):
            logp = original_log_prob(actions)
            with torch.no_grad():
                _, _, _, advantage, _, old_log, old_mu, old_sigma, _, _ = current
                ratio = (logp.detach()-old_log.squeeze(-1)).exp()
                kl = gaussian_kl(old_mu,old_sigma,policy.action_mean.detach(),policy.action_std.detach())
                outside=(ratio-1).abs()>alg.clip_param
                clipped=((ratio>1+alg.clip_param)&(advantage.squeeze(-1)>0))|((ratio<1-alg.clip_param)&(advantage.squeeze(-1)<0))
                rows.append(torch.stack((kl.mean(), ratio.mean(), ratio.max(), outside.float().mean(),
                                         clipped.float().mean(), policy.entropy.detach().mean(),
                                         (~torch.isfinite(ratio)).sum())))
                samples.append(decimate(ratio,256))
            return logp

        def clip(parameters, limit, *args, **kwargs):
            actor_grad.append(torch.stack([p.grad.detach().norm() for p in policy.actor.parameters()]).norm())
            critic_grad.append(torch.stack([p.grad.detach().norm() for p in policy.critic.parameters()]).norm())
            total = native_clip(parameters,limit,*args,**kwargs)
            gradients.append(total.detach())
            rates.append(float(alg.optimizer.param_groups[0]["lr"]))
            return total

        storage.mini_batch_generator=minibatches
        policy.get_actions_log_prob=measure
        torch.nn.utils.clip_grad_norm_=clip
        try:
            losses=native_update()
        finally:
            storage.mini_batch_generator=original_generator
            policy.get_actions_log_prob=original_log_prob
            torch.nn.utils.clip_grad_norm_=native_clip
        with torch.no_grad():
            matrix = torch.stack(rows)
            means = matrix.mean(0).cpu().tolist()
            norms = torch.stack(gradients)
            first = matrix[0].cpu().tolist()
            now = policy_on(policy,self.probe)
            baseline_kl = gaussian_kl(*self.reference[:2],*now[:2]).mean().item()
            step_kl = gaussian_kl(*self.previous[:2],*now[:2]).mean().item()
            self.previous = now
            base = torch.stack([p.square().sum() for p in self.base_params]).sum()
            diff = torch.stack([(a-b).square().sum() for a,b in zip(policy.parameters(),self.base_params)]).sum()
            normalizers={}
            for name,(mu,var,n) in self.norm_buffers().items():
                oldmu,oldvar,_ = self.base_norms[name]
                normalizers[name]={"mean":mu.flatten().cpu().tolist(),"variance":var.flatten().cpu().tolist(),
                                   "count":int(n),"mean_drift_l2":(mu-oldmu).norm().item(),
                                   "variance_drift_l2":(var-oldvar).norm().item()}
            flat=torch.cat(samples)
            self.update_log={
                "lr_by_minibatch":rates,"ppo_kl_behavior_to_current":means[0],"ppo_clip_fraction":means[3],
                "ppo_active_clip_fraction":means[4],"ratio_mean":means[1],"ratio_max":matrix[:,2].max().item(),
                "ratio_sample_quantiles_01_50_95_99":torch.quantile(flat,torch.tensor([.01,.5,.95,.99],device=flat.device)).cpu().tolist(),
                "minibatches_behavior_kl":matrix[:,0].cpu().tolist(),
                "minibatches_ratio_max":matrix[:,2].cpu().tolist(),
                "minibatches_clip_fraction":matrix[:,3].cpu().tolist(),
                "first_minibatch_kl":first[0],"first_minibatch_ratio_mean":first[1],
                "first_minibatch_clip_fraction":first[3],"nonfinite_ratios":int(matrix[:,6].sum().item()),
                "entropy":means[5],"action_std":now[1][0].cpu().tolist(),
                "gradient_preclip_mean":norms.mean().item(),"gradient_preclip_max":norms.max().item(),
                "gradient_clip_fraction":(norms>alg.max_grad_norm).float().mean().item(),
                "actor_mlp_grad_preclip_mean":torch.stack(actor_grad).mean().item(),
                "critic_mlp_grad_preclip_mean":torch.stack(critic_grad).mean().item(),
                "base_to_current_kl_on_frozen_probe":baseline_kl,"previous_to_current_kl_on_frozen_probe":step_kl,
                "parameters_l2_delta":diff.sqrt().item(),"parameters_relative_l2_delta":(diff/base).sqrt().item(),
                "rollout_statistics":values,"normalized_observation_statistics":observation_ranges,
                "normalizers":normalizers,
            }
        self.updates+=1
        return losses
