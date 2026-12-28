# -*- coding: utf-8 -*-
"""
hgsf.py

"""
import math
import time
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils import shuffle
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from model.models import (Autoencoder, ClusterProject, ProjectionHead,
                          CrossViewNTXent, MultiViewAttention)
from model.flow import FlowNet, FlowScheduler
from objectives.losses import ClusterLoss, entropy, log_center
from objectives.utils import EPS, next_batch_v, target_l2
from objectives.metrics import per_gene_pearson

# ============================================================
LOSS_KEYS = ['rec', 'flow', 'vel', 'cluster', 'entropy', 'rad', 'comp', 'total']
loss_hist = {k: [] for k in LOSS_KEYS}
val_pcc_list = []


# ============================================================
# HGSF (V-view)
# ============================================================
class HGSF(nn.Module):
    def __init__(self, config, cfg):
        super().__init__()
        self._config = config
        self.cfg = cfg
        self.view_num = config['view']
        self._latent_dim = config['Autoencoder']['arch1'][-1]

      
        for i in range(1, self.view_num + 1):
            self.add_module(
                f'autoencoder{i}',
                Autoencoder(
                    config['Autoencoder'][f'arch{i}'],
                    config['Autoencoder'][f'activations{i}'],
                    config['Autoencoder']['batchnorm']))

        self.flow = FlowNet(self._latent_dim)

        fc = config.get('flow', {})
        self.flow_scheduler = FlowScheduler(
            num_steps=fc.get('num_steps', 1),
            beta_t=fc.get('beta_t', 0.5),
            eps=fc.get('eps', 1e-4),
            symmetric=fc.get('symmetric', True),
            curv=fc.get('curv', 1e-9),
            ball_eps=fc.get('ball_eps', 1e-4),
        )

        
        self._auto_curv = fc.get('auto_curv', True)
        self._auto_curv_target = fc.get('auto_curv_target', 0.9)
        ace = fc.get('auto_curv_epochs', [3, 30])
        self._auto_curv_epochs = [ace] if isinstance(ace, int) else list(ace)
        self._auto_curv_done = set()

        if (not self._auto_curv) and self.flow_scheduler.euclidean_mode:
            print("[warn] auto_curv=False and curv~=0: paths are pure Euclidean straight lines. "
                  "For a fixed-hyperbolic ablation, set curv explicitly in config['flow'].")

        self._warned_no_sym = False

        self.clusterLayer = ClusterProject(
            self._latent_dim, config['training']['n_clusters'])

        self.AttentionLayer = MultiViewAttention(self._latent_dim)

        # ---- Cross-view alignment (regression version), replaces ClusterLoss(y_i, y_j) ----
        self.align_proj = ProjectionHead(self._latent_dim, out_dim=64)
        self.align_loss = CrossViewNTXent(temperature=0.5)

    def to_device(self, device):
        self.to(device)

    # ================= normalize the mask dtype =================
    @staticmethod
    def _bool_mask(mask):
        m = torch.as_tensor(mask)
        if m.dtype != torch.bool:
            m = m != 0
        return m

   
    @staticmethod
    def _entropy_weight(y):
        e = torch.as_tensor(entropy(y), device=y.device)
        if e.dim() == 1:
            e = e.view(-1, 1)
        return torch.exp(-e)


    def _supervised_pair(self, u, v):
        
        if self.flow_scheduler.symmetric:
            return True
        return (u == 0 and v == 1)

    # ================= auto-calibrate the curvature =================
    @torch.no_grad()
    def _auto_calibrate_curv(self, X_dev, mask_b, device, safety=1.15, n_sample=512):
       
        for i in range(1, self.view_num + 1):
            getattr(self, f'autoencoder{i}').eval()

        rs = []
        for v in range(self.view_num):
            idx = mask_b[:, v].nonzero(as_tuple=True)[0].cpu()
            if len(idx) == 0:
                continue
            sel = idx[torch.randperm(len(idx))[:n_sample]]
            x = X_dev[v]
            xb = x[sel.to(x.device)].to(device=device, dtype=torch.float32)
            rs.append(getattr(self, f'autoencoder{v + 1}').encoder(xb)
                      .norm(dim=-1).cpu())

        for i in range(1, self.view_num + 1):
            getattr(self, f'autoencoder{i}').train()

        if not rs:
            return

        R_z = torch.quantile(torch.cat(rs), 0.999).item()
        if (not math.isfinite(R_z)) or R_z < 1e-6:
            return

        curv_new = (self._auto_curv_target / (safety * R_z)) ** 2
        self.flow_scheduler.set_curv(curv_new)
        print(f"[auto_curv] R_z(99.9%)={R_z:.4f}, curv->{curv_new:.4f}, "
              f"R_ball={1.0 / math.sqrt(curv_new):.4f}, "
              f"approx. ball share={self._auto_curv_target / safety:.2f}")

    # ================= Training =================
    def train_poinc(self, config, X_dev, mask_dev, Y, tr_idx, val_idx, optimizer, device):
        criterion_cluster = ClusterLoss(  # kept from the original implementation (currently unused)
            config['training']['n_clusters'], 1.0, device).to(device)

        mask_b = self._bool_mask(mask_dev)
        flag = mask_b.long().to(device)
        V = self.view_num

        L_1 = self.cfg.lamda_List[self.cfg.flagwithAblation][0]
        L_2 = self.cfg.lamda_List[self.cfg.flagwithAblation][1]
        L_3 = self.cfg.lamda_List[self.cfg.flagwithAblation][2]
        L_4 = self.cfg.lamda_List[self.cfg.flagwithAblation][3]
        L_5 = self.cfg.lamda_List[self.cfg.flagwithAblation][4]   
        L_6 = self.cfg.lamda_List[self.cfg.flagwithAblation][5]  

        tr_cfg = config['training']
        w_cfg = tr_cfg.get('loss_weights', {})

        n_epochs = tr_cfg.get('n_epochs', 200)
        eval_every = tr_cfg.get('eval_every', 1)

        VEL_WARMUP_EPOCH = w_cfg.get('vel_warmup_epoch', 20)
        VEL_DT_MIN = w_cfg.get('vel_dt_min', 0.3)   # no longer used after CDC; kept for compatibility
        VEL_DT_MAX = w_cfg.get('vel_dt_max', 0.5)   # ditto
        VEL_BOOTSTRAP = w_cfg.get('vel_bootstrap_missing', True)
        CDC_NUM_STEPS = w_cfg.get('cdc_num_steps', 10)  # NEW: L_cdc steps (step=10)

        sched = self.flow_scheduler
        sched._symmetric_trained = sched.symmetric

        best_r, best_state = -np.inf, None
        train_start_time = time.time()
        last_loss = 0.0

        def _safe_log(x):
            """Safe log for the outputs of log_center / target_l2; negative/0 -> 1e-12."""
            return torch.log(torch.clamp(x, min=1e-12))

        for epoch in range(n_epochs):
            # NEW: multi-point calibration
            if self._auto_curv and epoch in self._auto_curv_epochs \
               and epoch not in self._auto_curv_done:
                self._auto_calibrate_curv(X_dev, mask_b, device)
                self._auto_curv_done.add(epoch)

        
            shuffled = shuffle(*X_dev, *[flag[:, v] for v in range(V)])
            views_s, flags_s = shuffled[:V], shuffled[V:]

            epoch_vel_loss, epoch_n_batch = 0.0, 0
            epoch_s_max, epoch_over, epoch_cnt = 0.0, 0, 0

            for batch in next_batch_v(*views_s, *flags_s, batch_size=tr_cfg['batch_size']):
                batch_view, x_flags = batch[:V], batch[V:2 * V]
                if len(batch_view[0]) == 1:
                    continue
                index_both = torch.stack(x_flags, 0).sum(0) == V  # complete samples
                if int(index_both.sum()) < 2:
                    continue

                z_list = [getattr(self, f'autoencoder{i + 1}').encoder(
                    batch_view[i][index_both]) for i in range(V)]

                # ============ Reconstruction ============
                rec_loss = 0
                for i in range(V):
                    rec_loss = rec_loss + F.mse_loss(
                        getattr(self, f'autoencoder{i + 1}').decoder(z_list[i]),
                        batch_view[i][index_both])

                # ============ Flow  ============
                B = z_list[0].shape[0]
                dt = sched.dt
                if sched.symmetric:
                    perm = torch.randperm(V)
                    i_src, j_tgt = int(perm[0]), int(perm[1])
                else:
                    i_src, j_tgt = 0, 1
                src, tgt = z_list[i_src], z_list[j_tgt]
                path = sched.make_path(src, tgt)
                t_a = sched.sample_t(B, device)
                t_b = (t_a + dt).clamp(max=1.0)
                x_a, x_b = path(t_a), path(t_b)
                u_p = self.flow(x_a, t_a.squeeze(-1))
                flow_loss = sched.secant_residual(x_a, x_b, u_p, t_a, t_b)

                # ============ Cumulative Displacement Consistency (CDC) ============
                use_vel = (L_2 > 0) and (epoch >= VEL_WARMUP_EPOCH)
                if use_vel:
                    vel_loss = sched.cdc_consistency(
                        self.flow, path, B, device, CDC_NUM_STEPS)
                    if VEL_BOOTSTRAP:
                        def _bootstrap(z_obs):
                            if z_obs.shape[0] < 2:
                                return torch.tensor(0.0, device=device)
                            with torch.no_grad():
                                z_pseudo = sched.integrate(
                                    self.flow, sched._project(z_obs)) 
                                
                                pseudo_path = sched.make_path(z_obs, z_pseudo)
                                return sched.cdc_consistency(
                                    self.flow, pseudo_path, z_obs.shape[0],
                                    device, CDC_NUM_STEPS)

                        
                        for vi in range(V):
                            if sched.symmetric or vi == 0:
                                z_obs = getattr(self, f'autoencoder{vi + 1}').encoder(
                                    batch_view[vi][x_flags[vi] == 1])
                                vel_loss = vel_loss + _bootstrap(z_obs)
                else:
                    vel_loss = torch.tensor(0.0, device=device)

                h = self.AttentionLayer(*z_list)

                # ============  Cross-view Consistency ============
               
                y_ntxent = [self.align_proj(z) for z in z_list]
                consis_loss = 0
                for i in range(V):
                    j = (i + 1) % V
                    consis_loss = consis_loss + self.align_loss(
                        y_ntxent[i], y_ntxent[j])
                consis_loss = consis_loss / V

                rad_loss = 0
                for i in range(V):
                    j = (i + 1) % V
                    rad_loss = rad_loss + F.mse_loss(
                        z_list[i].norm(dim=-1), z_list[j].norm(dim=-1))
                rad_loss = rad_loss / V

                z_hat_tgt = sched.integrate(self.flow, z_list[i_src])   # z_tgt = G(z_src)
                z_hat_src = sched.integrate(self.flow, z_list[j_tgt])   # z_src = G(z_tgt)
                comp_loss = self.align_loss(
                    self.align_proj(z_hat_src), self.align_proj(z_hat_tgt))

                cross_loss = consis_loss + rad_loss * L_5 + comp_loss * L_6

                # ============ Entropy-weighted  loss ============
                y_list_ent = [self.clusterLayer(z)[0] for z in z_list]
                yh_ent = self.clusterLayer(h)[0]

                y_lgs = [_safe_log(log_center(y) + EPS) for y in y_list_ent]
                yh_lg = _safe_log(log_center(yh_ent) + EPS)
                ws = [self._entropy_weight(y) for y in y_list_ent] + \
                     [self._entropy_weight(yh_ent)]
                w_sum = sum(ws) + EPS
                log_y_star = sum((w / w_sum) * lg for w, lg in zip(ws, y_lgs + [yh_lg]))

              
                y_star = target_l2(torch.exp(torch.clamp(log_y_star, max=20.0)))
                entropy_loss = F.kl_div(
                    _safe_log(yh_ent), y_star.detach(), reduction='batchmean')

                # ============ Total loss ============
                loss = (rec_loss + flow_loss * L_1 + vel_loss * L_2
                        + cross_loss * L_3 + entropy_loss * L_4)

                if not torch.isfinite(loss):
                    print(f"[warn] ep{epoch}: non-finite loss "
                          f"(rec={float(rec_loss):.3e}, "
                          f"flow={float(flow_loss):.3e}, "
                          f"vel={float(vel_loss):.3e}, "
                          f"consis={float(consis_loss):.3e}, "
                          f"entropy={float(entropy_loss):.3e}, "
                          f"rad={float(rad_loss):.3e}, "
                          f"comp={float(comp_loss):.3e}) -- skip step")
                    optimizer.zero_grad()
                    continue

                optimizer.zero_grad()
                loss.backward()

                
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.parameters(), max_norm=1e9)  # detect only, no clipping
                if not torch.isfinite(grad_norm):
                    print(f"[warn] ep{epoch}: non-finite grad "
                          f"(||g||={float(grad_norm):.3e}) -- skip step")
                    optimizer.zero_grad()
                    continue

                optimizer.step()

                last_loss = loss.item()
                epoch_vel_loss += vel_loss.item()
                epoch_n_batch += 1

               
                with torch.no_grad():
                    s_b = torch.cat([z.norm(dim=-1) for z in z_list]) \
                        * sched.sqrt_c
                    epoch_s_max = max(epoch_s_max, s_b.max().item())
                    epoch_over += (s_b > 1.0 - sched.ball_eps).sum().item()
                    epoch_cnt += s_b.numel()

            if epoch_n_batch > 0:
                batch_losses = {
                    'rec': rec_loss,
                    'flow': flow_loss,
                    'vel': vel_loss,
                    'cluster': cross_loss,
                    'entropy': entropy_loss,
                    'rad': rad_loss,
                    'comp': comp_loss,
                    'total': loss,
                }
                for k in loss_hist:
                    loss_hist[k].append(batch_losses[k].item())
            else:
                for k in loss_hist:
                    loss_hist[k].append(0.0)

            
            is_calib = (epoch in self._auto_curv_done)
            if (epoch_n_batch > 0 and not sched.euclidean_mode
                    and ((epoch % 10 == 0 and epoch > 0) or is_calib)):
                print(f"[ball] ep{epoch}: max sqrt(c)*||z||={epoch_s_max:.3f}, "
                      f"out-of-ball={epoch_over / max(epoch_cnt, 1):.2%}, "
                      f"curv={sched.curv:.4f}")

            if (epoch % eval_every == 0) or ((epoch + 1) == n_epochs):
                avg_vel = epoch_vel_loss / max(epoch_n_batch, 1)

                
                with torch.no_grad():
                    Z = self.infer_features(X_dev, mask_dev, device)
                    if not np.isfinite(Z).all():
                        n_bad = int((~np.isfinite(Z)).sum())
                        print(f"[warn] ep{epoch}: non-finite Z "
                              f"({n_bad}/{Z.size} bad) -- skip validation")
                        val_pcc_list.append(-1.0)
                        continue

                    reg = make_pipeline(StandardScaler(),
                                        Ridge(alpha=self.cfg.reg_alpha))
                    complete = (mask_dev == 1).all(1).cpu().numpy()
                    fit_idx = tr_idx[complete[tr_idx]]
                    reg.fit(Z[fit_idx], Y[fit_idx])
                    pred_val = reg.predict(Z[val_idx])
                    r = float(np.nanmean(per_gene_pearson(pred_val, Y[val_idx])))
                    val_pcc_list.append(r)
                    if r > best_r:
                        best_r, best_state = r, copy.deepcopy(self.state_dict())

                    print(f"Epoch: {epoch}/{n_epochs} ==> loss = {last_loss:.4f}"
                          f" | vel = {avg_vel:.4e} | val PCC = {r:.4f}"
                          f" (best {best_r:.4f})")

        if best_state is not None:
            self.load_state_dict(best_state)

        train_total_time = time.time() - train_start_time
        print("\n" + "=" * 50)
        print(f"Training Finished! Total Epochs: {n_epochs}")
        print(f"Total Training Time: {train_total_time:.2f} s "
              f"({train_total_time / 60:.2f} min)")
        print(f"Best val PCC: {best_r:.4f}")
        print("=" * 50 + "\n")
        return train_total_time, best_r

    # ============ Inference ============
    @torch.no_grad()
    def infer_features(self, X_dev, mask_dev, device):
      
        was_train = self.training
        self.eval()
        for i in range(1, self.view_num + 1):
            getattr(self, f'autoencoder{i}').eval()
        self.flow.eval()

        mask_b = self._bool_mask(mask_dev)
        V, N = self.view_num, X_dev[0].shape[0]
        L = self._latent_dim
        H = torch.zeros(V, N, L, device=device)

        # Observed latents (projected, aligned with the training scale)
        for v in range(V):
            obs = mask_b[:, v]
            if int(obs.sum()) > 0:
                H[v][obs] = self.flow_scheduler._project(
                    getattr(self, f'autoencoder{v + 1}').encoder(
                        X_dev[v][obs.to(X_dev[v].device)]))

        # Recovery the missing views 
        for v in range(V):
            miss = ~mask_b[:, v]
            if int(miss.sum()) == 0:
                continue
            acc = torch.zeros(N, L, device=device)
            cnt = torch.zeros(N, device=device)
            for u in range(V):
                if u == v:
                    continue
                rows = miss & mask_b[:, u]
                if int(rows.sum()) == 0:
                    continue
                if self._supervised_pair(u, v):
                    z_pred = self.flow_scheduler.integrate(self.flow, H[u][rows])
                else:
                    self._warn_no_sym()
                    z_pred = H[u][rows].clone()  # cross-view copy fallback (original semantics)
                acc[rows] = acc[rows] + z_pred
                cnt[rows] = cnt[rows] + 1
            rows_any = miss & (cnt > 0)
            if int(rows_any.sum()) > 0:
                H[v][rows_any] = acc[rows_any] / cnt[rows_any].unsqueeze(1)

        fused = self.AttentionLayer(*[H[v] for v in range(V)])

        if was_train:
            self.train()
            for i in range(1, self.view_num + 1):
                getattr(self, f'autoencoder{i}').train()
            self.flow.train()
        return fused.cpu().numpy()  # (N, latent_dim)

    
    @torch.no_grad()
    def cluster_drift_curve(self, z0, z1, T=21):
        ts = torch.linspace(0, 1, T, device=z0.device)
        path = self.flow_scheduler.make_path(z0, z1)
        gammas = [path(tt.view(1, 1)) for tt in ts]
        qs = [self.clusterLayer(g)[0] for g in gammas]
        q = torch.stack(qs, dim=1)
        q0 = q[:, 0:1].clamp_min(1e-12)
        kl = (q.clamp_min(1e-12)
              * (q.clamp_min(1e-12) / q0).log()).sum(-1)
        return kl.mean(0).cpu()

    # ============ FLOPs / parameter  ============
    def count_flops_params(self, X_dev, mask, config, device):
        try:
            from thop import profile, clever_format
        except ImportError:
            print("warn: thop is not installed; skip the FLOPs profiling")
            return None

        mask_b = self._bool_mask(mask)
        V, N = self.view_num, X_dev[0].shape[0]
        total_flops = 0
        with torch.no_grad():
            z_list = []
            for v in range(V):
                x_v = X_dev[v]
                obs = mask_b[:, v].to(x_v.device)
                if obs.any():
                    flops, _ = profile(getattr(self, f'autoencoder{v + 1}'),
                                      inputs=(x_v[obs],))
                    total_flops += flops
                    z_list.append(getattr(self, f'autoencoder{v + 1}').encoder(x_v))
                else:
                    z_list.append(torch.zeros(N, self._latent_dim, device=device))

           
            flops_att, _ = profile(self.AttentionLayer, inputs=(z_list[0], z_list[1]))
            h = self.AttentionLayer(*z_list)
            flops_cluster, _ = profile(self.clusterLayer, inputs=(h,))
            t = torch.rand(N, device=device)
            flops_flow, _ = profile(self.flow, inputs=(z_list[0], t))
            flops_flow *= self.flow_scheduler.num_steps  # the imputation runs N forward steps

            mr = config['training'].get('missing_rate', 0.5)
            total_flops += flops_att + flops_cluster + flops_flow * V * mr
            total_flops = total_flops / N
            flops_str = clever_format([total_flops], "%.3f")
            print(f"Total FLOPs (per sample, V-view approximation): {flops_str}")
            return total_flops

    def measure_inference_time(self, X_dev, mask_dev, device, repeat=20):
        times = []
        with torch.no_grad():
            for _ in range(3):
                _ = self.infer_features(X_dev, mask_dev, device)
            for _ in range(repeat):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.time()
                _ = self.infer_features(X_dev, mask_dev, device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                times.append((time.time() - start) * 1000)
        avg_time, std_time = np.mean(times), np.std(times)
        print(f"Inference time: mean {avg_time:.3f} ms/call | std {std_time:.3f} ms")
        return avg_time
