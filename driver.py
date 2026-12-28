# -*- coding: utf-8 -*-
"""

driver.py

"""
import os
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from data.config import DATASETS, make_cfg
from data.data import load_spa_data
from objectives.utils import get_mask, set_seed
from objectives.metrics import (per_gene_pearson, compute_metrics, log_metrics,
                                aggregate_stats, fmt_metrics, save_metrics_csv,
                                print_final_summary)
from visualization import (plot_scatter_pred_true, plot_hist, plot_top_genes,
                           plot_spatial_maps, plot_rvd_pcc, plot_training_curves,
                           plot_metric_comparison)
from hgsf import HGSF, loss_hist, val_pcc_list, LOSS_KEYS


device = 'cuda' if torch.cuda.is_available() else 'cpu'



def _fmt_mr(mr):
    """'0.5' -> '0.5', '0.25' -> '0.25', 1.0 -> '1' (compact tag for paths)."""
    return f"{float(mr):g}"


def _write_summary(out_dir, tag, per_run, mean):
    """One report file per scenario; complete and missing are never merged."""
    path = os.path.join(out_dir, f"summary_{tag}.json")
    with open(path, 'w') as f:
        json.dump(dict(scenario=tag, per_run=per_run, mean=mean), f, indent=2)
    print(f"[report] {tag} -> {path}")
    return path


# ============================================================
# workflow:main
# ============================================================
def main(cfg, test_time=1, scenarios=('complete', 'missing')):
    print("\n" + "#" * 96)
    print(f"# Dataset : {cfg.dataset_name} | slide_out: {cfg.slide_out}")
    print(f"# data_path : {cfg.data_path} | device: {device}")
    print(f"# CFG: { {k: v for k, v in vars(cfg).items()} }")
    print("#" * 96)

    
    want_complete = 'complete' in scenarios
    want_missing = 'missing' in scenarios

   
    run_missing = want_missing and cfg.missing_rate > 0
    if want_missing and not run_missing:
        print(f"[warn] scenario 'missing' requested but missing_rate="
              f"{cfg.missing_rate} <= 0 -- only 'complete' will be evaluated")
    if not (want_complete or run_missing):
        raise SystemExit("[error] no evaluation scenario left to run "
                         "(--eval_scenario needs 'complete', or 'missing' with "
                         "missing_rate > 0)")
    print(f"# scenarios : complete={want_complete} | missing={run_missing} "
          f"(training always uses missing_rate={cfg.missing_rate})")

    
    first_slide = str(cfg.slide_out).split(',')[0].strip()
    mr_dir = f"MR{_fmt_mr(cfg.missing_rate)}"
    out_dir = os.path.join(f"./{cfg.dataset_name}_HGSF_results", mr_dir, first_slide)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'metrics.csv')
    print(f"# results_dir : {out_dir}")

    # ---------- 1. Data + preprocessing ----------
    X_tr, Y_tr_log, gene_names, coords_tr, _ = load_spa_data(cfg, mode='train')
    X_te, Y_te_log, _, coords_te, sid_te = load_spa_data(cfg, mode='test')

    if cfg.zscore_y:
        mu, sd = Y_tr_log.mean(0), Y_tr_log.std(0) + 1e-8
    else:
        mu = np.zeros(Y_tr_log.shape[1], dtype='float32')
        sd = np.ones(Y_tr_log.shape[1], dtype='float32')
    Y_tr = ((Y_tr_log - mu) / sd).astype('float32')
    Y_te = ((Y_te_log - mu) / sd).astype('float32')

    view_num = len(X_tr)
    N_tr, N_te = Y_tr.shape[0], Y_te.shape[0]
    print(f"Number of views: {view_num} | genes: {len(gene_names)}")
    if len(gene_names) < 200:
        print(f"warn: gene count {len(gene_names)} < 200, PCC-200 degrades to the top "
              f"{len(gene_names)} highly expressed genes")
    np.savez(os.path.join(out_dir, 'test_y.npz'),
             Y_z=Y_te, Y_log=Y_te_log, mu=mu, sd=sd,
             gene_names=np.array(gene_names))

    stats_runs = {'complete': [], 'missing': []}
    train_times, params_list = [], []

    for data_seed in range(1, test_time + 1):
        start_runtime = time.time()
        set_seed(cfg.seed + data_seed)

      
        loss_hist.clear()
        loss_hist.update({k: [] for k in LOSS_KEYS})
        val_pcc_list.clear()
        run_sfx = f"_s{data_seed}" if test_time > 1 else ""

        
        mask_tr_np = get_mask(view_num, N_tr, cfg.missing_rate,
                             seed=cfg.seed + data_seed)
        mask_tr_f = mask_tr_np.astype('float32')
        X_tr_masked = [X_tr[i] * mask_tr_f[:, i:i + 1] for i in range(view_num)]
        X_dev = [torch.from_numpy(x).float().to(device) for x in X_tr_masked]
        mask_dev = torch.from_numpy(mask_tr_np).long().to(device)
        complete = mask_tr_np.sum(1) == view_num
        print(f"[run {data_seed}] complete samples: {complete.sum()}/{N_tr}")

        rng = np.random.RandomState(cfg.seed + data_seed)
        perm = rng.permutation(N_tr)
        n_val = max(int(N_tr * cfg.val_ratio), 2)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        fit_idx = tr_idx[complete[tr_idx]] if cfg.fit_on == 'complete' else tr_idx

        # ----------  Config ----------
        ae_cfg = dict(batchnorm=True)
        for i in range(view_num):
            ae_cfg[f'arch{i + 1}'] = [int(X_tr[i].shape[1]), cfg.hidden,
                                      cfg.hidden, cfg.latent_dim]
            ae_cfg[f'activations{i + 1}'] = 'relu'
        config = dict(
            dataset=cfg.dataset_name,
            view=view_num,
            Autoencoder=ae_cfg,
            flow=dict(num_steps=cfg.flow_num_steps,
                      beta_t=cfg.flow_beta_t,
                      eps=cfg.flow_eps,
                      symmetric=cfg.flow_symmetric,
                      curv=cfg.flow_curv,
                      ball_eps=cfg.flow_ball_eps,
                      auto_curv=cfg.flow_auto_curv,
                      auto_curv_target=cfg.flow_auto_curv_target,
                      auto_curv_epochs=cfg.flow_auto_curv_epochs),
            training=dict(n_clusters=cfg.n_clusters,
                          dim=cfg.latent_dim,
                          n_epochs=cfg.train_epochs,
                          eval_every=cfg.eval_freq,
                          batch_size=cfg.batch_size,
                          missing_rate=cfg.missing_rate,
                          loss_weights=dict(
                              vel_warmup_epoch=cfg.vel_warmup_epoch,
                              vel_dt_min=cfg.vel_dt_min,
                              vel_dt_max=cfg.vel_dt_max,
                              vel_bootstrap_missing=cfg.vel_bootstrap_missing,
                              cdc_num_steps=cfg.cdc_num_steps,  # NEW: L_cdc step=10
                          )),
        )

        # ---------- training ----------
        model = HGSF(config, cfg).to(device)
        params_M = sum(p.numel() for p in model.parameters()) / 1e6
        params_list.append(params_M)
        print(f"[run {data_seed}] model params: {params_M:.2f} M")

        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        train_time, best_r = model.train_poinc(
            config, X_dev, mask_dev, Y_tr, tr_idx, val_idx, optimizer, device)
        train_times.append(train_time)

        plot_training_curves(out_dir, loss_hist, val_pcc_list, run_sfx)

        if cfg.run_diagnostics:
            model.count_flops_params(X_dev, mask_dev, config, device)
            model.measure_inference_time(X_dev, mask_dev, device)

       
        Z_tr = model.infer_features(X_dev, mask_dev, device)
        reg = make_pipeline(StandardScaler(), Ridge(alpha=cfg.reg_alpha))
        reg.fit(Z_tr[fit_idx], Y_tr[fit_idx])
        print(f"fused embedding: train {Z_tr.shape}")

        def run_eval(X_views_np, mask_np, base_tag):
            tag = base_tag + run_sfx
            X_d = [torch.from_numpy(x).float().to(device) for x in X_views_np]
            m_d = torch.from_numpy(mask_np).long().to(device)
            Z = model.infer_features(X_d, m_d, device)

            pred_log = reg.predict(Z) * sd + mu
            stats, pcc_g, pcc_s, rvd = compute_metrics(pred_log, Y_te_log)
            log_metrics(stats, f"{cfg.dataset_name} {tag}")

            plot_scatter_pred_true(pred_log, Y_te_log, out_dir, tag)
            plot_hist(pcc_g, out_dir, tag, "per-gene PCC", 'steelblue', 'fig_pcc_hist')
            plot_hist(pcc_s, out_dir, tag, "per-spot PCC (SpotPCC)",
                      'darkorange', 'fig_spotpcc_hist')
            plot_hist(np.clip(rvd, 0, 5), out_dir, tag,
                      "per-gene RVD (clipped at 5)", 'mediumpurple',
                      'fig_rvd_hist', extra_mean=False)
            plot_rvd_pcc(rvd, pcc_g, out_dir, tag)
            plot_top_genes(pcc_g, gene_names, out_dir, tag, k=cfg.topk_bar)

            if 'complete' in base_tag:
                if len(set(sid_te)) > 1:
                    sel = (sid_te == first_slide)
                    print(f"spatial maps on the first test slide: {first_slide} "
                          f"({int(sel.sum())}/{N_te} spots)")
                    plot_spatial_maps(coords_te[sel], Y_te_log[sel], pred_log[sel],
                                      gene_names, pcc_g, out_dir, tag,
                                      topk=cfg.spatial_topk)
                else:
                    plot_spatial_maps(coords_te, Y_te_log, pred_log, gene_names,
                                      pcc_g, out_dir, tag, topk=cfg.spatial_topk)

            pd.DataFrame(dict(
                gene=gene_names,
                PCC=pcc_g,
                RVD=rvd,
                MSE=np.mean((pred_log - Y_te_log) ** 2, 0),
                MAE=np.mean(np.abs(pred_log - Y_te_log), 0)
            )).to_csv(f"{out_dir}/per_gene_metrics_{tag}.csv", index=False)

            np.save(f"{out_dir}/pred_{tag}.npy", pred_log)
            save_metrics_csv(csv_path,
                             dict(dataset=cfg.dataset_name, MR=cfg.missing_rate,
                                  seed=data_seed, eval=base_tag), stats)
            return stats

      
        if want_complete:
            mask_te_full = np.ones((N_te, view_num), dtype='int64')
            stats_runs['complete'].append(
                run_eval(X_te, mask_te_full, f"MR{_fmt_mr(cfg.missing_rate)}_complete"))

      
        if run_missing:
            mask_te = get_mask(view_num, N_te, cfg.missing_rate,
                               seed=cfg.seed + data_seed + 1000)
            mask_te_f = mask_te.astype('float32')
            X_te_masked = [X_te[i] * mask_te_f[:, i:i + 1] for i in range(view_num)]
            stats_runs['missing'].append(
                run_eval(X_te_masked, mask_te, f"MR{_fmt_mr(cfg.missing_rate)}_missing"))

        print(f"\n[run {data_seed}] Train: {train_time:.1f}s | "
              f"Total: {time.time() - start_runtime:.1f}s")

        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ----------  Aggregation----------
    agg_c = aggregate_stats(stats_runs['complete']) if stats_runs['complete'] else None
    agg_m = aggregate_stats(stats_runs['missing']) if stats_runs['missing'] else None

    n_runs = max(len(stats_runs['complete']), len(stats_runs['missing']), 1)
    print("\n" + "=" * 90)
    print(f"Dataset: {cfg.dataset_name} | missing rate: {cfg.missing_rate} | "
          f"runs: {n_runs} | avg params: "
          f"{np.mean(params_list):.2f}M | avg train time: {np.mean(train_times):.1f}s")

    rows = []
    for tag, agg, per_run in (('complete', agg_c, stats_runs['complete']),
                              ('missing', agg_m, stats_runs['missing'])):
        if agg is None:
            print(f"[{tag}] not evaluated -- skipped")
            continue
        print("-" * 90)
        print(f"[{tag}] -> {fmt_metrics(agg)}")
        rows.append(dict(dataset=cfg.dataset_name, MR=cfg.missing_rate,
                         eval=tag, **agg))
        _write_summary(out_dir, tag, per_run, agg)
    print("=" * 90 + "\n")

    comp_stats = {t: s for t, s in [('complete', agg_c), ('missing', agg_m)]
                 if s is not None}
    if len(comp_stats) >= 2:
        plot_metric_comparison(comp_stats, out_dir)
    else:
        print("[note] single scenario evaluated -- plot_metric_comparison skipped "
              "(nothing to compare against)")

    print(f"All plots and results saved to: {out_dir}")
    return rows


# ============================================================
# run
# ============================================================
def run_all(dataset_cfgs=None, test_time=1, scenarios=('complete', 'missing')):
    if dataset_cfgs is None:
        dataset_cfgs = DATASETS

    grand = []
    for item in dataset_cfgs:
        # accept both raw dicts (goes through make_cfg) and built cfg objects
        cfg = make_cfg(item) if isinstance(item, dict) else item
        grand += main(cfg, test_time=test_time, scenarios=scenarios)

    print_final_summary(grand)
    return grand
