# -*- coding: utf-8 -*-
"""

train.py 

"""
import argparse
import os


def _preparse_gpu():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--gpu', default=None)
    ns, _ = pre.parse_known_args()
    return ns.gpu


_cli_gpu = _preparse_gpu()
os.environ['CUDA_VISIBLE_DEVICES'] = '0' if _cli_gpu is None else str(_cli_gpu)


from data.config import CFG, DATASETS, make_cfg

if _cli_gpu is None:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(getattr(CFG, 'gpu', '0'))


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def _ds_name(ds):
    for k in ('name', 'dataset', 'dataset_name', 'ds'):
        if k in ds:
            return ds[k]
    return str(ds)


def _all_ds_names():
    return [_ds_name(ds) for ds in DATASETS]


def _pick_datasets(args):
    names = _all_ds_names()
    if args.all:
        return list(DATASETS)
    key = str(args.dataset).strip().lower()
    for ds, nm in zip(DATASETS, names):
        if str(nm).lower() == key:
            return [ds]
    raise SystemExit(f"[error] --dataset '{args.dataset}' is not in data.config.DATASETS; "
                     f"choose one of: {names}")




# ------------------------------------------------------------
# Argument
# ------------------------------------------------------------
def build_argparser():
    Dataname = _ds_name(DATASETS[0])
    parser = argparse.ArgumentParser(
        description="HGSF (V-view) -- single-dataset runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # ------------------------- run control -------------------------
    # GPU id, exported as CUDA_VISIBLE_DEVICES (must precede `import torch`)
    parser.add_argument('--gpu', type=str, default=str(getattr(CFG, 'gpu', '0')),
                        help='CUDA_VISIBLE_DEVICES')
    
    parser.add_argument('--dataset', type=str, default=Dataname,
                        help=f'dataset to run; one of {_all_ds_names()} '
                             '(keep the default: passing it manually desyncs '
                             'log/model filenames)')
   
    parser.add_argument('--all', action='store_true',
                        help='run all datasets (original behaviour); by default only '
                             'the one given by --dataset is run')
   
    parser.add_argument('--test_time', type=int, default=1,
                        help='number of repeated runs (>1 adds a _s{seed} suffix to '
                             'log/model filenames)')

    # ------------------------- data -------------------------
    
    parser.add_argument('--slide_out', type=str, default=None,
                        help='held-out slide(s), comma separated')
    # Path to dataset
    parser.add_argument('--data_path', type=str, default=None,
                        help='path to the .mat file')
    # Missing rates
    parser.add_argument('--missing_rate', type=float, nargs='+', default=None,
                        help='one or more missing rates, e.g. --missing_rate 0.1 0.3 0.5')

    parser.add_argument('--eval_scenario', choices=['complete', 'missing', 'both'],
                        default='both',
                        help="test scenarios to evaluate/report: 'complete', 'missing', "
                             "or 'both' (original behaviour)")
   
    parser.add_argument('--val_ratio', type=float, default=None,
                        help='validation ratio')

    
    parser.add_argument('--zscore_y', type=int, choices=[0, 1], default=None,
                        help='z-score the target genes (1/0)')

    parser.add_argument('--fit_on', type=str, choices=['complete', 'all'], default=None,
                        help='samples used to fit Ridge')
    # Random seed
    parser.add_argument('--seed', type=int, default=None,
                        help='random seed')

    # ------------------------- architecture -------------------------
    
    parser.add_argument('--hidden', type=int, default=None,
                        help='hidden width')
  
    parser.add_argument('--latent_dim', type=int, default=None,
                        help='latent dimension (also the dimension of the hyperbolic ball)')
    # Number of clusters for ClusterProject
    parser.add_argument('--n_clusters', type=int, default=None,
                        help='number of clusters')

    # ------------------------- flow -------------------------
    parser.add_argument('--flow_num_steps', type=int, default=None,
                        help='FlowNet integration steps')
    parser.add_argument('--flow_beta_t', type=float, default=None,
                        help='path interpolation beta_t')
    parser.add_argument('--flow_eps', type=float, default=None,
                        help='eps')
   
    parser.add_argument('--flow_symmetric', type=int, choices=[0, 1], default=None,
                        help='symmetric supervision (1/0)')
    parser.add_argument('--flow_curv', type=float, default=None,
                        help='curvature (auto_curv overrides it)')
    parser.add_argument('--flow_ball_eps', type=float, default=None,
                        help='ball boundary tolerance')
    
    parser.add_argument('--flow_auto_curv', type=int, choices=[0, 1], default=None,
                        help='automatic curvature calibration (1/0)')
    parser.add_argument('--flow_auto_curv_target', type=float, default=None,
                        help='target share for auto calibration')
    parser.add_argument('--flow_auto_curv_epochs', type=int, nargs='+', default=None,
                        help='epochs at which to recalibrate, e.g. 3 30')

    # ------------------------- training -------------------------
    # Batch size 
    parser.add_argument('--batch_size', type=int, default=None,
                        help='batch size (typically 256)')
    # Learning rate
    parser.add_argument("--learning_rate", type=float, default=None,
                        help='learning rate (typically 3e-4)')
   
    parser.add_argument("--epochs", type=int, default=None,
                        help='training epochs (maps to cfg.train_epochs)')
   
    parser.add_argument('--eval_freq', type=int, default=None,
                        help='validation frequency')
  
    parser.add_argument('--vel_warmup_epoch', type=int, default=None,
                        help='warm-up epochs for vel')
    parser.add_argument('--vel_dt_min', type=float, default=None,
                        help='(compat field, unused after CDC)')
    parser.add_argument('--vel_dt_max', type=float, default=None,
                        help='(compat field, unused after CDC)')
   
    parser.add_argument('--vel_bootstrap_missing', type=int, choices=[0, 1], default=None,
                        help='bootstrap observed latents (1/0)')

    parser.add_argument('--cdc_num_steps', type=int, default=None,
                        help='L_cdc steps')
   
    parser.add_argument('--reg_alpha', type=float, default=None,
                        help='Ridge regularization')

   
    parser.add_argument('--ablation', type=int, default=None,
                        help='index into lamda_List (flagwithAblation)')
   
    parser.add_argument('--lamda', type=float, nargs='+', default=None,
                        help='six loss weights L1 L2 L3 L4 L5 L6')

    # ------------------------- diagnostics & figures -------------------------
    # 1 = FLOPs / inference-time profiling
    parser.add_argument('--run_diagnostics', type=int, choices=[0, 1], default=None,
                        help='run FLOPs/timing diagnostics (1/0)')
    parser.add_argument('--topk_bar', type=int, default=None,
                        help='number of top genes in the bar plot')
    parser.add_argument('--spatial_topk', type=int, default=None,
                        help='number of spatial maps')

    return parser


# ------------------------------------------------------------
# Build the cfg
# ------------------------------------------------------------
def build_cfg(ds, args, mr=None):
    cfg = make_cfg(ds)

    # --- dataset level ---
    if args.slide_out is not None:
        cfg.slide_out = args.slide_out
    if args.data_path is not None:
        cfg.data_path = args.data_path

    # --- missing rate ---
    if mr is not None:
        cfg.missing_rate = float(mr)
    elif args.missing_rate is not None:
        cfg.missing_rate = float(args.missing_rate[0])

    if args.zscore_y is not None:
        cfg.zscore_y = bool(args.zscore_y)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.val_ratio is not None:
        cfg.val_ratio = args.val_ratio
    if args.fit_on is not None:
        cfg.fit_on = args.fit_on

    # --- architecture ---
    if args.hidden is not None:
        cfg.hidden = args.hidden
    if args.latent_dim is not None:
        cfg.latent_dim = args.latent_dim
    if args.n_clusters is not None:
        cfg.n_clusters = args.n_clusters

    # --- flow ---
    if args.flow_num_steps is not None:
        cfg.flow_num_steps = args.flow_num_steps
    if args.flow_beta_t is not None:
        cfg.flow_beta_t = args.flow_beta_t
    if args.flow_eps is not None:
        cfg.flow_eps = args.flow_eps
    if args.flow_symmetric is not None:
        cfg.flow_symmetric = bool(args.flow_symmetric)
    if args.flow_curv is not None:
        cfg.flow_curv = args.flow_curv
    if args.flow_ball_eps is not None:
        cfg.flow_ball_eps = args.flow_ball_eps
    if args.flow_auto_curv is not None:
        cfg.flow_auto_curv = bool(args.flow_auto_curv)
    if args.flow_auto_curv_target is not None:
        cfg.flow_auto_curv_target = args.flow_auto_curv_target
    if args.flow_auto_curv_epochs is not None:
        cfg.flow_auto_curv_epochs = list(args.flow_auto_curv_epochs)

    # --- parameters ---
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.learning_rate is not None:
        cfg.lr = args.learning_rate
    if args.epochs is not None:
        cfg.train_epochs = args.epochs
    if args.eval_freq is not None:
        cfg.eval_freq = args.eval_freq
    if args.vel_warmup_epoch is not None:
        cfg.vel_warmup_epoch = args.vel_warmup_epoch
    if args.vel_dt_min is not None:
        cfg.vel_dt_min = args.vel_dt_min
    if args.vel_dt_max is not None:
        cfg.vel_dt_max = args.vel_dt_max
    if args.vel_bootstrap_missing is not None:
        cfg.vel_bootstrap_missing = bool(args.vel_bootstrap_missing)
    if args.cdc_num_steps is not None:
        cfg.cdc_num_steps = args.cdc_num_steps
    if args.reg_alpha is not None:
        cfg.reg_alpha = args.reg_alpha

    # --- loss weights ---
    if args.ablation is not None:
        cfg.flagwithAblation = args.ablation
    if args.lamda is not None:
        if len(args.lamda) != 6:
            raise SystemExit("--lamda expects 6 values: L1 L2 L3 L4 L5 L6")
        try:
            cfg.lamda_List[cfg.flagwithAblation] = list(args.lamda)
        except (IndexError, TypeError) as e:
            raise SystemExit(f"--lamda override failed (unexpected lamda_List layout): {e}")

    if args.run_diagnostics is not None:
        cfg.run_diagnostics = bool(args.run_diagnostics)
    if args.topk_bar is not None:
        cfg.topk_bar = args.topk_bar
    if args.spatial_topk is not None:
        cfg.spatial_topk = args.spatial_topk

    return cfg


# ------------------------------------------------------------
# Entry point
# ------------------------------------------------------------
def main_cli():
    args = build_argparser().parse_args()

    import warnings
    warnings.filterwarnings("ignore")

    try:
        import setproctitle
        setproctitle.setproctitle("python")  
    except ImportError:
        pass

    from driver import run_all

    mrs = args.missing_rate if args.missing_rate is not None else [None]
    cfgs = [build_cfg(ds, args, mr) for ds in _pick_datasets(args) for mr in mrs]

    scenarios = ('complete', 'missing') if args.eval_scenario == 'both' \
        else (args.eval_scenario,)

    print(f"[cli] gpu={os.environ['CUDA_VISIBLE_DEVICES']} | "
          f"datasets={[c.dataset_name for c in cfgs]} | "
          f"missing_rates={[c.missing_rate for c in cfgs]} | "
          f"scenarios={scenarios} | test_time={args.test_time}")

    run_all(cfgs, test_time=args.test_time, scenarios=scenarios)


if __name__ == '__main__':
    main_cli()
