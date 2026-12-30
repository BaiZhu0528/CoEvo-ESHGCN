"""Public, path-independent entry point for the two-city paper workflow."""
from pathlib import Path
import argparse
import json
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def config(city, data_dir=None):
    cfg = json.loads((ROOT / 'configs' / f'{city}.json').read_text(encoding='utf-8'))
    folder = Path(data_dir).expanduser().resolve() if data_dir else ROOT / 'data' / cfg['dataset']
    return cfg, folder

def training_command(opt):
    cfg, folder = config(opt.city, opt.data_dir)
    args = dict(cfg['training'])
    args.update(device=opt.device, data=str(folder), adjdata=str(folder / 'adj_mat.pkl'),
                adjdatacluster=str(folder / 'adj_mat_cluster.pkl'),
                transmit=str(folder / 'transmit.csv'), num_nodes=cfg['road_nodes'],
                cluster_nodes=cfg['region_nodes'], model=opt.model)
    if opt.model != 'Distill_ESHGCN':
        args['horizon_lambda'] = 0
    if opt.save:
        args['save'] = str(Path(opt.save).expanduser().resolve())
    cmd = [sys.executable, '-u', str(ROOT / 'coevo' / 'train.py')]
    for key, value in args.items():
        cmd.extend((f'--{key}', str(value)))
    return cmd + ['--val_only']

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('self-check', help='CPU training and metric checks; no datasets/checkpoints needed')
    train = sub.add_parser('train', help='Train on train; select on validation; never score test here')
    final_parsers = {}
    for name in ('finetune', 'evaluate'):
        final_parsers[name] = sub.add_parser(name)
    for p in (train, *final_parsers.values()):
        p.add_argument('--city', required=True, choices=('jinan', 'xian'))
        p.add_argument('--data-dir', help='Authorized data folder for that city')
        p.add_argument('--device', default='cuda:0')
    train.add_argument('--model', choices=('H_GCN', 'Distill_ESHGCN', 'ESHGCN'), default='Distill_ESHGCN')
    train.add_argument('--save', help='New run directory; never overwritten')
    train.add_argument('--dry-run', action='store_true')
    for p in final_parsers.values():
        p.add_argument('--parent', required=True, help='Trusted joint checkpoint (C)')
        p.add_argument('--output', required=True, help='New output directory')
        p.add_argument('--mode', choices=('locked', 'new-run'), default='new-run',
                       help='new-run uses the validation-selected ratio; locked verifies the original checkpoints')
    ev = final_parsers['evaluate']
    ev.add_argument('--reference-dir', help='For locked evaluation: private folder containing protocol.json and val_summary.csv')
    ev.add_argument('--baseline', required=True, help='Trusted HGCN plateau checkpoint (A)')
    ev.add_argument('--student42', required=True)
    ev.add_argument('--student43', required=True)
    ev.add_argument('--student44', required=True)
    opt = parser.parse_args(argv)
    if opt.action == 'self-check':
        subprocess.run([sys.executable, 'coevo/train.py', '--device', 'cpu', '--self_check'], cwd=ROOT, check=True)
        from coevo.metrics import self_check
        self_check()
        return 0
    if opt.action == 'train':
        cmd = training_command(opt)
        if opt.dry_run:
            print(shlex.join(cmd))
            return 0
        for file in ('adj_mat.pkl', 'adj_mat_cluster.pkl', 'transmit.csv', 'train.npz', 'val.npz',
                     'test.npz', 'train_cluster.npz', 'val_cluster.npz', 'test_cluster.npz'):
            if not (config(opt.city, opt.data_dir)[1] / file).is_file():
                raise FileNotFoundError(config(opt.city, opt.data_dir)[1] / file)
        subprocess.run(cmd, cwd=ROOT, check=True)
        return 0
    if opt.action == 'evaluate' and opt.mode == 'locked' and not opt.reference_dir:
        parser.error('locked evaluation requires --reference-dir with the private original validation reference')
    if opt.action == 'evaluate' and opt.mode == 'new-run' and opt.reference_dir:
        parser.error('--reference-dir is only for locked evaluation')
    from coevo.pipeline import run
    cfg, folder = config(opt.city, opt.data_dir)
    run(opt, cfg, folder)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
