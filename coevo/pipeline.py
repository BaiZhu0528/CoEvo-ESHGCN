"""Final paper protocol using the original model, mask and metric code.

Only paths and orchestration are generalized. The locked and new-run modes keep
validation-selected ratios fixed throughout evaluation; no test-set selection.
"""
from pathlib import Path
from types import SimpleNamespace
import csv
import hashlib
import importlib
import json
import sys

import numpy as np
import torch

from .checkpoint import ROOT, FrozenPair, seed_all
from .metrics import Metrics, save_csv, save_json

SEEDS = (42, 43, 44)
BS = 32
STEPS = 50
LR = 1e-5
FIELDS = ('MAE','H03','H06','H12','MAPE_fraction','RMSE','first_MAE','last_MAE')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def trusted_path(value):
    p = Path(value).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def archived_protocol(reference_dir):
    folder = Path(reference_dir).expanduser().resolve()
    for filename in ('protocol.json', 'val_summary.csv'):
        if not (folder / filename).is_file():
            raise FileNotFoundError(folder / filename)
    return json.loads((folder / 'protocol.json').read_text(encoding='utf-8-sig'))


def training_helpers():
    # The training implementation parses argv at import. Isolate it from the release CLI.
    old = sys.argv[:]
    try:
        sys.argv = old[:1]
        return importlib.import_module('coevo.train')
    finally:
        sys.argv = old


def assert_model_config(cfg, paper, model):
    dims = (paper['road_nodes'], paper['region_nodes'], 12, 32, 1, 'plateau')
    if (cfg.num_nodes, cfg.cluster_nodes, cfg.seq_length, cfg.batch_size,
        cfg.seed, cfg.scheduler) != dims or cfg.model != model:
        raise ValueError('Checkpoint has the wrong city/model/training configuration')
    if model == 'Distill_ESHGCN':
        if (cfg.horizon_lambda, cfg.beta) != (1, 10):
            raise ValueError('Expected joint checkpoint with horizon_lambda=1 and beta=10')
        if any(bool(getattr(cfg, name, False)) for name in
               ('ab_no_pruning','ab_no_kd','ab_no_ortho','ab_no_perturb','ab_no_macromicro')):
            raise ValueError('Expected full CoEvo, not an ablation checkpoint')


def assert_pair(pair, cfg, locked):
    assert_model_config(pair.cfg, cfg, 'Distill_ESHGCN')
    if locked and (pair.epoch != cfg['paper']['joint_best_epoch']
                   or abs(pair.ratio - cfg['paper']['student_weight']) > 1e-6):
        raise ValueError('Not the archived joint epoch/validation-selected Student ratio; use new-run only for a new experiment')


def load_hgcn(path, data_dir, cfg, device, locked):
    train = training_helpers()
    from engine import trainer7
    ck = train.torch_load_checkpoint(str(path), 'cpu')
    a = SimpleNamespace(**ck['config'])
    assert_model_config(a, cfg, 'H_GCN')
    if locked and int(ck['epoch']) != cfg['paper']['hgcn_best_epoch']:
        raise ValueError('Wrong locked HGCN checkpoint epoch')
    for field in ('adjdata', 'adjdatacluster', 'transmit'):
        setattr(a, field, str(data_dir / Path(getattr(a, field)).name))
    train.set_seed(a.seed)
    def tensor(z):
        return torch.as_tensor(z, dtype=torch.float32, device=device)
    def adj(f):
        return [tensor(z) for z in train.util.load_adj(f, a.adjtype)[2]]
    net = trainer7(a.in_dim, a.in_dim_cluster, a.seq_length, a.num_nodes,
                   a.cluster_nodes, a.nhid, a.dropout, a.learning_rate,
                   a.weight_decay, device, adj(a.adjdata), adj(a.adjdatacluster),
                   tensor(np.loadtxt(a.transmit, delimiter=',')), a.decay).model
    train.restore_model(net, ck['model'], device)
    return net.eval().requires_grad_(False)


def load_split(folder, split, config):
    with np.load(folder / (split + '.npz'), allow_pickle=False) as f:
        x = f['x']
        y = f['y'][..., 0].transpose(0, 2, 1)
    with np.load(folder / (split + '_cluster.npz'), allow_pickle=False) as f:
        c = f['x']
    n = len(x)
    nr, nc = config['road_nodes'], config['region_nodes']
    if n < BS * STEPS or x.shape != (n,12,nr,1) or y.shape != (n,nr,12) or c.shape != (n,12,nc,2):
        raise ValueError(f'{split}: wrong dimensions {x.shape}, {c.shape}, {y.shape}')
    required = config['paper'].get({'val': 'validation_windows', 'test': 'test_windows'}.get(split,''))
    if required is not None and n != required:
        raise ValueError(f'{split}: expected {required} windows, found {n}')
    if not all(np.isfinite(a).all() for a in (x,c,y)):
        raise FloatingPointError(f'Nonfinite input or target in {split}')
    return x,c,y


def batches(n):
    for start in range(0, n, BS):
        yield start, np.minimum(np.arange(start, start+BS), n-1)


def inputs(x, c, idx, device):
    return tuple(torch.as_tensor(a[idx], dtype=torch.float32, device=device).transpose(1,3) for a in (x,c))


def predict(net, inp):
    return net(*inp)[0].transpose(1,3).squeeze(1)


def finetune_one(pair, parent, device, output, seed, arrays, origin, city, parent_hash):
    """Faithful 'off' updates: 50×32 windows, training split only, teacher frozen.
    
    JiNan original also evaluates the frozen teacher and forms a zero KD term.
    XiAn original directly computes supervised task loss. Both branches retain
    this distinction as well as the original masks and eval-mode normalization.
    """
    seed_all(seed)
    s = pair.student
    s.load_state_dict(origin, strict=True)
    s.eval().requires_grad_(True)
    pair.teacher.eval().requires_grad_(False)
    optimizer = torch.optim.Adam(s.parameters(), lr=LR, weight_decay=pair.cfg.weight_decay)
    x,c,y = arrays
    ids = np.random.default_rng(seed).permutation(len(x))[:BS*STEPS]
    np.save(output / f'ids_{seed}.npy', ids)
    w = torch.linspace(1.,2.,12,device=device)
    for step, idx in enumerate(ids.reshape(STEPS,BS),1):
        target = torch.as_tensor(y[idx],dtype=torch.float32,device=device)
        inp = inputs(x,c,idx,device)
        optimizer.zero_grad(set_to_none=True)
        if city == 'jinan':
            with torch.no_grad():
                teacher = predict(pair.teacher,inp)
        pred = predict(s,inp)
        if pred.shape != target.shape or not torch.isfinite(target).all():
            raise ValueError('Bad training targets')
        weights = w * (target != 0)
        task = ((pred-target).abs()*weights).sum()/weights.sum().clamp_min(1.)
        loss = task
        if city == 'jinan':
            if teacher.shape != pred.shape:
                raise ValueError('Teacher shape mismatch')
            loss = task + ((pred-teacher).square()*torch.zeros_like(w)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            s.apply_masks()
        if step in (1,25,50):
            print('off',seed,'batch',step,'task',task.item(),flush=True)
    state = {k:v.detach().cpu().clone() for k,v in s.state_dict().items()}
    masks = {k:v.detach().cpu().clone() for k,v in s.mask.items()}
    for key, mask in masks.items():
        if torch.count_nonzero(state[key][mask == 0]).item():
            raise ValueError('Mask drift '+key)
    path = output / f'off{seed}_student.pt'
    torch.save(dict(state_dict=state, mask=masks, seed=seed, mode='off',
                    parent=str(parent), parent_sha256=parent_hash, student_ratio=pair.ratio), path)
    ck = torch.load(path,map_location='cpu',weights_only=True)
    for key, vals in [('state_dict',state),('mask',masks)]:
        if ck[key].keys()!=vals.keys() or any(not torch.equal(ck[key][k],v) for k,v in vals.items()):
            raise ValueError('Save verification failed')
    print('OFF_SAVED',seed,path,flush=True)


def load_student(path, seed, parent, parent_hash, ratio, data_dir, device, cfg, locked, original):
    ck = torch.load(path,map_location='cpu',weights_only=True)
    if (ck.get('mode'),int(ck.get('seed',-1))) != ('off',seed) or abs(float(ck['student_ratio'])-ratio)>1e-6:
        raise ValueError('Wrong off seed or fixed ratio: '+str(path))
    if 'parent_sha256' in ck:
        if ck['parent_sha256'] != parent_hash:
            raise ValueError('Wrong parent checkpoint hash')
    else:
        saved = str(ck.get('parent',''))
        if str(Path(saved).resolve()) != str(parent) and not (locked and saved == original['C']):
            raise ValueError('Legacy student checkpoint has a different parent path')
    pair = FrozenPair(parent,device,data_dir=data_dir)
    assert_pair(pair,cfg,locked)
    net = pair.student
    if ck['mask'].keys() != net.mask.keys():
        raise ValueError('Off mask keys differ from parent')
    for name,m in net.mask.items():
        if not torch.equal(m.cpu(),ck['mask'][name]) or torch.count_nonzero(ck['state_dict'][name][m.cpu()==0]).item():
            raise ValueError('Off mask mismatch: '+name)
    net.load_state_dict(ck['state_dict'],strict=True)
    return net.eval().requires_grad_(False)


def aggregate(rows):
    table = {r['mode']:r for r in rows}
    records=[]
    for role in ('student','fusion'):
        for metric in FIELDS:
            vals=np.array([table[f'off{s}_{role}'][metric] for s in SEEDS])
            records.append(dict(role=role,metric=metric,mean=float(vals.mean()),
                sample_sd=float(vals.std(ddof=1)),minus_A=float(vals.mean()-table['A'][metric]),
                minus_C=float(vals.mean()-table['C_'+role][metric]),
                wins_vs_A=int((vals<table['A'][metric]).sum())))
    return records


def evaluate_split(split, arrays, models, device, ratio, output):
    x,c,y=arrays
    n=len(x)
    names=['C']+['off'+str(s) for s in SEEDS]
    meters={k:Metrics(n) for k in ['A','C_teacher']+[name+'_'+r for name in names for r in ('student','fusion')]}
    with torch.no_grad():
        for i,idx in batches(n):
            inp=inputs(x,c,idx,device)
            truth=y[i:i+BS].astype('f')
            def record(name,p):
                meters[name].add(p[:len(truth)].cpu().numpy(),truth)
            record('A',predict(models['A'],inp))
            t=predict(models['teacher'],inp)
            record('C_teacher',t)
            for name in names:
                p=predict(models[name],inp)
                record(name+'_student',p)
                record(name+'_fusion',ratio*p+(1-ratio)*t)
            if i%3200==0 or i+BS>=n:
                print(split,min(n,i+BS),'/',n,flush=True)
    rows=[];details=[]
    for name,meter in meters.items():
        row,h=meter.result(name,int(name[3:5]) if name.startswith('off') else None)
        rows.append(row);details.extend(h)
    save_csv(output/(split+'_summary.csv'),rows)
    save_csv(output/(split+'_horizons.csv'),details)
    save_csv(output/(split+'_aggregate.csv'),aggregate(rows))
    return rows


def check_locked_validation(reference_dir, rows):
    # The reference is the exact archived locked validation output, not test
    # scores. Checking does not select a seed, epoch, or fusion coefficient.
    ref = Path(reference_dir).expanduser().resolve() / 'val_summary.csv'
    with ref.open(encoding='utf-8-sig',newline='') as f:
        expected={r['mode']:float(r['MAE']) for r in csv.DictReader(f)}
    for r in rows:
        np.testing.assert_allclose(r['MAE'],expected[r['mode']],atol=1e-5,rtol=0,
                                   err_msg='Locked validation mismatch: '+r['mode'])


def run(opt, cfg, data_dir):
    locked = opt.mode == 'locked'
    reference_dir = getattr(opt, 'reference_dir', None)
    original = {}
    if locked and opt.action == 'evaluate':
        if not reference_dir:
            raise ValueError('Locked evaluation requires the original private validation reference directory')
        original = archived_protocol(reference_dir)
    parent = trusted_path(opt.parent)
    parent_hash = sha256(parent)
    output = Path(opt.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    device=torch.device(opt.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use an appropriate CUDA environment or --device cpu.')
    pair=FrozenPair(parent,device,data_dir=data_dir)
    assert_pair(pair,cfg,locked)
    ratio=float(pair.ratio)
    output.mkdir(parents=True,exist_ok=False)
    protocol=dict(city=opt.city, mode=opt.mode, stage=opt.action, parent=str(parent),
                  parent_sha256=parent_hash, joint_epoch=pair.epoch, train_seed=1,
                  sample_seeds=list(SEEDS), student_ratio=ratio, teacher_ratio=1-ratio,
                  steps=STEPS, batch=BS, lr=LR, weight_decay=pair.cfg.weight_decay,
                  task='masked MAE linear horizon weights 1 to 2',
                  student_mode='eval with gradients', torch=str(torch.__version__),
                  device=str(device), gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None)
    if opt.action=='finetune':
        save_json(output/'protocol.json',protocol)
        arrays=load_split(data_dir,'train',cfg)
        origin={k:v.detach().cpu().clone() for k,v in pair.student.state_dict().items()}
        for seed in SEEDS:
            # JiNan historical pilot launched a fresh frozen pair per seed.
            if opt.city=='jinan':
                pair=FrozenPair(parent,device,data_dir=data_dir)
            finetune_one(pair,parent,device,output,seed,arrays,origin,opt.city,parent_hash)
        print('FINETUNE_OK',output,flush=True)
        return
    baseline_path=trusted_path(opt.baseline)
    baseline=load_hgcn(baseline_path,data_dir,cfg,device,locked)
    models={'A':baseline,'C':pair.student,'teacher':pair.teacher}
    students={seed:trusted_path(getattr(opt,f'student{seed}')) for seed in SEEDS}
    for seed,path in students.items():
        models[f'off{seed}']=load_student(path,seed,parent,parent_hash,ratio,data_dir,device,cfg,locked,original)
    protocol.update(baseline=str(baseline_path),baseline_sha256=sha256(baseline_path),
                    students={str(k):{'path':str(v),'sha256':sha256(v)} for k,v in students.items()},
                    selection='All three seeds evaluated; mean of metrics; fixed checkpoint ratio; no test selection')
    if locked:
        protocol['reference_dir'] = str(Path(reference_dir).expanduser().resolve())
        protocol['validation_reference_sha256'] = sha256(Path(reference_dir).expanduser().resolve() / 'val_summary.csv')
    save_json(output/'protocol.json',protocol)
    rows=evaluate_split('val',load_split(data_dir,'val',cfg),models,device,ratio,output)
    if locked:
        check_locked_validation(reference_dir,rows)
    print('VAL_OK',flush=True)
    evaluate_split('test',load_split(data_dir,'test',cfg),models,device,ratio,output)
    print('TEST_OK',output,flush=True)
