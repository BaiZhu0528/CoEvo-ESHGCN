"""Read a trusted CoEvo checkpoint, keep both ESHGCNs frozen, no trainer import."""
from pathlib import Path
from types import SimpleNamespace
import random
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(ROOT))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def restore(net, state, student):
    net.load_state_dict(state['state_dict'], strict=True)
    masks = state.get('mask')
    if student != bool(masks):
        raise ValueError('Expected a masked Student and an unmasked Teacher')
    net.mask = None
    if masks:
        params = dict(net.named_parameters())
        net.mask = {}
        for key, value in masks.items():
            p = params[key]
            mask = torch.as_tensor(value, dtype=p.dtype, device=p.device)
            if p.shape != mask.shape or not ((mask == 0) | (mask == 1)).all().item():
                raise ValueError('Invalid mask: ' + key)
            net.mask[key] = mask
        net.apply_masks()
    return net.eval().requires_grad_(False)


class FrozenPair:
    def __init__(self, path, device, data_dir=None):
        from model import ESHGCN
        import util
        ck = torch.load(str(path), map_location='cpu', weights_only=False)
        a = self.cfg = SimpleNamespace(**ck['config'])
        if data_dir is not None:
            # Only relocate the dataset files; never change the model/checkpoint configuration.
            folder = Path(data_dir).resolve()
            a.data = str(folder)
            for field in ('adjdata', 'adjdatacluster', 'transmit'):
                setattr(a, field, str(folder / Path(getattr(a, field)).name))
        self.ratio = float(ck['student_ratio'])
        self.val_mae, self.epoch = float(ck['val_mae']), int(ck['epoch'])
        if (a.model != 'Distill_ESHGCN' or a.seq_length != 12 or a.batch_size < 1
                or not 0 <= self.ratio <= 1 or not np.isfinite(self.val_mae)):
            raise ValueError('Need a 12-step Distill_ESHGCN checkpoint with a fixed ratio')
        self.device = device
        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)
        def adj(filename):
            return [tensor(x) for x in util.load_adj(filename, a.adjtype)[2]]
        kwargs = dict(device=device, num_nodes=a.num_nodes, cluster_nodes=a.cluster_nodes,
                      dropout=a.dropout, supports=adj(a.adjdata), supports_cluster=adj(a.adjdatacluster),
                      transmit=tensor(np.loadtxt(a.transmit, delimiter=',')), length=12,
                      in_dim=a.in_dim, in_dim_cluster=a.in_dim_cluster, out_dim=12,
                      residual_channels=a.nhid, dilation_channels=a.nhid, skip_channels=8*a.nhid,
                      end_channels=16*a.nhid, ab_no_ortho=a.ab_no_ortho,
                      ab_no_perturb=a.ab_no_perturb, ab_no_macromicro=a.ab_no_macromicro)
        seed_all(a.seed)
        self.student = ESHGCN(**kwargs).to(device)
        self.teacher = ESHGCN(**kwargs).to(device)
        restore(self.student, ck['model_a'], True)
        restore(self.teacher, ck['model_b'], False)

    @torch.no_grad()
    def predict(self, x, xc):
        # x and xc here are [B, C, N, 12]. Targets are never inputs.
        a = self.student(x, xc)[0].transpose(1, 3).squeeze(1)
        b = self.teacher(x, xc)[0].transpose(1, 3).squeeze(1)
        if a.shape != b.shape or a.shape != x[:, 0].shape:
            raise ValueError('Unexpected ESHGCN output')
        return self.ratio*a + (1-self.ratio)*b, a-b

    @torch.no_grad()
    def collect(self, split, batches=None, sample_seed=42):
        """Host cache [sample, road, field, time]. No on-disk stale cache."""
        start = time.monotonic()
        cfg = self.cfg
        if split not in ('train', 'val', 'test') or (split != 'train' and batches is not None):
            raise ValueError('Only training can be subsampled')
        with np.load(Path(cfg.data)/(split+'.npz'), allow_pickle=False) as data:
            x, y = data['x'], data['y']
        with np.load(Path(cfg.data)/(split+'_cluster.npz'), allow_pickle=False) as data:
            xc = data['x']
        n, bs = len(x), cfg.batch_size
        if (not n or x.shape != (n,12,cfg.num_nodes,cfg.in_dim)
                or xc.shape != (n,12,cfg.cluster_nodes,cfg.in_dim_cluster)
                or y.ndim != 4 or y.shape[:3] != x.shape[:3] or y.shape[3] < 1):
            raise ValueError(f'{split} arrays mismatch: {x.shape}, {xc.shape}, {y.shape}')
        ids = np.arange(n)
        if batches is not None:
            ids = np.random.default_rng(sample_seed).permutation(n)[:batches*bs]
        count = len(ids)
        cache = torch.empty(count,cfg.num_nodes,4,12,dtype=torch.float32,device='cpu')
        print(f'{split} samples={count}/{n}, cache={cache.numel()*4/2**20:.1f} MiB',flush=True)
        for i in range(0,count,bs):
            sel = ids[i:i+bs]
            end = i + len(sel)
            pad = np.pad(sel,(0,bs-len(sel)),mode='edge')
            def inputs(arr):
                return torch.as_tensor(arr[pad],device=self.device,dtype=torch.float32).transpose(1,3)
            node, cluster = inputs(x), inputs(xc)
            p, d = self.predict(node,cluster)
            block = torch.stack((node[:,0],p,d),dim=2)[:len(sel)].cpu()
            cache[i:end,:,:3] = block
            cache[i:end,:,3] = torch.as_tensor(y[sel,:,:,0].transpose(0,2,1),dtype=torch.float32)
            if not np.isfinite(cache[i:end].numpy()).all():
                raise FloatingPointError('Nonfinite inputs, predictions or labels: '+split)
            if end == count or (i//bs+1)%100 == 0:
                print(f'{split} {end}/{count} {time.monotonic()-start:.1f}s',flush=True)
        return cache, ids
