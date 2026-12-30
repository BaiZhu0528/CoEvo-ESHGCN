import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import sys
import copy  # 添加此导入用于deepcopy
from torch.cuda.amp import autocast
import numpy as np
from torch.nn import BatchNorm2d, Conv1d, Conv2d, ModuleList, Parameter, LayerNorm, InstanceNorm2d

from utils import ST_BLOCK_0  # ASTGCN
from utils import ST_BLOCK_1  # DGCN_Mask/DGCN_Res
from utils import ST_BLOCK_2_r  # DGCN_recent

from utils import ST_BLOCK_4  # Gated-STGCN
from utils import ST_BLOCK_5  # GRCN
from utils import ST_BLOCK_6  # OTSGGCN
from utils import multi_gcn  # gwnet
from utils import GCNPool, Transmit, gate
from utils import STEmbedding, STAttentionBlock, WaveNetBlock, MinimalMambaLayer, TimeMixerBlock, SeriesDecomp
from utils import GCNPool_dynamic
from utils import GCNPool_h
from utils import T_cheby_conv_ds_1
from utils import dynamic_adj
from utils import SATT_h_gcn
from sparse_activations import Sparsemax

"""
the parameters:
x-> [batch_num,in_channels,num_nodes,tem_size],
"""


class STG_Mamba(nn.Module):
    '''
    Spatio-Temporal Graph Mamba (加强版)
    增加了自适应图嵌入和更稳定的残差连接，使其公平适配复杂的路网拓扑。
    '''

    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(STG_Mamba, self).__init__()

        self.num_nodes = num_nodes
        self.seq_len = length
        self.hidden_dim = residual_channels
        self.device = device

        # 输入映射
        self.input_proj = nn.Linear(in_dim, self.hidden_dim)

        # ST-Mamba Blocks
        self.mamba_layers = nn.ModuleList([
            MinimalMambaLayer(d_model=self.hidden_dim) for _ in range(2)
        ])

        self.supports = supports
        self.gcn_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        # [新增] 自适应图嵌入，增强空间表达能力
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10).to(device), requires_grad=True)
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes).to(device), requires_grad=True)

        self.norm = nn.LayerNorm(self.hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # 输出层
        self.out_proj = nn.Linear(self.hidden_dim, out_dim)

    def forward(self, input):
        # input: [B, C, N, T]
        B, C, N, T = input.shape

        x = input.permute(0, 2, 3, 1)
        x = self.input_proj(x)  # [B, N, T, H]

        # [新增] 计算自适应邻接矩阵
        adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)

        x_tm = x.view(B * N, T, self.hidden_dim)

        for i, layer in enumerate(self.mamba_layers):
            # --- Temporal: Mamba ---
            x_res = x_tm
            x_tm = layer(x_tm)
            x_tm = self.dropout(x_tm) + x_res

            # --- Spatial: Adaptive GCN ---
            x_sp = x_tm.view(B, N, T, self.hidden_dim)

            # 使用自适应图进行空间信息聚合
            x_sp = torch.einsum('nn, bnth->bnth', adp, x_sp)
            x_sp = self.gcn_proj(x_sp)
            x_sp = F.relu(x_sp)

            # 残差连接与归一化
            x_tm = self.norm(x_tm + x_sp.view(B * N, T, self.hidden_dim))

        out = x_tm[:, -1, :]  # 取最后一步 [B*N, H]
        out = self.out_proj(out)  # [B*N, 12]
        out = out.view(B, N, 12).permute(0, 2, 1).unsqueeze(-1)  # [B, 12, N, 1]

        return out, None, None


class TimeMixer(nn.Module):
    '''
    TimeMixer (Graph-Adapted)
    在多尺度时序混合前，显式注入了空间拓扑感知，使其能公平应对时空图任务。
    '''

    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(TimeMixer, self).__init__()

        self.seq_len = length
        self.pred_len = out_dim
        self.d_model = residual_channels
        self.supports = supports

        # [新增] 空间特征提取器 (Spatial Extractor)
        self.spatial_proj = nn.Conv2d(in_dim, self.d_model, kernel_size=(1, 1))
        self.gcn_weight = nn.Parameter(torch.FloatTensor(self.d_model, self.d_model))
        nn.init.xavier_normal_(self.gcn_weight)

        # 多尺度下采样
        self.downsample = nn.AvgPool1d(kernel_size=2, stride=2)

        # TimeMixer Blocks
        self.layer_0 = TimeMixerBlock(length, self.d_model, dropout)
        self.layer_1 = TimeMixerBlock(length // 2, self.d_model, dropout)

        self.projection = nn.Linear(self.d_model, self.pred_len)

    def forward(self, input):
        # input: [B, C, N, T]
        B, C, N, T = input.shape

        # --- [新增] 空间融合阶段 (Spatial Fusion) ---
        x_sp = self.spatial_proj(input)  # [B, d_model, N, T]

        if self.supports is not None:
            adj = self.supports[0]  # [N, N]
            # 沿着节点维度进行图卷积操作
            x_gcn = torch.einsum('nn, bdnt->bdnt', adj, x_sp)
            x_gcn = torch.einsum('bdnt, dc->bcnt', x_gcn, self.gcn_weight)
            x_enc = F.relu(x_gcn + x_sp)  # 残差连接
        else:
            x_enc = F.relu(x_sp)

        # 转换为 TimeMixer 需要的序列格式 [B*N, T, d_model]
        x_enc = x_enc.permute(0, 2, 3, 1).contiguous().view(B * N, T, self.d_model)

        # --- 多尺度时序处理 (Temporal Mixing) ---
        # Scale 0
        out_0 = self.layer_0(x_enc)
        pred_0 = self.projection(out_0)[:, -1, :]  # [B*N, pred_len]

        # Scale 1
        x_enc_1 = self.downsample(x_enc.permute(0, 2, 1)).permute(0, 2, 1)  # [B*N, T/2, D]
        out_1 = self.layer_1(x_enc_1)
        pred_1 = self.projection(out_1)[:, -1, :]

        # 聚合预测结果
        final_pred = pred_0 + pred_1

        # 重塑回标准输出格式 [B, 12, N, 1]
        final_pred = final_pred.view(B, N, self.pred_len).permute(0, 2, 1).unsqueeze(-1)

        return final_pred, None, None

class GMAN(nn.Module):
    '''
    Graph Multi-Attention Network (GMAN)
    已简化以适应当前的输入/输出接口: [B, C, N, T]
    '''

    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=64, dilation_channels=64,
                 skip_channels=64, end_channels=128, kernel_size=2, K=3, Kt=3):
        super(GMAN, self).__init__()

        self.num_nodes = num_nodes
        self.time_steps = length

        # 输入投影
        self.fc_in = nn.Conv2d(in_dim, residual_channels, kernel_size=(1, 1))

        # 时空嵌入
        self.st_embedding = STEmbedding(residual_channels, BatchNorm2d, num_nodes, length)

        # ST 注意力块 (堆叠3层作为示例)
        self.blocks = nn.ModuleList()
        for _ in range(3):
            self.blocks.append(STAttentionBlock(K=8, d=residual_channels, bn_decay=0.1))

        # 输出投影
        self.fc_out1 = nn.Conv2d(residual_channels, residual_channels, kernel_size=(1, 1))
        self.fc_out2 = nn.Conv2d(residual_channels, out_dim, kernel_size=(1, 1))

    def forward(self, input):
        # Input: [B, C, N, T]
        x = self.fc_in(input)
        x = self.st_embedding(x)

        for block in self.blocks:
            x = block(x)

        x = F.relu(self.fc_out1(x))
        x = self.fc_out2(x)  # [B, 12, N, 12]

        # 调整输出维度以匹配标准格式 [B, 12, N, 1]
        # 我们取时间序列维度的最后一步，通道数即为预测步长
        x = x[..., -1:]

        return x, None, None


class WaveNet(nn.Module):
    '''
    标准 WaveNet (空洞 TCN)，不包含图卷积部分
    '''

    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, blocks=4, layers=2):
        super(WaveNet, self).__init__()

        self.start_conv = nn.Conv2d(in_channels=in_dim, out_channels=residual_channels, kernel_size=(1, 1))

        self.blocks = nn.ModuleList()
        self.skip_convs = nn.ModuleList()

        receptive_field = 1
        for b in range(blocks):
            new_dilation = 1
            for i in range(layers):
                self.blocks.append(WaveNetBlock(residual_channels, dilation_channels, new_dilation, kernel_size))
                self.skip_convs.append(nn.Conv2d(residual_channels, skip_channels, kernel_size=(1, 1)))
                new_dilation *= 2
                receptive_field += new_dilation

        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1))
        self.end_conv_2 = nn.Conv2d(end_channels, out_dim, kernel_size=(1, 1))
        self.bn = BatchNorm2d(in_dim, affine=False)
        self.receptive_field = receptive_field

    def forward(self, input):
        x = self.bn(input)

        # 如果序列长度小于感受野，进行填充
        if x.size(3) < self.receptive_field:
            x = nn.functional.pad(x, (self.receptive_field - x.size(3), 0, 0, 0))

        x = self.start_conv(x)
        skip = 0

        for i, block in enumerate(self.blocks):
            x, s = block(x)
            s = self.skip_convs[i](s)

            # 对齐 Skip 连接的维度
            try:
                skip = skip[:, :, :, -s.size(3):]
            except:
                skip = 0
            skip = s + skip

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)  # [B, 12, N, 1]

        return x, None, None


class STGAN_Generator(nn.Module):
    '''
    ST-GAN 的生成器: 使用轻量级的 GCN-GRU 结构
    '''

    def __init__(self, device, num_nodes, in_dim, out_dim, hidden_dim, supports):
        super(STGAN_Generator, self).__init__()
        self.conv1 = nn.Conv2d(in_dim, hidden_dim, kernel_size=(1, 1))
        # 简单的 RNN 结构
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.out_conv = nn.Conv2d(hidden_dim, out_dim, kernel_size=(1, 1))
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim

    def forward(self, input):
        # input: [B, C, N, T]
        B, C, N, T = input.shape
        x = self.conv1(input)  # [B, H, N, T]
        x = x.permute(0, 2, 3, 1).reshape(B * N, T, self.hidden_dim)  # [B*N, T, H]

        out, _ = self.gru(x)
        out = out[:, -1, :].view(B, N, self.hidden_dim).permute(0, 2, 1).unsqueeze(-1)

        x = self.out_conv(out)  # [B, 12, N, 1]
        return x, None, None


class STGAN_Discriminator(nn.Module):
    '''
    ST-GAN 的判别器
    '''

    def __init__(self, num_nodes, out_dim):
        super(STGAN_Discriminator, self).__init__()
        # 输入是真实的 [B, 12, N, 1] 或生成的 Fake [B, 12, N, 1]
        self.conv1 = nn.Conv2d(out_dim, 32, kernel_size=(1, 1))
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(1, 1))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        x = F.leaky_relu(self.conv1(x), 0.2)
        x = F.leaky_relu(self.conv2(x), 0.2)
        x = self.pool(x).view(x.size(0), -1)
        validity = torch.sigmoid(self.fc(x))
        return validity

class ASTGCN_Recent(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(ASTGCN_Recent, self).__init__()
        self.block1 = ST_BLOCK_0(in_dim, dilation_channels, num_nodes, length, K, Kt)
        self.block2 = ST_BLOCK_0(dilation_channels, dilation_channels, num_nodes, length, K, Kt)
        self.final_conv = Conv2d(length, 12, kernel_size=(1, dilation_channels), padding=(0, 0),
                                 stride=(1, 1), bias=True)
        self.supports = supports
        self.bn = BatchNorm2d(in_dim, affine=False)

    def forward(self, input):
        x = self.bn(input)
        adj = self.supports[0]
        x, _, _ = self.block1(x, adj)
        x, d_adj, t_adj = self.block2(x, adj)
        x = x.permute(0, 3, 2, 1)
        x = self.final_conv(x)  # b,12,n,1
        return x, d_adj, t_adj


class DGCN_recent(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(DGCN_recent, self).__init__()
        tem_size = length
        self.block1 = ST_BLOCK_2_r(in_dim, dilation_channels, num_nodes, length, K, Kt)
        self.block2 = ST_BLOCK_2_r(dilation_channels, dilation_channels, num_nodes, length, K, Kt)

        self.conv1 = Conv2d(dilation_channels, 1, kernel_size=(1, 1), padding=(0, 0),
                            stride=(1, 1), bias=True)

        self.supports = supports
        self.h = Parameter(torch.zeros(num_nodes, num_nodes), requires_grad=True)
        nn.init.uniform_(self.h, a=0, b=0.0001)

    def forward(self, input):
        x = input

        A = self.h + self.supports[0]
        d = 1 / (torch.sum(A, -1) + 0.0001)
        D = torch.diag_embed(d)
        A = torch.matmul(D, A)
        A1 = F.dropout(A, 0.5, self.training)

        x, _, _ = self.block1(x, A1)
        x, d_adj, t_adj = self.block2(x, A1)

        x = self.conv1(x).permute(0, 3, 2, 1).contiguous()  # b,c,n,l
        return x, d_adj, A


class LSTM(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(in_dim, dilation_channels, batch_first=True)  # b*n,l,c
        self.c_out = dilation_channels
        tem_size = length
        self.tem_size = tem_size

        self.conv1 = Conv2d(dilation_channels, 12, kernel_size=(1, tem_size), padding=(0, 0),
                            stride=(1, 1), bias=True)

    def forward(self, input):
        x = input
        shape = x.shape
        h = Variable(torch.zeros((1, shape[0] * shape[2], self.c_out))).cuda()
        c = Variable(torch.zeros((1, shape[0] * shape[2], self.c_out))).cuda()
        hidden = (h, c)

        x = x.permute(0, 2, 3, 1).contiguous().view(shape[0] * shape[2], shape[3], shape[1])
        x, hidden = self.lstm(x, hidden)
        x = x.view(shape[0], shape[2], shape[3], self.c_out).permute(0, 3, 1, 2).contiguous()
        x = self.conv1(x)  # b,c,n,l
        return x, hidden[0], hidden[0]


class GRU(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(GRU, self).__init__()
        self.gru = nn.GRU(in_dim, dilation_channels, batch_first=True)  # b*n,l,c
        self.c_out = dilation_channels
        tem_size = length
        self.tem_size = tem_size

        self.conv1 = Conv2d(dilation_channels, 12, kernel_size=(1, tem_size),
                            stride=(1, 1), bias=True)

    def forward(self, input):
        x = input
        shape = x.shape
        h = Variable(torch.zeros((1, shape[0] * shape[2], self.c_out))).cuda()
        hidden = h

        x = x.permute(0, 2, 3, 1).contiguous().view(shape[0] * shape[2], shape[3], shape[1])
        x, hidden = self.gru(x, hidden)
        x = x.view(shape[0], shape[2], shape[3], self.c_out).permute(0, 3, 1, 2).contiguous()
        x = self.conv1(x)  # b,c,n,l
        return x, hidden[0], hidden[0]


class Gated_STGCN(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(Gated_STGCN, self).__init__()
        tem_size = length
        self.block1 = ST_BLOCK_4(in_dim, dilation_channels, num_nodes, tem_size, K, Kt)
        self.block2 = ST_BLOCK_4(dilation_channels, dilation_channels, num_nodes, tem_size, K, Kt)
        self.block3 = ST_BLOCK_4(dilation_channels, dilation_channels, num_nodes, tem_size, K, Kt)

        self.conv1 = Conv2d(dilation_channels, 12, kernel_size=(1, tem_size), padding=(0, 0),
                            stride=(1, 1), bias=True)
        self.supports = supports
        self.bn = BatchNorm2d(in_dim, affine=False)

    def forward(self, input):
        x = self.bn(input)
        adj = self.supports[0]

        x = self.block1(x, adj)
        x = self.block2(x, adj)
        x = self.block3(x, adj)
        x = self.conv1(x)  # b,12,n,1
        return x, adj, adj


class GRCN(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(GRCN, self).__init__()

        self.block1 = ST_BLOCK_5(in_dim, dilation_channels, num_nodes, length, K, Kt)
        self.block2 = ST_BLOCK_5(dilation_channels, dilation_channels, num_nodes, length, K, Kt)

        self.tem_size = length

        self.conv1 = Conv2d(dilation_channels, out_dim, kernel_size=(1, length),
                            stride=(1, 1), bias=True)
        self.supports = supports
        self.bn = BatchNorm2d(in_dim, affine=False)

    def forward(self, input):
        x = self.bn(input)

        adj = self.supports[0]
        x = self.block1(x, adj)
        x = self.block2(x, adj)
        x = self.conv1(x)
        return x, adj, adj


class OGCRNN(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(OGCRNN, self).__init__()

        self.block1 = ST_BLOCK_5(in_dim, dilation_channels, num_nodes, length, K, Kt)

        self.tem_size = length

        self.conv1 = Conv2d(dilation_channels, out_dim, kernel_size=(1, length),
                            stride=(1, 1), bias=True)
        self.supports = supports
        self.bn = BatchNorm2d(in_dim, affine=False)
        self.h = Parameter(torch.zeros(num_nodes, num_nodes), requires_grad=True)
        nn.init.uniform_(self.h, a=0, b=0.0001)

    def forward(self, input):
        x = self.bn(input)
        A = self.h + self.supports[0]
        d = 1 / (torch.sum(A, -1) + 0.0001)
        D = torch.diag_embed(d)
        A = torch.matmul(D, A)
        A = F.dropout(A, 0.5)
        x = self.block1(x, A)

        x = self.conv1(x)
        return x, A, A

    # OTSGGCN


class OTSGGCN(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(OTSGGCN, self).__init__()
        tem_size = length
        self.num_nodes = num_nodes
        self.block1 = ST_BLOCK_6(in_dim, dilation_channels, num_nodes, tem_size, K, Kt)
        self.block2 = ST_BLOCK_6(dilation_channels, dilation_channels, num_nodes, tem_size, K, Kt)

        self.conv1 = Conv2d(dilation_channels, 12, kernel_size=(1, tem_size), padding=(0, 0),
                            stride=(1, 1), bias=True)
        self.supports = supports
        self.bn = BatchNorm2d(in_dim, affine=False)
        self.h = Parameter(torch.zeros(num_nodes, num_nodes), requires_grad=True)
        nn.init.uniform_(self.h, a=0, b=0.0001)

    def forward(self, input):
        x = self.bn(input)
        A = self.h + self.supports[0]
        d = 1 / (torch.sum(A, -1) + 0.0001)
        D = torch.diag_embed(d)
        A = torch.matmul(D, A)
        A1 = torch.eye(self.num_nodes).cuda() - A
        A1 = F.dropout(A1, 0.5)
        x = self.block1(x, A1)
        x = self.block2(x, A1)

        x = self.conv1(x)  # b,12,n,1
        return x, A1, A1

    # gwnet


class gwnet(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32,
                 dilation_channels=32, skip_channels=256,
                 end_channels=512, kernel_size=2, blocks=4, layers=2):
        super(gwnet, self).__init__()
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        self.start_conv = nn.Conv2d(in_channels=in_dim,
                                    out_channels=residual_channels,
                                    kernel_size=(1, 1))

        self.supports = supports

        receptive_field = 1

        self.supports_len = 0
        if supports is not None:
            self.supports_len += len(supports)

        if supports is None:
            self.supports = []
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10).to(device), requires_grad=True).to(device)
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes).to(device), requires_grad=True).to(device)
        self.supports_len += 1

        for b in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for i in range(layers):
                # dilated convolutions
                self.filter_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                   out_channels=dilation_channels,
                                                   kernel_size=(1, kernel_size), dilation=new_dilation))

                self.gate_convs.append(nn.Conv1d(in_channels=residual_channels,
                                                 out_channels=dilation_channels,
                                                 kernel_size=(1, kernel_size), dilation=new_dilation))

                # 1x1 convolution for residual connection
                self.residual_convs.append(nn.Conv1d(in_channels=dilation_channels,
                                                     out_channels=residual_channels,
                                                     kernel_size=(1, 1)))

                # 1x1 convolution for skip connection
                self.skip_convs.append(nn.Conv1d(in_channels=dilation_channels,
                                                 out_channels=skip_channels,
                                                 kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))

                new_dilation *= 2
                receptive_field += additional_scope

                additional_scope *= 2

                self.gconv.append(
                    multi_gcn(dilation_channels, residual_channels, dropout, support_len=self.supports_len))

        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                    out_channels=end_channels,
                                    kernel_size=(1, 1),
                                    bias=True)

        self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                    out_channels=out_dim,
                                    kernel_size=(1, 1),
                                    bias=True)

        self.receptive_field = receptive_field
        self.bn_1 = BatchNorm2d(in_dim, affine=False)

    def forward(self, input):
        input = self.bn_1(input)
        in_len = input.size(3)
        if in_len < self.receptive_field:
            x = nn.functional.pad(input, (self.receptive_field - in_len, 0, 0, 0))
        else:
            x = input
        x = self.start_conv(x)
        skip = 0

        # calculate the current adaptive adj matrix once per iteration
        new_supports = None
        if self.supports is not None:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            new_supports = self.supports + [adp]

        # WaveNet layers
        for i in range(self.blocks * self.layers):

            #            |----------------------------------------|     *residual*
            #            |                                        |
            #            |    |-- conv -- tanh --|                |
            # -> dilate -|----|                  * ----|-- 1x1 -- + -->	*input*
            #                 |-- conv -- sigm --|     |
            #                                         1x1
            #                                          |
            # ---------------------------------------> + ------------->	*skip*

            # (dilation, init_dilation) = self.dilations[i]

            # residual = dilation_func(x, dilation, init_dilation, i)
            residual = x
            # dilated convolution
            filter = self.filter_convs[i](residual)
            filter = torch.tanh(filter)
            gate = self.gate_convs[i](residual)
            gate = torch.sigmoid(gate)
            x = filter * gate

            # parametrized skip connection

            s = x
            s = self.skip_convs[i](s)
            try:
                skip = skip[:, :, :, -s.size(3):]
            except:
                skip = 0
            skip = s + skip

            x = self.gconv[i](x, new_supports)

            x = x + residual[:, :, :, -x.size(3):]

            x = self.bn[i](x)

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        return x, adp, adp


class H_GCN_wh(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(H_GCN_wh, self).__init__()
        self.dropout = dropout
        self.num_nodes = num_nodes

        self.start_conv = nn.Conv2d(in_channels=in_dim,
                                    out_channels=residual_channels,
                                    kernel_size=(1, 1))

        self.supports = supports

        self.supports_len = 0

        if supports is not None:
            self.supports_len += len(supports)

        if supports is None:
            self.supports = []
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10).to(device), requires_grad=True).to(device)
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes).to(device), requires_grad=True).to(device)
        self.h = Parameter(torch.zeros(num_nodes, num_nodes), requires_grad=True)
        nn.init.uniform_(self.h, a=0, b=0.0001)

        self.supports_len += 1

        Kt1 = 2
        self.block1 = GCNPool(dilation_channels, dilation_channels, num_nodes, length - 6, 3, dropout, num_nodes,
                              self.supports_len)
        self.block2 = GCNPool(dilation_channels, dilation_channels, num_nodes, length - 9, 2, dropout, num_nodes,
                              self.supports_len)

        self.skip_conv1 = Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1),
                                 stride=(1, 1), bias=True)
        self.skip_conv2 = Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1),
                                 stride=(1, 1), bias=True)

        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                    out_channels=end_channels,
                                    kernel_size=(1, 3),
                                    bias=True)

        self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                    out_channels=out_dim,
                                    kernel_size=(1, 1),
                                    bias=True)

        self.bn = BatchNorm2d(in_dim, affine=False)

    def forward(self, input):
        x = self.bn(input)
        shape = x.shape

        if self.supports is not None:
            # nodes
            # A=A+self.supports[0]
            A = F.relu(torch.mm(self.nodevec1, self.nodevec2))
            d = 1 / (torch.sum(A, -1))
            D = torch.diag_embed(d)
            A = torch.matmul(D, A)

            new_supports = self.supports + [A]

        skip = 0
        x = self.start_conv(x)

        # 1
        x = self.block1(x, new_supports)

        s1 = self.skip_conv1(x)
        skip = s1 + skip

        # 2
        x = self.block2(x, new_supports)

        s2 = self.skip_conv2(x)
        skip = skip[:, :, :, -s2.size(3):]
        skip = s2 + skip

        # output
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        return x, x, A


class H_GCN_wdf(nn.Module):
    def __init__(self, device, num_nodes, cluster_nodes, dropout=0.3, supports=None, supports_cluster=None,
                 transmit=None, length=12,
                 in_dim=1, in_dim_cluster=3, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(H_GCN_wdf, self).__init__()
        self.dropout = dropout
        self.num_nodes = num_nodes
        self.transmit = transmit
        self.cluster_nodes = cluster_nodes
        self.start_conv = nn.Conv2d(in_channels=in_dim,
                                    out_channels=residual_channels,
                                    kernel_size=(1, 1))
        self.start_conv_cluster = nn.Conv2d(in_channels=in_dim_cluster,
                                            out_channels=residual_channels,
                                            kernel_size=(1, 1))
        self.supports = supports
        self.supports_cluster = supports_cluster

        self.supports_len = 0
        self.supports_len_cluster = 0
        if supports is not None:
            self.supports_len += len(supports)
            self.supports_len_cluster += len(supports_cluster)

        if supports is None:
            self.supports = []
            self.supports_cluster = []
        self.h = Parameter(torch.zeros(num_nodes, num_nodes), requires_grad=True)
        nn.init.uniform_(self.h, a=0, b=0.0001)
        self.h_cluster = Parameter(torch.zeros(cluster_nodes, cluster_nodes), requires_grad=True)
        nn.init.uniform_(self.h_cluster, a=0, b=0.0001)
        self.supports_len += 1
        self.supports_len_cluster += 1
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10).to(device), requires_grad=True).to(device)
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes).to(device), requires_grad=True).to(device)
        self.nodevec1_c = nn.Parameter(torch.randn(cluster_nodes, 10).to(device), requires_grad=True).to(device)
        self.nodevec2_c = nn.Parameter(torch.randn(10, cluster_nodes).to(device), requires_grad=True).to(device)

        self.block1 = GCNPool(2 * dilation_channels, dilation_channels, num_nodes, length - 6, 3, dropout, num_nodes,
                              self.supports_len)
        self.block2 = GCNPool(2 * dilation_channels, dilation_channels, num_nodes, length - 9, 2, dropout, num_nodes,
                              self.supports_len)

        self.block_cluster1 = GCNPool(dilation_channels, dilation_channels, cluster_nodes, length - 6, 3, dropout,
                                      cluster_nodes,
                                      self.supports_len)
        self.block_cluster2 = GCNPool(dilation_channels, dilation_channels, cluster_nodes, length - 9, 2, dropout,
                                      cluster_nodes,
                                      self.supports_len)

        self.skip_conv1 = Conv2d(2 * dilation_channels, skip_channels, kernel_size=(1, 1),
                                 stride=(1, 1), bias=True)
        self.skip_conv2 = Conv2d(2 * dilation_channels, skip_channels, kernel_size=(1, 1),
                                 stride=(1, 1), bias=True)

        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                    out_channels=end_channels,
                                    kernel_size=(1, 3),
                                    bias=True)

        self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                    out_channels=out_dim,
                                    kernel_size=(1, 1),
                                    bias=True)

        self.bn = BatchNorm2d(in_dim, affine=False)
        self.conv_cluster1 = Conv2d(dilation_channels, out_dim, kernel_size=(1, 3),
                                    stride=(1, 1), bias=True)
        self.bn_cluster = BatchNorm2d(in_dim_cluster, affine=False)
        self.gate1 = gate(2 * dilation_channels)
        self.gate2 = gate(2 * dilation_channels)
        self.gate3 = gate(2 * dilation_channels)

    def forward(self, input, input_cluster):
        x = self.bn(input)
        shape = x.shape
        input_c = input_cluster
        x_cluster = self.bn_cluster(input_c)
        if self.supports is not None:
            # nodes
            A = F.relu(torch.mm(self.nodevec1, self.nodevec2))
            d = 1 / (torch.sum(A, -1))
            D = torch.diag_embed(d)
            A = torch.matmul(D, A)

            new_supports = self.supports + [A]
            # region
            A_cluster = F.relu(torch.mm(self.nodevec1_c, self.nodevec2_c))
            d_c = 1 / (torch.sum(A_cluster, -1))
            D_c = torch.diag_embed(d_c)
            A_cluster = torch.matmul(D_c, A_cluster)

            new_supports_cluster = self.supports_cluster + [A_cluster]

        # network
        transmit = self.transmit
        x = self.start_conv(x)
        x_cluster = self.start_conv_cluster(x_cluster)

        x_1 = (torch.einsum('mn,bcnl->bcml', transmit, x_cluster))

        x = self.gate1(x, x_1)

        skip = 0
        skip_c = 0
        # 1
        x_cluster = self.block_cluster1(x_cluster, new_supports_cluster)
        x = self.block1(x, new_supports)

        x_2 = (torch.einsum('mn,bcnl->bcml', transmit, x_cluster))

        x = self.gate2(x, x_2)

        s1 = self.skip_conv1(x)
        skip = s1 + skip

        # 2
        x_cluster = self.block_cluster2(x_cluster, new_supports_cluster)
        x = self.block2(x, new_supports)

        x_3 = (torch.einsum('mn,bcnl->bcml', transmit, x_cluster))

        x = self.gate3(x, x_3)

        s2 = self.skip_conv2(x)
        skip = skip[:, :, :, -s2.size(3):]
        skip = s2 + skip

        # output
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        return x, A, A


class H_GCN(nn.Module):
    def __init__(self, device, num_nodes, cluster_nodes, dropout=0.3, supports=None, supports_cluster=None,
                 transmit=None, length=12,
                 in_dim=1, in_dim_cluster=3, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(H_GCN, self).__init__()
        self.dropout = dropout
        self.num_nodes = num_nodes
        self.transmit = transmit
        self.cluster_nodes = cluster_nodes
        self.start_conv = nn.Conv2d(in_channels=in_dim,
                                    out_channels=residual_channels,
                                    kernel_size=(1, 1))
        self.start_conv_cluster = nn.Conv2d(in_channels=in_dim_cluster,
                                            out_channels=residual_channels,
                                            kernel_size=(1, 1))
        self.supports = supports
        self.supports_cluster = supports_cluster

        self.supports_len = 0
        self.supports_len_cluster = 0
        if supports is not None:
            self.supports_len += len(supports)
            self.supports_len_cluster += len(supports_cluster)

        if supports is None:
            self.supports = []
            self.supports_cluster = []
        self.h = Parameter(torch.zeros(num_nodes, num_nodes), requires_grad=True)
        nn.init.uniform_(self.h, a=0, b=0.0001)
        self.h_cluster = Parameter(torch.zeros(cluster_nodes, cluster_nodes), requires_grad=True)
        nn.init.uniform_(self.h_cluster, a=0, b=0.0001)
        self.supports_len += 1
        self.supports_len_cluster += 1
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10).to(device), requires_grad=True).to(device)
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes).to(device), requires_grad=True).to(device)
        self.nodevec1_c = nn.Parameter(torch.randn(cluster_nodes, 10).to(device), requires_grad=True).to(device)
        self.nodevec2_c = nn.Parameter(torch.randn(10, cluster_nodes).to(device), requires_grad=True).to(device)

        self.block1 = GCNPool(2 * dilation_channels, dilation_channels, num_nodes, length - 6, 3, dropout, num_nodes,
                              self.supports_len)
        self.block2 = GCNPool(2 * dilation_channels, dilation_channels, num_nodes, length - 9, 2, dropout, num_nodes,
                              self.supports_len)

        self.block_cluster1 = GCNPool(dilation_channels, dilation_channels, cluster_nodes, length - 6, 3, dropout,
                                      cluster_nodes,
                                      self.supports_len)
        self.block_cluster2 = GCNPool(dilation_channels, dilation_channels, cluster_nodes, length - 9, 2, dropout,
                                      cluster_nodes,
                                      self.supports_len)

        self.skip_conv1 = Conv2d(2 * dilation_channels, skip_channels, kernel_size=(1, 1),
                                 stride=(1, 1), bias=True)
        self.skip_conv2 = Conv2d(2 * dilation_channels, skip_channels, kernel_size=(1, 1),
                                 stride=(1, 1), bias=True)

        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                    out_channels=end_channels,
                                    kernel_size=(1, 3),
                                    bias=True)

        self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                    out_channels=out_dim,
                                    kernel_size=(1, 1),
                                    bias=True)

        self.bn = BatchNorm2d(in_dim, affine=False)
        self.conv_cluster1 = Conv2d(dilation_channels, out_dim, kernel_size=(1, 3),
                                    stride=(1, 1), bias=True)
        self.bn_cluster = BatchNorm2d(in_dim_cluster, affine=False)
        self.gate1 = gate(2 * dilation_channels)
        self.gate2 = gate(2 * dilation_channels)
        self.gate3 = gate(2 * dilation_channels)

        self.transmit1 = Transmit(dilation_channels, length, transmit, num_nodes, cluster_nodes)
        self.transmit2 = Transmit(dilation_channels, length - 6, transmit, num_nodes, cluster_nodes)
        self.transmit3 = Transmit(dilation_channels, length - 9, transmit, num_nodes, cluster_nodes)

    def forward(self, input, input_cluster):
        x = self.bn(input)
        shape = x.shape
        input_c = input_cluster
        x_cluster = self.bn_cluster(input_c)
        if self.supports is not None:
            # nodes
            A = F.relu(torch.mm(self.nodevec1, self.nodevec2))
            d = 1 / (torch.sum(A, -1))
            D = torch.diag_embed(d)
            A = torch.matmul(D, A)

            new_supports = self.supports + [A]
            # region
            A_cluster = F.relu(torch.mm(self.nodevec1_c, self.nodevec2_c))
            d_c = 1 / (torch.sum(A_cluster, -1))
            D_c = torch.diag_embed(d_c)
            A_cluster = torch.matmul(D_c, A_cluster)

            new_supports_cluster = self.supports_cluster + [A_cluster]

        # network
        transmit = self.transmit
        x = self.start_conv(x)
        x_cluster = self.start_conv_cluster(x_cluster)
        transmit1 = self.transmit1(x, x_cluster)
        x_1 = (torch.einsum('bmn,bcnl->bcml', transmit1, x_cluster))

        x = self.gate1(x, x_1)

        skip = 0
        skip_c = 0
        # 1
        x_cluster = self.block_cluster1(x_cluster, new_supports_cluster)
        x = self.block1(x, new_supports)
        transmit2 = self.transmit2(x, x_cluster)
        x_2 = (torch.einsum('bmn,bcnl->bcml', transmit2, x_cluster))

        x = self.gate2(x, x_2)

        s1 = self.skip_conv1(x)
        skip = s1 + skip

        # 2
        x_cluster = self.block_cluster2(x_cluster, new_supports_cluster)
        x = self.block2(x, new_supports)
        transmit3 = self.transmit3(x, x_cluster)
        x_3 = (torch.einsum('bmn,bcnl->bcml', transmit3, x_cluster))

        x = self.gate3(x, x_3)

        s2 = self.skip_conv2(x)
        skip = skip[:, :, :, -s2.size(3):]
        skip = s2 + skip

        # output
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        return x, transmit3, A


class ESHGCN(nn.Module):
    def __init__(self, device, num_nodes, cluster_nodes, dropout=0.3, supports=None, supports_cluster=None,
                 transmit=None, length=12,
                 in_dim=1, in_dim_cluster=3, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3,
                 ab_no_ortho=False, ab_no_perturb=False, ab_no_macromicro=False):
        super(ESHGCN, self).__init__()
        self.device = device
        self.dropout = dropout
        self.num_nodes = num_nodes
        self.transmit = transmit
        self.cluster_nodes = cluster_nodes
        self.ab_no_ortho = bool(ab_no_ortho)
        self.ab_no_perturb = bool(ab_no_perturb)
        self.ab_no_macromicro = bool(ab_no_macromicro)
        self.mask = None

        # --- [V33 方案] HyperSynGCN: 分维初始化 (Split-Dimension Initialization) ---
        
        # 1. 定义节点嵌入
        self.emb_dim = 10
        # 我们将维度一分为二：一半随机，一半聚类
        self.split_idx = self.emb_dim // 2 
        
        # nodevec1: [N, D]
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, self.emb_dim).to(device), requires_grad=True)
        # nodevec2: [D, N] (注意这里保持原版的形状定义，以便直接相乘)
        self.nodevec2 = nn.Parameter(torch.randn(self.emb_dim, num_nodes).to(device), requires_grad=True)
        
        # Cluster 层级同理
        self.nodevec1_c = nn.Parameter(torch.randn(cluster_nodes, self.emb_dim).to(device), requires_grad=True)
        self.nodevec2_c = nn.Parameter(torch.randn(self.emb_dim, cluster_nodes).to(device), requires_grad=True)

        # 2. 执行分维初始化
        if transmit is not None and not self.ab_no_ortho:
            if isinstance(transmit, np.ndarray):
                t_tensor = torch.from_numpy(transmit).float()
            elif isinstance(transmit, torch.Tensor):
                t_tensor = transmit.float()
            else:
                t_tensor = None
            
            if t_tensor is not None:
                # 显式移至 GPU
                t_tensor = t_tensor.to(device)
                
                with torch.no_grad():
                    # --- Part A: 随机部分 (前一半维度) ---
                    # 重新初始化前一半为 Xavier Normal，保证梯度活性
                    # nodevec1[:, :5]
                    nn.init.xavier_normal_(self.nodevec1[:, :self.split_idx])
                    nn.init.xavier_normal_(self.nodevec2[:self.split_idx, :])
                    
                    # --- Part B: 聚类部分 (后一半维度) ---
                    # 利用 transmit 投影初始化
                    # 投影矩阵: [K, 5]
                    proj_mat_cpu = torch.randn(cluster_nodes, self.emb_dim - self.split_idx)
                    q_cpu, r_cpu = torch.linalg.qr(proj_mat_cpu)

                    # 算完后再转回 GPU
                    proj_mat = q_cpu.to(device)

                    # Cluster Embed: [N, K] @ [K, 5] -> [N, 5]
                    cluster_embed_n1 = torch.mm(t_tensor, proj_mat)
                    # 归一化并缩放，使其方差与随机部分相当 (0.1 是个经验值，适配 ReLU)
                    cluster_embed_n1 = F.normalize(cluster_embed_n1, p=2, dim=1) * 0.1
                    
                    # 赋值给 nodevec1 的后半部分
                    self.nodevec1.data[:, self.split_idx:] = cluster_embed_n1
                    
                    # 赋值给 nodevec2 的后半部分 (转置关系: [5, N])
                    # 这样 E1 * E2 在这部分维度上就是近似 T * T^T
                    self.nodevec2.data[self.split_idx:, :] = cluster_embed_n1.t()
                    
                    # --- Cluster Embeddings 处理 ---
                    # 对 Cluster 层级做类似处理，使其与 Node 层级对齐
                    # Cluster 自身属性就是 Identity
                    c_identity = torch.eye(cluster_nodes).to(device)
                    c_embed = torch.mm(c_identity, proj_mat) # [K, 5]
                    c_embed = F.normalize(c_embed, p=2, dim=1) * 0.1
                    
                    nn.init.xavier_normal_(self.nodevec1_c[:, :self.split_idx])
                    self.nodevec1_c.data[:, self.split_idx:] = c_embed
                    
                    nn.init.xavier_normal_(self.nodevec2_c[:self.split_idx, :])
                    self.nodevec2_c.data[self.split_idx:, :] = c_embed.t()
                    
                    print(f"Split-Dimension Init: {self.split_idx} dims random, {self.emb_dim - self.split_idx} dims cluster-based.")
        
        elif self.ab_no_ortho:
            # Ablation: remove prior-guided initialization and initialize all
            # embedding dimensions independently.
            nn.init.xavier_normal_(self.nodevec1)
            nn.init.xavier_normal_(self.nodevec2)
            nn.init.xavier_normal_(self.nodevec1_c)
            nn.init.xavier_normal_(self.nodevec2_c)

        # -----------------------------------------------------------

        self.start_conv = nn.Conv2d(in_channels=in_dim,
                                    out_channels=residual_channels,
                                    kernel_size=(1, 1))
        self.start_conv_cluster = nn.Conv2d(in_channels=in_dim_cluster,
                                            out_channels=residual_channels,
                                            kernel_size=(1, 1))
        self.supports = supports
        self.supports_cluster = supports_cluster

        self.supports_len = len(self.supports) if self.supports is not None else 0
        self.supports_len_cluster = (
            len(self.supports_cluster) if self.supports_cluster is not None else 0
        )

        if self.supports is None:
            self.supports = []
        if self.supports_cluster is None:
            self.supports_cluster = []
        
        # 保持原版配置：只增加 1 个自适应图
        self.supports_len += 1
        self.supports_len_cluster += 1
        
        # 兼容性参数
        self.h = Parameter(torch.zeros(num_nodes, num_nodes), requires_grad=True)
        nn.init.uniform_(self.h, a=0, b=0.0001)
        self.h_cluster = Parameter(torch.zeros(cluster_nodes, cluster_nodes), requires_grad=True)
        nn.init.uniform_(self.h_cluster, a=0, b=0.0001)
        
        # 核心 Block 定义
        self.block1 = GCNPool(2 * dilation_channels, dilation_channels, num_nodes, length - 6, 3, dropout, num_nodes,
                              self.supports_len)
        self.block2 = GCNPool(2 * dilation_channels, dilation_channels, num_nodes, length - 9, 2, dropout, num_nodes,
                              self.supports_len)

        self.block_cluster1 = GCNPool(dilation_channels, dilation_channels, cluster_nodes, length - 6, 3, dropout,
                                      cluster_nodes,
                                      self.supports_len_cluster)
        self.block_cluster2 = GCNPool(dilation_channels, dilation_channels, cluster_nodes, length - 9, 2, dropout,
                                      cluster_nodes,
                                      self.supports_len_cluster)

        self.skip_conv1 = Conv2d(2 * dilation_channels, skip_channels, kernel_size=(1, 1),
                                 stride=(1, 1), bias=True)
        self.skip_conv2 = Conv2d(2 * dilation_channels, skip_channels, kernel_size=(1, 1),
                                 stride=(1, 1), bias=True)

        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                    out_channels=end_channels,
                                    kernel_size=(1, 3),
                                    bias=True)
        self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                    out_channels=out_dim,
                                    kernel_size=(1, 1),
                                    bias=True)

        self.bn = BatchNorm2d(in_dim, affine=False)
        self.conv_cluster1 = Conv2d(dilation_channels, out_dim, kernel_size=(1, 3),
                                    stride=(1, 1), bias=True)
        self.bn_cluster = BatchNorm2d(in_dim_cluster, affine=False)
        self.gate1 = gate(2 * dilation_channels)
        self.gate2 = gate(2 * dilation_channels)
        self.gate3 = gate(2 * dilation_channels)

        self.transmit1 = Transmit(dilation_channels, length, transmit, num_nodes, cluster_nodes)
        self.transmit2 = Transmit(dilation_channels, length - 6, transmit, num_nodes, cluster_nodes)
        self.transmit3 = Transmit(dilation_channels, length - 9, transmit, num_nodes, cluster_nodes)

    def apply_masks(self):
        """Apply the stored unstructured pruning mask in-place."""
        masks = getattr(self, "mask", None)
        if not masks:
            return

        parameters = dict(self.named_parameters())
        with torch.no_grad():
            for name, mask in masks.items():
                param = parameters.get(name)
                if param is None:
                    continue
                mask_tensor = torch.as_tensor(
                    mask, device=param.device, dtype=param.dtype
                )
                if mask_tensor.shape != param.shape:
                    raise ValueError(
                        f"Pruning mask shape mismatch for {name}: "
                        f"{tuple(mask_tensor.shape)} vs {tuple(param.shape)}"
                    )
                param.mul_(mask_tensor)

    def forward(self, input, input_cluster):
        self.apply_masks()

        x = self.bn(input)
        x_cluster = self.bn_cluster(input_cluster)
        
        # Adaptive node- and cluster-level supports.
        A = F.relu(torch.mm(self.nodevec1, self.nodevec2))
        d = 1.0 / (torch.sum(A, dim=-1) + 1e-6)
        A = torch.matmul(torch.diag_embed(d), A)
        new_supports = self.supports + [A]

        adj_c = F.relu(torch.mm(self.nodevec1_c, self.nodevec2_c))
        d_c = 1.0 / (torch.sum(adj_c, dim=-1) + 1e-6)
        adj_c = torch.matmul(torch.diag_embed(d_c), adj_c)
        new_supports_cluster = self.supports_cluster + [adj_c]

        x = self.start_conv(x)
        x_cluster = self.start_conv_cluster(x_cluster)

        transmit3 = None
        if not self.ab_no_macromicro:
            transmit1 = self.transmit1(x, x_cluster)
            x_1 = torch.einsum('bmn,bcnl->bcml', transmit1, x_cluster)
            x = self.gate1(x, x_1)

        skip = 0

        # Layer 1
        x_cluster = self.block_cluster1(x_cluster, new_supports_cluster)
        x = self.block1(x, new_supports)

        if not self.ab_no_macromicro:
            transmit2 = self.transmit2(x, x_cluster)
            x_2 = torch.einsum('bmn,bcnl->bcml', transmit2, x_cluster)
            x = self.gate2(x, x_2)

        s1 = self.skip_conv1(x)
        skip = s1 + skip

        # Layer 2
        x_cluster = self.block_cluster2(x_cluster, new_supports_cluster)
        x = self.block2(x, new_supports)

        if not self.ab_no_macromicro:
            transmit3 = self.transmit3(x, x_cluster)
            x_3 = torch.einsum('bmn,bcnl->bcml', transmit3, x_cluster)
            x = self.gate3(x, x_3)

        s2 = self.skip_conv2(x)
        skip = skip[:, :, :, -s2.size(3):]
        skip = s2 + skip

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        return x, transmit3, A

    # -------------------------------------------
    # 保持原样以兼容 engine.py
    # -------------------------------------------
    @staticmethod
    def _is_prunable_parameter(name, param):
        """Restrict pruning to multi-dimensional weight tensors."""
        return (
            name.endswith("weight")
            and param.ndim >= 2
            and "nodevec" not in name
            and ".bn" not in name
        )

    def get_mask(self, train_loader, args, seed):
        """Compute gradient-saliency masks and return the rewind state.

        The pruning percentage is applied independently to each eligible
        weight tensor (layer-wise pruning).
        """
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        rewind_state = copy.deepcopy(self.state_dict())
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=float(args["learning_rate"]),
            weight_decay=float(args["weight_decay"]),
        )
        loss_func = nn.MSELoss()

        self.train()
        total_epochs = int(args.get("total_epoch", 1))
        for epoch in range(total_epochs):
            total_loss = 0.0
            batch_count = 0
            if hasattr(train_loader, "shuffle"):
                train_loader.shuffle()

            for x, y, x_cluster, y_cluster in train_loader.get_iterator():
                trainx = torch.as_tensor(
                    x, dtype=torch.float32, device=self.device
                ).transpose(1, 3)
                trainy = torch.as_tensor(
                    y, dtype=torch.float32, device=self.device
                ).transpose(1, 3)
                trainx_cluster = torch.as_tensor(
                    x_cluster, dtype=torch.float32, device=self.device
                ).transpose(1, 3)
                target = trainy[:, 0, :, :].unsqueeze(-1).transpose(1, 2)

                optimizer.zero_grad(set_to_none=True)
                output, _, _ = self(trainx, trainx_cluster)
                loss = loss_func(output, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                optimizer.step()
                self.apply_masks()

                total_loss += float(loss.detach().item())
                batch_count += 1

            mean_loss = total_loss / max(batch_count, 1)
            print(f"Get_mask Epoch {epoch + 1}: Avg Loss {mean_loss:.6f}")

        # Accumulate gradients on a bounded number of training batches.
        self.zero_grad(set_to_none=True)
        gradient_accumulation_steps = max(
            1, int(args.get("gradient_accumulation_steps", 20))
        )
        gradient_batches = 0

        for batch_idx, (x, y, x_cluster, y_cluster) in enumerate(
            train_loader.get_iterator()
        ):
            if batch_idx >= gradient_accumulation_steps:
                break

            trainx = torch.as_tensor(
                x, dtype=torch.float32, device=self.device
            ).transpose(1, 3)
            trainy = torch.as_tensor(
                y, dtype=torch.float32, device=self.device
            ).transpose(1, 3)
            trainx_cluster = torch.as_tensor(
                x_cluster, dtype=torch.float32, device=self.device
            ).transpose(1, 3)
            target = trainy[:, 0, :, :].unsqueeze(-1).transpose(1, 2)

            output, _, _ = self(trainx, trainx_cluster)
            loss = loss_func(output, target)
            (loss / gradient_accumulation_steps).backward()
            gradient_batches += 1

        if gradient_batches == 0:
            print("Warning: no batches available for mask computation.")
            return None, rewind_state

        gradient_scores = {}
        for name, param in self.named_parameters():
            if self._is_prunable_parameter(name, param) and param.grad is not None:
                gradient_scores[name] = param.grad.detach().abs().clone()

        if not gradient_scores:
            print("Warning: no eligible weight gradients were collected.")
            return None, rewind_state

        pruning_rate = float(args.get("pruning_percent_wei", 0.0))
        if not 0.0 <= pruning_rate < 1.0:
            raise ValueError("pruning_percent_wei must be in [0, 1).")

        masks = self.compute_final_mask(pruning_rate, gradient_scores)
        self.zero_grad(set_to_none=True)
        return masks, rewind_state

    def compute_final_mask(self, wei_percent, wei_grads):
        """Create exact-count, layer-wise masks from gradient magnitudes."""
        masks = {}
        pruning_rate = float(wei_percent)

        for name, scores in wei_grads.items():
            flat_scores = scores.detach().abs().reshape(-1)
            total = flat_scores.numel()
            keep_count = total - int(total * pruning_rate)

            flat_mask = torch.zeros_like(flat_scores)
            if keep_count > 0:
                keep_indices = torch.topk(
                    flat_scores, k=keep_count, largest=True, sorted=False
                ).indices
                flat_mask[keep_indices] = 1.0

            masks[name] = flat_mask.view_as(scores)

        return masks

    def fix_mask(self, train_loader, val_loader, args, seed, rewind_weight_mask=None):
        """Fine-tune the masked model, optionally with adversarial graph edits.

        The graph editor maximizes task loss. The forecasting model minimizes
        task loss on the edited graph. Both update paths remain differentiable.
        """
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.apply_masks()
        self.train()

        model_optimizer = torch.optim.Adam(
            self.parameters(),
            lr=float(args["learning_rate"]),
            weight_decay=float(args["weight_decay"]),
        )
        loss_func = nn.MSELoss()

        use_graph_perturbation = (
            not self.ab_no_perturb
            and int(args.get("K", 1)) > 0
            and len(self.supports) > 0
            and float(args.get("rate", 0.0)) > 0.0
            and int(args.get("num_sample", 20)) > 0
        )

        class GraphEditor(nn.Module):
            def __init__(self, num_views):
                super().__init__()
                self.log_scale = nn.Parameter(
                    torch.full((max(1, num_views),), -2.0)
                )

            def forward(self, adjacency, view_index, max_rate, num_sample):
                scale = torch.sigmoid(self.log_scale[view_index]) * max_rate

                # Bernoulli-sample a bounded number of existing support edges.
                eligible = adjacency != 0
                eligible_count = int(eligible.sum().item())
                if eligible_count == 0 or int(num_sample) <= 0:
                    return adjacency

                sample_probability = min(
                    1.0, float(num_sample) / float(eligible_count)
                )
                sampled_edges = (
                    torch.rand_like(adjacency) < sample_probability
                ).to(adjacency.dtype) * eligible.to(adjacency.dtype)

                noise = torch.randn_like(adjacency) * sampled_edges
                edited = torch.clamp(
                    adjacency + scale * noise, min=0.0
                )

                # Preserve the row-normalized support convention.
                row_sum = edited.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                return edited / row_sum

        num_views = max(1, int(args.get("K", 1)))
        graph_editor = GraphEditor(num_views).to(self.device)
        editor_optimizer = torch.optim.AdamW(
            graph_editor.parameters(),
            lr=float(args.get("lr_a", 1e-4)),
        )

        original_supports = self.supports
        max_rate = float(args.get("rate", 0.1))
        outer_steps = max(1, int(args.get("T", 1)))
        epochs = max(1, int(args.get("fix_mask_epochs", 1)))

        best_val_loss = float("inf")
        best_state = copy.deepcopy(self.state_dict())

        print("Starting masked fine-tuning...")
        for epoch in range(epochs):
            total_train_loss = 0.0
            train_batches = 0

            for _ in range(outer_steps):
                if hasattr(train_loader, "shuffle"):
                    train_loader.shuffle()

                for x, y, x_cluster, y_cluster in train_loader.get_iterator():
                    trainx = torch.as_tensor(
                        x, dtype=torch.float32, device=self.device
                    ).transpose(1, 3)
                    trainy = torch.as_tensor(
                        y, dtype=torch.float32, device=self.device
                    ).transpose(1, 3)
                    trainx_cluster = torch.as_tensor(
                        x_cluster, dtype=torch.float32, device=self.device
                    ).transpose(1, 3)
                    target = trainy[:, 0, :, :].unsqueeze(-1).transpose(1, 2)

                    if use_graph_perturbation:
                        base_adjacency = original_supports[0]
                        for view_index in range(num_views):
                            # Editor step: freeze forecasting weights and
                            # maximize the forecasting loss w.r.t. graph edits.
                            parameters = list(self.parameters())
                            requires_grad_state = [
                                param.requires_grad for param in parameters
                            ]
                            for param in parameters:
                                param.requires_grad_(False)

                            editor_optimizer.zero_grad(set_to_none=True)
                            edited_adjacency = graph_editor(
                                base_adjacency,
                                view_index,
                                max_rate,
                                int(args.get("num_sample", 20)),
                            )
                            self.supports = (
                                [edited_adjacency]
                                + list(original_supports[1:])
                            )
                            try:
                                edited_output, _, _ = self(
                                    trainx, trainx_cluster
                                )
                                adversarial_loss = loss_func(
                                    edited_output, target
                                )
                                (-adversarial_loss).backward()
                                torch.nn.utils.clip_grad_norm_(
                                    graph_editor.parameters(), 0.1
                                )
                                editor_optimizer.step()
                            finally:
                                self.supports = original_supports
                                for param, was_trainable in zip(
                                    parameters, requires_grad_state
                                ):
                                    param.requires_grad_(was_trainable)

                            # Model step: use a detached edited graph and
                            # minimize task loss under the fixed pruning mask.
                            model_optimizer.zero_grad(set_to_none=True)
                            with torch.no_grad():
                                edited_adjacency = graph_editor(
                                    base_adjacency,
                                    view_index,
                                    max_rate,
                                    int(args.get("num_sample", 20)),
                                ).detach()

                            self.supports = (
                                [edited_adjacency]
                                + list(original_supports[1:])
                            )
                            try:
                                edited_output, _, _ = self(
                                    trainx, trainx_cluster
                                )
                                model_loss = loss_func(
                                    edited_output, target
                                )
                                model_loss.backward()
                                torch.nn.utils.clip_grad_norm_(
                                    self.parameters(), 1.0
                                )
                                model_optimizer.step()
                                self.apply_masks()
                            finally:
                                self.supports = original_supports

                            total_train_loss += float(model_loss.detach().item())
                            train_batches += 1
                    else:
                        model_optimizer.zero_grad(set_to_none=True)
                        output, _, _ = self(trainx, trainx_cluster)
                        model_loss = loss_func(output, target)
                        model_loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            self.parameters(), 1.0
                        )
                        model_optimizer.step()
                        self.apply_masks()

                        total_train_loss += float(model_loss.detach().item())
                        train_batches += 1

            val_loss = self.evaluate_full_val(val_loader, self.device)
            mean_train_loss = total_train_loss / max(train_batches, 1)
            print(
                f"Fix-mask Epoch {epoch + 1}/{epochs}: "
                f"Train MSE {mean_train_loss:.6f}, "
                f"Validation MSE {val_loss:.6f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(self.state_dict())

        self.load_state_dict(best_state)
        self.supports = original_supports
        self.apply_masks()
        self.train()
        return best_val_loss

    def evaluate_full_val(self, val_loader, device):
        self.eval()
        total_loss = 0.0
        total_samples = 0
        loss_func = nn.MSELoss()

        with torch.no_grad():
            for x, y, x_cluster, y_cluster in val_loader.get_iterator():
                valx = torch.as_tensor(
                    x, dtype=torch.float32, device=device
                ).transpose(1, 3)
                valy = torch.as_tensor(
                    y, dtype=torch.float32, device=device
                ).transpose(1, 3)
                valx_cluster = torch.as_tensor(
                    x_cluster, dtype=torch.float32, device=device
                ).transpose(1, 3)
                target = valy[:, 0, :, :].unsqueeze(-1).transpose(1, 2)

                output, _, _ = self(valx, valx_cluster)
                loss = loss_func(output, target)
                batch_size = int(x.shape[0])
                total_loss += float(loss.item()) * batch_size
                total_samples += batch_size

        self.train()
        return total_loss / max(total_samples, 1)

