import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import sys
import geoopt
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
    Spatio-Temporal Graph Mamba
    结合了 Graph Convolutions (处理空间) 和 Mamba (处理时间)
    '''

    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(STG_Mamba, self).__init__()

        self.num_nodes = num_nodes
        self.seq_len = length
        self.hidden_dim = residual_channels

        # Embedding
        self.input_proj = nn.Linear(in_dim, self.hidden_dim)

        # ST-Mamba Blocks (堆叠 2 层)
        # 这里为了简化，我们交替使用 GCN (空间) 和 Mamba (时间)
        self.mamba_layers = nn.ModuleList([
            MinimalMambaLayer(d_model=self.hidden_dim) for _ in range(2)
        ])

        # 简单的图卷积 (使用 supports[0] 如果存在，否则用单位阵)
        self.supports = supports
        self.gcn_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.norm = nn.LayerNorm(self.hidden_dim)

        # 输出层
        self.out_proj = nn.Linear(self.hidden_dim, out_dim)  # 将 hidden 映射到预测步长
        self.end_conv = nn.Conv2d(1, 1, kernel_size=(1, 1))  # 调整通道

    def forward(self, input):
        # input: [B, C, N, T]
        B, C, N, T = input.shape

        # 1. 维度变换: [B, N, T, C]
        x = input.permute(0, 2, 3, 1)
        x = self.input_proj(x)  # [B, N, T, H]

        # 2. 合并 Batch 和 Node 进行时间建模 [B*N, T, H]
        x_tm = x.view(B * N, T, self.hidden_dim)

        for i, layer in enumerate(self.mamba_layers):
            # --- Temporal: Mamba ---
            x_res = x_tm
            x_tm = layer(x_tm)
            x_tm = x_tm + x_res

            # --- Spatial: Simple GCN ---
            # 还原回 [B, N, T, H]
            x_sp = x_tm.view(B, N, T, self.hidden_dim)

            if self.supports is not None:
                adj = self.supports[0]  # [N, N]
                # x_sp: [B, N, T, H] -> einsum -> [B, N, T, H]
                x_sp = torch.einsum('nn, bnth->bnth', adj, x_sp)

            x_sp = self.gcn_proj(x_sp)
            x_sp = F.relu(x_sp)

            # 再次变回 [B*N, T, H] 供下一层 Mamba 使用
            x_tm = x_tm + x_sp.view(B * N, T, self.hidden_dim)
            x_tm = self.norm(x_tm)

        # 3. 输出
        # 取最后一个时间步的特征进行预测 [B*N, H]
        # 或者如果是 seq2seq，保留 T 维度。这里假设预测未来 out_dim 步

        # 我们使用简单的映射：[B*N, T, H] -> 取最后一步 -> [B*N, H] -> 投影 -> [B*N, out_dim]
        out = x_tm[:, -1, :]  # [B*N, H]
        out = self.out_proj(out)  # [B*N, 12]

        out = out.view(B, N, 12).permute(0, 2, 1).unsqueeze(-1)  # [B, 12, N, 1]

        return out, None, None


class TimeMixer(nn.Module):
    '''
    TimeMixer (Simplified)
    多尺度混合架构，适用于长短期预测
    '''

    def __init__(self, device, num_nodes, dropout=0.3, supports=None, length=12,
                 in_dim=1, out_dim=12, residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512, kernel_size=2, K=3, Kt=3):
        super(TimeMixer, self).__init__()

        self.seq_len = length
        self.pred_len = out_dim
        self.d_model = residual_channels

        # 输入投影
        self.enc_embedding = nn.Linear(in_dim, self.d_model)

        # 多尺度下采样 (Scale 0: 原始, Scale 1: 2x 下采样)
        self.downsample = nn.AvgPool1d(kernel_size=2, stride=2)

        # 混合层 (Mixing Blocks)
        # Scale 0
        self.layer_0 = TimeMixerBlock(length, self.d_model, dropout)
        # Scale 1 (长度减半)
        self.layer_1 = TimeMixerBlock(length // 2, self.d_model, dropout)

        # 输出投影
        self.projection = nn.Linear(self.d_model, self.pred_len)
        self.normalize = nn.LayerNorm(self.d_model)

    def forward(self, input):
        # input: [B, C, N, T]
        B, C, N, T = input.shape

        # 预处理: 将 N 视为独立的序列，或者并入 Batch
        # [B, N, T, C] -> [B*N, T, C]
        x = input.permute(0, 2, 3, 1).contiguous().view(B * N, T, C)

        # Embedding
        x_enc = self.enc_embedding(x)  # [B*N, T, d_model]

        # --- Multi-Scale Processing ---

        # Scale 0 (Original)
        out_0 = self.layer_0(x_enc)  # [B*N, T, D]
        out_0 = self.projection(out_0)  # [B*N, T, pred_len]
        pred_0 = out_0[:, -1, :]  # 取最后一步的预测 [B*N, pred_len]

        # Scale 1 (Downsampled)
        # [B*N, T, D] -> [B*N, D, T] for pooling
        x_enc_1 = x_enc.permute(0, 2, 1)
        x_enc_1 = self.downsample(x_enc_1)
        x_enc_1 = x_enc_1.permute(0, 2, 1)  # [B*N, T/2, D]

        out_1 = self.layer_1(x_enc_1)
        out_1 = self.projection(out_1)
        pred_1 = out_1[:, -1, :]  # [B*N, pred_len]

        # 聚合 (简单的加权和)
        final_pred = pred_0 + pred_1

        # 重塑回 [B, 12, N, 1]
        # final_pred: [B*N, 12]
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
                 ab_no_ortho=False, ab_no_perturb=False, ab_no_macromicro=False):  # 新增消融开关参数
        super(ESHGCN, self).__init__()
        self.device = device
        self.dropout = dropout
        self.num_nodes = num_nodes
        self.transmit = transmit
        self.cluster_nodes = cluster_nodes

        # 记录消融开关状态
        self.ab_no_ortho = ab_no_ortho
        self.ab_no_perturb = ab_no_perturb
        self.ab_no_macromicro = ab_no_macromicro

        # --- [核心逻辑] 分维初始化 (Split-Dimension Initialization) ---
        self.emb_dim = 10
        self.split_idx = self.emb_dim // 2

        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, self.emb_dim).to(device), requires_grad=True)
        self.nodevec2 = nn.Parameter(torch.randn(self.emb_dim, num_nodes).to(device), requires_grad=True)

        self.nodevec1_c = nn.Parameter(torch.randn(cluster_nodes, self.emb_dim).to(device), requires_grad=True)
        self.nodevec2_c = nn.Parameter(torch.randn(self.emb_dim, cluster_nodes).to(device), requires_grad=True)

        if transmit is not None:
            if self.ab_no_ortho:
                # [消融：禁用先验] 使用全随机 Xavier 初始化
                nn.init.xavier_normal_(self.nodevec1)
                nn.init.xavier_normal_(self.nodevec2)
                nn.init.xavier_normal_(self.nodevec1_c)
                nn.init.xavier_normal_(self.nodevec2_c)
                print("Split-Dimension Init: Disabled (Ablation). Using purely random initialization.")
            else:
                # [正常流程] 执行基于 QR 分解的投影初始化
                if isinstance(transmit, np.ndarray):
                    t_tensor = torch.from_numpy(transmit).float().to(device)
                else:
                    t_tensor = transmit.float().to(device)

                with torch.no_grad():
                    # 1. 随机部分初始化 (前 5 维)
                    nn.init.xavier_normal_(self.nodevec1[:, :self.split_idx])
                    nn.init.xavier_normal_(self.nodevec2[:self.split_idx, :])
                    nn.init.xavier_normal_(self.nodevec1_c[:, :self.split_idx])
                    nn.init.xavier_normal_(self.nodevec2_c[:self.split_idx, :])

                    # 2. 聚类部分初始化 (后 5 维) - QR 投影
                    proj_mat_cpu = torch.randn(cluster_nodes, self.emb_dim - self.split_idx)
                    q_cpu, _ = torch.linalg.qr(proj_mat_cpu)
                    proj_mat = q_cpu.to(device)

                    # Node 层级投影
                    cluster_embed_n = torch.mm(t_tensor, proj_mat)
                    cluster_embed_n = F.normalize(cluster_embed_n, p=2, dim=1) * 0.1
                    self.nodevec1.data[:, self.split_idx:] = cluster_embed_n
                    self.nodevec2.data[self.split_idx:, :] = cluster_embed_n.t()

                    # Cluster 层级投影
                    c_identity = torch.eye(cluster_nodes).to(device)
                    c_embed = torch.mm(c_identity, proj_mat)
                    c_embed = F.normalize(c_embed, p=2, dim=1) * 0.1
                    self.nodevec1_c.data[:, self.split_idx:] = c_embed
                    self.nodevec2_c.data[self.split_idx:, :] = c_embed.t()

                    print(
                        f"Split-Dimension Init: Ortho-Projection enabled ({self.split_idx} random, {self.emb_dim - self.split_idx} prior).")
        # -----------------------------------------------------------

        self.start_conv = nn.Conv2d(in_channels=in_dim, out_channels=residual_channels, kernel_size=(1, 1))
        self.start_conv_cluster = nn.Conv2d(in_channels=in_dim_cluster, out_channels=residual_channels,
                                            kernel_size=(1, 1))

        self.supports = supports
        self.supports_cluster = supports_cluster
        self.supports_len = (len(supports) if supports is not None else 0) + 1
        self.supports_len_cluster = (len(supports_cluster) if supports_cluster is not None else 0) + 1

        # 基础组件
        self.block1 = GCNPool(2 * dilation_channels, dilation_channels, num_nodes, length - 6, 3, dropout, num_nodes,
                              self.supports_len)
        self.block2 = GCNPool(2 * dilation_channels, dilation_channels, num_nodes, length - 9, 2, dropout, num_nodes,
                              self.supports_len)

        self.block_cluster1 = GCNPool(dilation_channels, dilation_channels, cluster_nodes, length - 6, 3, dropout,
                                      cluster_nodes, self.supports_len_cluster)
        self.block_cluster2 = GCNPool(dilation_channels, dilation_channels, cluster_nodes, length - 9, 2, dropout,
                                      cluster_nodes, self.supports_len_cluster)

        self.skip_conv1 = Conv2d(2 * dilation_channels, skip_channels, kernel_size=(1, 1), stride=(1, 1), bias=True)
        self.skip_conv2 = Conv2d(2 * dilation_channels, skip_channels, kernel_size=(1, 1), stride=(1, 1), bias=True)

        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 3), bias=True)
        self.end_conv_2 = nn.Conv2d(end_channels, out_dim, kernel_size=(1, 1), bias=True)

        self.bn = BatchNorm2d(in_dim, affine=False)
        self.bn_cluster = BatchNorm2d(in_dim_cluster, affine=False)

        self.gate1 = gate(2 * dilation_channels)
        self.gate2 = gate(2 * dilation_channels)
        self.gate3 = gate(2 * dilation_channels)

        self.transmit1 = Transmit(dilation_channels, length, transmit, num_nodes, cluster_nodes)
        self.transmit2 = Transmit(dilation_channels, length - 6, transmit, num_nodes, cluster_nodes)
        self.transmit3 = Transmit(dilation_channels, length - 9, transmit, num_nodes, cluster_nodes)

        self.add_masks()

    def add_masks(self):
        for name, module in self.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if hasattr(module, 'weight'):
                    mask = torch.ones_like(module.weight)
                    setattr(module, 'weight_mask', nn.Parameter(mask, requires_grad=False))

    def forward(self, input, input_cluster):
        # 1. 物理掩码应用 (实现模型剪枝效应)
        if hasattr(self, 'mask') and self.mask:
            with torch.no_grad():
                for name, param in self.named_parameters():
                    if name in self.mask:
                        param.data.mul_(self.mask[name])

        x = self.bn(input)
        x_cluster = self.bn_cluster(input_cluster)

        # 2. 动态图演化逻辑
        if self.supports is not None:
            A = F.relu(torch.mm(self.nodevec1, self.nodevec2))

            # [消融控制：结构扰动] 注入 Bernoulli 噪声
            if self.training and not self.ab_no_perturb:
                noise = torch.bernoulli(torch.full(A.shape, 0.01, device=A.device)) * 0.02
                A = A + noise

            # 归一化自适应图
            d = 1.0 / (torch.sum(A, dim=-1) + 1e-6)
            D = torch.diag_embed(d)
            A = torch.matmul(D, A)
            new_supports = self.supports + [A]

            # 区域级自适应图
            adj_c = F.relu(torch.mm(self.nodevec1_c, self.nodevec2_c))
            d_c = 1.0 / (torch.sum(adj_c, dim=-1) + 1e-6)
            D_c = torch.diag_embed(d_c)
            adj_c = torch.matmul(D_c, adj_c)
            new_supports_cluster = self.supports_cluster + [adj_c]

        # 3. 前向计算流
        x = self.start_conv(x)
        x_cluster = self.start_conv_cluster(x_cluster)
        skip = 0

        # --- 第一层融合与处理 ---
        transmit1 = self.transmit1(x, x_cluster)
        x_1_m = (torch.einsum('bmn,bcnl->bcml', transmit1, x_cluster))

        # [核心修复] 消融控制：如果禁用宏微观交互，则将注入特征设为 0，但保持 gate 的维度变换功能
        if self.ab_no_macromicro:
            x_1_m = torch.zeros_like(x_1_m)

        x = self.gate1(x, x_1_m)  # 此时 x 成功由 64 通道变为 128 通道

        # Block 1
        x_cluster = self.block_cluster1(x_cluster, new_supports_cluster)
        x = self.block1(x, new_supports)  # 此时输入是 128 通道，不再报错

        # --- 第二层融合与处理 ---
        transmit2 = self.transmit2(x, x_cluster)
        x_2_m = (torch.einsum('bmn,bcnl->bcml', transmit2, x_cluster))

        if self.ab_no_macromicro:
            x_2_m = torch.zeros_like(x_2_m)

        x = self.gate2(x, x_2_m)
        s1 = self.skip_conv1(x)
        skip = s1 + skip

        # Block 2
        x_cluster = self.block_cluster2(x_cluster, new_supports_cluster)
        x = self.block2(x, new_supports)

        # --- 第三层融合与处理 ---
        transmit3 = self.transmit3(x, x_cluster)
        x_3_m = (torch.einsum('bmn,bcnl->bcml', transmit3, x_cluster))

        if self.ab_no_macromicro:
            x_3_m = torch.zeros_like(x_3_m)

        x = self.gate3(x, x_3_m)
        s2 = self.skip_conv2(x)
        skip = skip[:, :, :, -s2.size(3):]
        skip = s2 + skip

        # 4. 输出投影
        x_out = F.relu(skip)
        x_out = F.relu(self.end_conv_1(x_out))
        x_out = self.end_conv_2(x_out)

        # 为了兼容性，在消融模式下依然返回 transmit3，但实际上它不会对路段特征产生物理贡献
        return x_out, transmit3, A

    def get_mask(self, train_loader, args, seed):
        torch.manual_seed(seed)
        rewind_weight_mask = copy.deepcopy(self.state_dict())
        optimizer = torch.optim.Adam(self.parameters(), lr=args['learning_rate'], weight_decay=args['weight_decay'])
        loss_func = nn.MSELoss()

        self.train()
        for epoch in range(args['total_epoch']):
            total_loss = 0.0
            num_batch = train_loader.num_batch
            for iter_idx, (x, y, x_cluster, y_cluster) in enumerate(train_loader.get_iterator()):
                trainx = torch.Tensor(x).to(self.device).transpose(1, 3)
                trainy = torch.Tensor(y).to(self.device).transpose(1, 3)
                trainx_cluster = torch.Tensor(x_cluster).to(self.device).transpose(1, 3)
                target = trainy[:, 0, :, :].unsqueeze(-1).transpose(1, 2)
                output, _, _ = self(trainx, trainx_cluster)
                loss = loss_func(output, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Pruning Phase - Warm-up Epoch {epoch}: Avg Loss {total_loss / num_batch}")

        wei_grads = {}
        self.zero_grad()
        accum_steps = 20
        train_iter = train_loader.get_iterator()
        for _ in range(accum_steps):
            try:
                x, y, x_cluster, y_cluster = next(train_iter)
            except StopIteration:
                break
            trainx = torch.Tensor(x).to(self.device).transpose(1, 3)
            trainx_cluster = torch.Tensor(x_cluster).to(self.device).transpose(1, 3)
            trainy = torch.Tensor(y).to(self.device).transpose(1, 3)
            target = trainy[:, 0, :, :].unsqueeze(-1).transpose(1, 2)
            output, _, _ = self(trainx, trainx_cluster)
            loss = loss_func(output, target) / accum_steps
            loss.backward()

        for name, param in self.named_parameters():
            if 'bias' not in name and 'nodevec' not in name and 'h' not in name and 'bn' not in name and 'mask' not in name and param.grad is not None:
                wei_grads[name] = param.grad.abs().clone()

        mask = None
        if wei_grads:
            mask = self.compute_final_mask(args['pruning_percent_wei'], wei_grads)
        return mask, rewind_weight_mask

    def compute_final_mask(self, wei_percent, wei_grads):
        masks = {}
        for name, grad in wei_grads.items():
            num_keep = grad.numel() - int(grad.numel() * wei_percent)
            if num_keep <= 0: num_keep = 1
            if num_keep >= grad.numel():
                masks[name] = torch.ones_like(grad)
            else:
                thresh = torch.topk(grad.view(-1), num_keep, largest=True)[0][-1]
                masks[name] = (grad >= thresh).float()
        return masks

    def fix_mask(self, train_loader, val_loader, args, seed, rewind_weight_mask):
        torch.manual_seed(seed)
        device = self.device

        class Graph_Editer_Mask(nn.Module):
            def __init__(self, K):
                super().__init__()
                self.rate = nn.Parameter(torch.ones(K) * 0.001)

            def forward(self, adj, k):
                scale = self.rate[k].clamp(0.0, 1.0)
                return adj + torch.randn_like(adj) * scale

        gl = Graph_Editer_Mask(args['K']).to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=args['learning_rate'], weight_decay=args['weight_decay'])
        optimizer_aug = torch.optim.AdamW(gl.parameters(), lr=args['lr_a'])
        loss_func = nn.MSELoss()
        l2_loss = nn.MSELoss()
        best_val_acc = float('inf')

        for epoch in range(args['fix_mask_epochs']):
            total_graph_loss = 0.0
            num_inner_steps = 0
            for m in range(args['T']):
                for iter_idx, (x, y, x_cluster, y_cluster) in enumerate(train_loader.get_iterator()):
                    trainx = torch.Tensor(x).to(device).transpose(1, 3)
                    trainy = torch.Tensor(y).to(device).transpose(1, 3)
                    trainx_cluster = torch.Tensor(x_cluster).to(device).transpose(1, 3)
                    target = trainy[:, 0, :, :].unsqueeze(-1).transpose(1, 2)

                    with torch.no_grad():
                        ori_output, _, _ = self(trainx, trainx_cluster)

                    for k in range(args['K']):
                        base_adj = self.supports[0] if self.supports else torch.eye(self.num_nodes).to(device)
                        edited_adj = gl(base_adj, k)
                        orig_supports = self.supports
                        self.supports = [edited_adj] + (
                            self.supports[1:] if self.supports and len(self.supports) > 1 else [])

                        output, _, _ = self(trainx, trainx_cluster)
                        loss = loss_func(output, target)

                        with torch.no_grad():
                            total_graph_loss += l2_loss(ori_output, output).item()

                        self.supports = orig_supports
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                        optimizer.step()
                        num_inner_steps += 1

                avg_graph_loss = total_graph_loss / num_inner_steps if num_inner_steps > 0 else 0.0
                inner_loss = -1.5 * avg_graph_loss
                inner_loss_tensor = torch.tensor(inner_loss, device=device, requires_grad=True)
                optimizer_aug.zero_grad()
                inner_loss_tensor.backward()
                optimizer_aug.step()

            val_loss = self.evaluate_full_val(val_loader, device)
            if val_loss < best_val_acc:
                best_val_acc = val_loss
            print(f"Fix_mask Epoch {epoch}: Val Loss {val_loss:.6f}")
        return -best_val_acc

    def evaluate_full_val(self, val_loader, device):
        self.eval()
        total_loss = 0.0
        n_samples = 0
        loss_func = nn.MSELoss()
        with torch.no_grad():
            for iter, (x, y, x_cluster, y_cluster) in enumerate(val_loader.get_iterator()):
                valx = torch.Tensor(x).to(device).transpose(1, 3)
                valy = torch.Tensor(y).to(device).transpose(1, 3)
                valx_cluster = torch.Tensor(x_cluster).to(device).transpose(1, 3)
                target = valy[:, 0, :, :].unsqueeze(-1).transpose(1, 2)
                output, _, _ = self(valx, valx_cluster)
                total_loss += loss_func(output, target).item() * x.shape[0]
                n_samples += x.shape[0]
        self.train()
        return total_loss / n_samples if n_samples > 0 else float('inf')