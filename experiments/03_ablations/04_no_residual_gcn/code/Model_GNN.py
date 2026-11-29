import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GNN(nn.Module):
    def __init__(self, in_ch=768, out_ch=768):
        """
        GNN with Residual Connection (残差GNN)
        既保留原始高质量特征，又允许微调。
        """
        super(GNN, self).__init__()

        # 我们只用 1 层 GCN 做轻量级微调，避免破坏原始特征
        self.conv1 = GCNConv(in_ch, out_ch)

        # 初始化：让 Conv 层的权重非常小，甚至接近 0
        # 这样在 Epoch 0 时，GNN 的输出几乎就是 0，
        # 整个模型就退化回了原本能跑 0.94 的那个状态！
        with torch.no_grad():
            self.conv1.lin.weight.data.normal_(mean=0.0, std=0.001)
            if self.conv1.bias is not None:
                self.conv1.bias.data.zero_()

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.norm = nn.LayerNorm(out_ch)  # 加个 LayerNorm 稳定训练

    def forward(self, x, edge_index, batch):
        # 保存原始的高质量特征 (Identity Shortcut)
        identity = x

        # 计算微调量 (Residual)
        out = self.conv1(x, edge_index)
        out = self.relu(out)
        out = self.dropout(out)

        # 核心：原始特征 + 微调量
        # 这样保证了下限就是原来的 Baseline (0.94)，上限无限高
        return self.norm(identity + out)