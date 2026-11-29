# 文件位置: Task1/RegGAN_Work/Model_RegGAN.py
import torch
import random
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch

from Model_MHA import MultiHeadAttentionLayer
from Model_DAE import ldim

features_dim_gene = ldim
features_dim_coexp = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 1. Attention Layer (保持不变) ---
class AttentionLayer(nn.Module):
    def __init__(self, heads):
        super(AttentionLayer, self).__init__()
        self.fc_layer_gene = nn.Linear(features_dim_gene, 768)
        self.fc_layer_coexp = nn.Linear(features_dim_coexp, 768)
        self.attention_0 = MultiHeadAttentionLayer(hid_dim=768, n_heads=1, dropout=0.3, device=DEVICE)
        self.attention_1 = MultiHeadAttentionLayer(hid_dim=768, n_heads=1, dropout=0.3, device=DEVICE)

    def forward(self, x, g, gene, co_exp):
        gene = F.relu(self.fc_layer_gene(gene))
        co_exp = F.relu(self.fc_layer_coexp(co_exp))
        x = to_dense_batch(x, g.batch)
        query_gene = torch.unsqueeze(gene, 1)
        query_coexp = torch.unsqueeze(co_exp, 1)
        key = x[0];
        value = x[0]
        mask = torch.unsqueeze(torch.unsqueeze(x[1], 1), 1)
        x_att = self.attention_0(query_gene, key, value, mask)
        x_out = torch.squeeze(x_att[0])
        x_att = self.attention_1(query_coexp, key, value, mask)
        x_out += torch.squeeze(x_att[0])
        return x_out


# --- 2. Dense Layers (修改：返回特征向量) ---
class DenseLayers(nn.Module):
    def __init__(self, heads, fc_layer_num, fc_layer_dim, dropout_rate):
        super(DenseLayers, self).__init__()
        self.fc_layer_num = fc_layer_num
        self.fc_layer_gene = nn.Linear(features_dim_gene, 512)
        self.fc_layer_coexp = nn.Linear(features_dim_coexp, 512)
        self.fc_input = nn.Linear(768 + 512, 768 + 512)

        self.fc_layers = torch.nn.Sequential(
            nn.Linear(768 + 512, 512),
            nn.Linear(512, fc_layer_dim[0]),
            nn.Linear(fc_layer_dim[0], fc_layer_dim[1]),
            nn.Linear(fc_layer_dim[1], fc_layer_dim[2]),
            nn.Linear(fc_layer_dim[2], fc_layer_dim[3]),
            nn.Linear(fc_layer_dim[3], fc_layer_dim[4]),
            nn.Linear(fc_layer_dim[4], fc_layer_dim[5])
        )
        self.dropout_layers = torch.nn.ModuleList([nn.Dropout(p=dropout_rate) for _ in range(fc_layer_num)])

        # 记录倒数第二层的维度 (给 Discriminator 用)
        # fc_layer_dim=[256, 128, ...], fc_layer_num=3 -> index 1 -> 128
        self.last_hidden_dim = fc_layer_dim[fc_layer_num - 2]
        self.fc_output = nn.Linear(self.last_hidden_dim, 1)

    def forward(self, x, gene, co_exp):
        gene = F.relu(self.fc_layer_gene(gene))
        co_exp = F.relu(self.fc_layer_coexp(co_exp))
        f = torch.cat((x, gene + co_exp), 1)
        f = F.relu(self.fc_input(f))
        for i in range(self.fc_layer_num):
            f = F.relu(self.fc_layers[i](f))
            f = self.dropout_layers[i](f)

        # [关键] 返回 (预测值, 特征向量)
        pred = self.fc_output(f)
        return pred, f


# --- 3. Generator (Predictor) ---
class Generator(nn.Module):
    def __init__(self, embedding_dim, heads, fc_layer_num, fc_layer_dim, dropout_rate):
        super(Generator, self).__init__()
        self.attention_layer = AttentionLayer(heads)
        self.dense_layers = DenseLayers(heads, fc_layer_num, fc_layer_dim, dropout_rate)

    def forward(self, x, g, gene, co_exp):
        x = self.attention_layer(x, g, gene, co_exp)
        pred, feature = self.dense_layers(x, gene, co_exp)
        return pred, feature


# --- 4. Discriminator (新加) ---
class Discriminator(nn.Module):
    def __init__(self, feature_dim=128):
        super(Discriminator, self).__init__()
        # 输入: 特征向量(128) + IC50值(1) = 129
        self.model = nn.Sequential(
            nn.Linear(feature_dim + 1, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(32, 1)
        )

    def forward(self, feature, ic50):
        # 确保 IC50 是 [batch, 1]
        if ic50.dim() == 1: ic50 = ic50.unsqueeze(1)
        # 拼接
        x = torch.cat([feature, ic50], dim=1)
        validity = self.model(x)
        return validity


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)