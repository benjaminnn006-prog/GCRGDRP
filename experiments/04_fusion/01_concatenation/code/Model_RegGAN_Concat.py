# 文件位置: Task1/RegGAN_Work/Model_RegGAN_Concat.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool

# 引入维度配置
from Model_DAE import ldim

features_dim_gene = ldim
features_dim_coexp = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 1. 退化的拼接层 (替换原 AttentionLayer) ---
class ConcatLayer(nn.Module):
    def __init__(self):
        super(ConcatLayer, self).__init__()
        self.fc_layer_gene = nn.Linear(features_dim_gene, 768)
        self.fc_layer_coexp = nn.Linear(features_dim_coexp, 768)
        # 拼接后维度是 768(药) + 768(基因) + 768(共表达) = 2304
        # 为了保证后续 DenseLayers 维度一致，压缩回 768
        self.fc_fuse = nn.Linear(768 * 3, 768)

    def forward(self, x, g, gene, co_exp):
        gene_feat = F.relu(self.fc_layer_gene(gene))
        coexp_feat = F.relu(self.fc_layer_coexp(co_exp))
        # 简单粗暴：把药物图的所有节点特征求平均，压扁成一维向量
        drug_feat = global_mean_pool(x, g.batch)

        # 盲目拼接
        fused = torch.cat([drug_feat, gene_feat, coexp_feat], dim=1)
        x_out = F.relu(self.fc_fuse(fused))
        return x_out


# --- 2. 保持不变的后续层 ---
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
        pred = self.fc_output(f)
        return pred, f


class Generator(nn.Module):
    def __init__(self, embedding_dim, heads, fc_layer_num, fc_layer_dim, dropout_rate):
        super(Generator, self).__init__()
        self.fusion_layer = ConcatLayer()
        self.dense_layers = DenseLayers(heads, fc_layer_num, fc_layer_dim, dropout_rate)

    def forward(self, x, g, gene, co_exp):
        x = self.fusion_layer(x, g, gene, co_exp)
        pred, feature = self.dense_layers(x, gene, co_exp)
        return pred, feature


class Discriminator(nn.Module):
    def __init__(self, feature_dim=128):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(feature_dim + 1, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(32, 1)
        )

    def forward(self, feature, ic50):
        if ic50.dim() == 1: ic50 = ic50.unsqueeze(1)
        x = torch.cat([feature, ic50], dim=1)
        validity = self.model(x)
        return validity