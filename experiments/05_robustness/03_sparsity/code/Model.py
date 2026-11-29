# 文件位置: Task1/GeneCoExp_Work/Model.py
import torch
import random
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch

# 确保当前文件夹下有 Model_MHA.py 和 Model_DAE.py (或者从PreTrain导入)
from Model_MHA import MultiHeadAttentionLayer
# 这里的 ldim 依然来自 DAE (512)
from Model_DAE import ldim

features_dim_gene = ldim
features_dim_coexp = 512  # 新命名的维度变量
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AttentionLayer(nn.Module):
    def __init__(self, heads):
        super(AttentionLayer, self).__init__()
        self.fc_layer_gene = nn.Linear(features_dim_gene, 768)
        # 专门处理共表达特征的层
        self.fc_layer_coexp = nn.Linear(features_dim_coexp, 768)

        self.attention_0 = MultiHeadAttentionLayer(hid_dim=768, n_heads=1, dropout=0.3, device=DEVICE)
        self.attention_1 = MultiHeadAttentionLayer(hid_dim=768, n_heads=1, dropout=0.3, device=DEVICE)

    def forward(self, x, g, gene, co_exp):
        # 处理基因表达特征
        gene = F.relu(self.fc_layer_gene(gene))
        # 处理基因共表达特征
        co_exp = F.relu(self.fc_layer_coexp(co_exp))

        x = to_dense_batch(x, g.batch)

        query_0 = torch.unsqueeze(gene, 1)
        query_1 = torch.unsqueeze(co_exp, 1)  # 使用共表达特征作为 Query

        key = x[0]
        value = x[0]
        mask = torch.unsqueeze(torch.unsqueeze(x[1], 1), 1)

        # 第一路注意力：Gene Expression Attention
        x_att = self.attention_0(query_0, key, value, mask)
        x = torch.squeeze(x_att[0])

        # 第二路注意力：Gene Co-expression Attention
        x_att = self.attention_1(query_1, key, value, mask)
        x += torch.squeeze(x_att[0])

        return x


class DenseLayers(nn.Module):
    def __init__(self, heads, fc_layer_num, fc_layer_dim, dropout_rate):
        super(DenseLayers, self).__init__()
        self.fc_layer_num = fc_layer_num
        self.fc_layer_gene = nn.Linear(features_dim_gene, 512)
        # 对应共表达特征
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
        self.dropout_layers = torch.nn.ModuleList(
            [nn.Dropout(p=dropout_rate) for _ in range(fc_layer_num)]
        )
        self.fc_output = nn.Linear(fc_layer_dim[fc_layer_num - 2], 1)

    def forward(self, x, gene, co_exp):
        gene = F.relu(self.fc_layer_gene(gene))
        co_exp = F.relu(self.fc_layer_coexp(co_exp))

        # 融合所有特征
        f = torch.cat((x, gene + co_exp), 1)
        f = F.relu(self.fc_input(f))

        for layer_index in range(self.fc_layer_num):
            f = F.relu(self.fc_layers[layer_index](f))
            f = self.dropout_layers[layer_index](f)
        f = self.fc_output(f)
        return f


class Predictor(nn.Module):
    def __init__(self, embedding_dim, heads, fc_layer_num, fc_layer_dim, dropout_rate):
        super(Predictor, self).__init__()
        self.attention_layer = AttentionLayer(heads)
        self.dense_layers = DenseLayers(heads, fc_layer_num, fc_layer_dim, dropout_rate)

    def forward(self, x, g, gene, co_exp):
        # 传递 co_exp 参数
        x = self.attention_layer(x, g, gene, co_exp)
        f = self.dense_layers(x, gene, co_exp)
        return f


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)