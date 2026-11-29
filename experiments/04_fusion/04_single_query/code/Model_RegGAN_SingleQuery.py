import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch

from Model_MHA import MultiHeadAttentionLayer
from Model_DAE import ldim

features_dim_gene = ldim
features_dim_coexp = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SingleQueryAttentionLayer(nn.Module):
    def __init__(self, heads, query_mode="expr"):
        super(SingleQueryAttentionLayer, self).__init__()
        if query_mode not in {"expr", "coexp"}:
            raise ValueError(f"Unsupported query_mode: {query_mode}")
        self.query_mode = query_mode
        self.fc_layer_gene = nn.Linear(features_dim_gene, 768)
        self.fc_layer_coexp = nn.Linear(features_dim_coexp, 768)
        self.attention = MultiHeadAttentionLayer(hid_dim=768, n_heads=1, dropout=0.3, device=DEVICE)

    def forward(self, x, g, gene, co_exp):
        gene = F.relu(self.fc_layer_gene(gene))
        co_exp = F.relu(self.fc_layer_coexp(co_exp))
        dense_x, dense_mask = to_dense_batch(x, g.batch)

        if self.query_mode == "expr":
            query = torch.unsqueeze(gene, 1)
        else:
            query = torch.unsqueeze(co_exp, 1)

        key = dense_x
        value = dense_x
        mask = torch.unsqueeze(torch.unsqueeze(dense_mask, 1), 1)
        x_att, attention = self.attention(query, key, value, mask)
        x_out = torch.squeeze(x_att, 1)
        return x_out, attention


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
    def __init__(self, embedding_dim, heads, fc_layer_num, fc_layer_dim, dropout_rate, query_mode="expr"):
        super(Generator, self).__init__()
        self.attention_layer = SingleQueryAttentionLayer(heads, query_mode=query_mode)
        self.dense_layers = DenseLayers(heads, fc_layer_num, fc_layer_dim, dropout_rate)

    def forward(self, x, g, gene, co_exp):
        x, attention = self.attention_layer(x, g, gene, co_exp)
        pred, feature = self.dense_layers(x, gene, co_exp)
        return pred, feature, attention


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
        if ic50.dim() == 1:
            ic50 = ic50.unsqueeze(1)
        x = torch.cat([feature, ic50], dim=1)
        validity = self.model(x)
        return validity
