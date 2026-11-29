import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool

from Model_DAE import ldim

features_dim_gene = ldim
features_dim_coexp = 512


class GatedFusionLayer(nn.Module):
    def __init__(self):
        super(GatedFusionLayer, self).__init__()
        self.fc_layer_gene = nn.Linear(features_dim_gene, 768)
        self.fc_layer_coexp = nn.Linear(features_dim_coexp, 768)
        self.gate_mlp = nn.Sequential(
            nn.Linear(768 * 3, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 3),
        )

    def forward(self, x, g, gene, co_exp):
        drug_feat = global_mean_pool(x, g.batch)
        gene_feat = F.relu(self.fc_layer_gene(gene))
        coexp_feat = F.relu(self.fc_layer_coexp(co_exp))

        gate_input = torch.cat([drug_feat, gene_feat, coexp_feat], dim=1)
        gate_scores = torch.softmax(self.gate_mlp(gate_input), dim=1)

        drug_gate = gate_scores[:, 0:1]
        gene_gate = gate_scores[:, 1:2]
        coexp_gate = gate_scores[:, 2:3]
        fused = drug_gate * drug_feat + gene_gate * gene_feat + coexp_gate * coexp_feat
        return fused, gate_scores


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
            nn.Linear(fc_layer_dim[4], fc_layer_dim[5]),
        )
        self.dropout_layers = torch.nn.ModuleList(
            [nn.Dropout(p=dropout_rate) for _ in range(fc_layer_num)]
        )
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
        self.fusion_layer = GatedFusionLayer()
        self.dense_layers = DenseLayers(heads, fc_layer_num, fc_layer_dim, dropout_rate)

    def forward(self, x, g, gene, co_exp):
        fused, gate_scores = self.fusion_layer(x, g, gene, co_exp)
        pred, feature = self.dense_layers(fused, gene, co_exp)
        return pred, feature, gate_scores


class Discriminator(nn.Module):
    def __init__(self, feature_dim=128):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(feature_dim + 1, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, feature, ic50):
        if ic50.dim() == 1:
            ic50 = ic50.unsqueeze(1)
        x = torch.cat([feature, ic50], dim=1)
        validity = self.model(x)
        return validity
