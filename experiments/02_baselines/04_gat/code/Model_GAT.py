import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool


class GATNet(nn.Module):
    def __init__(self, drug_in_channels, cell_in_channels, hidden_dim=256, heads=2):
        super(GATNet, self).__init__()

        # ----------------------------------------
        # 1. 药物特征提取 (Drug Branch - GAT)
        # GAT 核心：使用 Multi-head Attention
        # ----------------------------------------

        # Layer 1: 输入 -> hidden_dim
        # GATConv 输出维度是 heads * out_channels
        self.gat1 = GATConv(drug_in_channels, hidden_dim, heads=heads, dropout=0.1)

        # Layer 2: 上一层输出 -> hidden_dim
        # 输入维度需要乘以 heads (因为上一层拼接了多头结果)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=0.1)

        # 药物分支全连接层
        self.drug_fc = nn.Sequential(
            nn.Linear(hidden_dim * heads, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 256),
            nn.ReLU()
        )

        # ----------------------------------------
        # 2. 细胞特征提取 (Cell Branch - MLP)
        # ----------------------------------------
        self.cell_fc = nn.Sequential(
            nn.Linear(cell_in_channels, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU()
        )

        # ----------------------------------------
        # 3. 融合预测 (Fusion)
        # ----------------------------------------
        self.predict_fc = nn.Sequential(
            nn.Linear(256 + 256, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 1)
        )

    def forward(self, data):
        # Drug
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # GAT Layer 1
        x = self.gat1(x, edge_index)
        x = F.elu(x)  # GAT 论文推荐使用 ELU 激活函数

        # GAT Layer 2
        x = self.gat2(x, edge_index)
        x = F.elu(x)

        # Pooling: GAT 通常配合 Mean Pooling (平均池化)
        x = global_mean_pool(x, batch)

        drug_feat = self.drug_fc(x)

        # Cell
        cell_input = data.GEF
        cell_feat = self.cell_fc(cell_input)

        # Fusion
        combined = torch.cat((drug_feat, cell_feat), dim=1)
        output = self.predict_fc(combined)

        return output