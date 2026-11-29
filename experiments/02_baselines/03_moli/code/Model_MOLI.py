import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool


class MOLI(nn.Module):
    def __init__(self, drug_in_channels, cell_in_channels, hidden_dim=256):
        super(MOLI, self).__init__()

        # ----------------------------------------
        # 1. 药物分支 (Drug Branch - Pure MLP)
        # 不使用图卷积，直接池化后接 MLP
        # ----------------------------------------
        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_in_channels, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )

        # ----------------------------------------
        # 2. 细胞分支 (Cell Branch - Pure MLP)
        # ----------------------------------------
        self.cell_encoder = nn.Sequential(
            nn.Linear(cell_in_channels, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, hidden_dim),
            nn.ReLU()
        )

        # ----------------------------------------
        # 3. 融合预测 (Fusion - Pure MLP)
        # ----------------------------------------
        self.predict_fc = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, data):
        # --- Drug Branch ---
        x, batch = data.x, data.batch

        # [核心] 不做卷积，直接全局平均池化
        # 这就相当于把药物看作一堆原子的平均值，忽略了结构
        drug_vec = global_mean_pool(x, batch)

        drug_feat = self.drug_encoder(drug_vec)

        # --- Cell Branch ---
        cell_input = data.GEF
        cell_feat = self.cell_encoder(cell_input)

        # --- Fusion ---
        combined = torch.cat((drug_feat, cell_feat), dim=1)
        output = self.predict_fc(combined)

        return output