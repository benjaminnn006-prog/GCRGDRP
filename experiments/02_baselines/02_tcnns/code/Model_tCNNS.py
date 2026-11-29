import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch


class tCNNS(nn.Module):
    def __init__(self, drug_in_channels, cell_in_channels, hidden_dim=256):
        super(tCNNS, self).__init__()

        # ----------------------------------------
        # 1. 药物特征提取 (Drug Branch - 1D CNN)
        # 模拟 tCNNS：将药物看作节点序列，忽略边结构，使用一维卷积
        # ----------------------------------------

        # CNN 层需要输入的通道数是 drug_in_channels
        self.conv1 = nn.Conv1d(in_channels=drug_in_channels, out_channels=hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=hidden_dim, out_channels=hidden_dim * 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(in_channels=hidden_dim * 2, out_channels=hidden_dim * 4, kernel_size=3, padding=1)

        # 药物分支全连接层
        self.drug_fc = nn.Sequential(
            nn.Linear(hidden_dim * 4, 1024),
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
        # --- Drug Branch ---
        x, batch = data.x, data.batch

        # [关键步骤] 将图节点转换为 Dense Sequence
        # x_dense shape: [Batch_Size, Max_Num_Nodes, Num_Features]
        # mask shape: [Batch_Size, Max_Num_Nodes] (用于标记真实节点)
        x_dense, mask = to_dense_batch(x, batch)

        # 调整维度以适配 Conv1d: [Batch, Channels, Length]
        # Permute: (B, L, C) -> (B, C, L)
        x_input = x_dense.permute(0, 2, 1)

        # 1D 卷积操作
        x = F.relu(self.conv1(x_input))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Global Max Pooling (在序列长度维度上取最大)
        # x shape: [Batch, Hidden*4, Length] -> [Batch, Hidden*4]
        # 注意：需要考虑 mask，但通常 Max Pool 对 0 填充不敏感 (只要特征有正值)
        x = torch.max(x, dim=2)[0]

        drug_feat = self.drug_fc(x)

        # --- Cell Branch ---
        cell_input = data.GEF
        cell_feat = self.cell_fc(cell_input)

        # --- Fusion ---
        combined = torch.cat((drug_feat, cell_feat), dim=1)
        output = self.predict_fc(combined)

        return output