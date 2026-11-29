import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv


# ==========================================
# [核心修复] 手写全局加法池化 (Global Add Pooling)
# 彻底避开 torch-scatter 报错，原生支持 GPU
# ==========================================
def custom_global_add_pool(x, batch):
    """
    使用 PyTorch 原生函数实现的 Global Add Pool。
    GraphDRP 通常使用 Sum Pooling 或 Mean Pooling。
    """
    batch_size = int(batch.max().item()) + 1
    num_channels = x.size(1)

    # 初始化全0矩阵
    out = torch.zeros((batch_size, num_channels),
                      device=x.device, dtype=x.dtype)

    # 扩展索引
    index = batch.unsqueeze(1).expand(-1, num_channels)

    # 使用 scatter_add_ (PyTorch 原生支持，非 In-place 安全写法)
    # 注意：scatter_add_ 是原地的，但在 leaf variable 上通常没事。
    # 为了绝对安全，我们拷贝一下 out
    res = out.scatter_add_(0, index, x)

    return res


class GraphDRP(nn.Module):
    def __init__(self, drug_in_channels, cell_in_channels, hidden_dim=256):
        super(GraphDRP, self).__init__()

        # ----------------------------------------
        # 1. 药物特征提取 (Drug Branch - GIN)
        # GraphDRP 核心：GIN (Graph Isomorphism Network)
        # GIN 需要在卷积层内部套一个 MLP
        # ----------------------------------------

        # 第1层 GIN
        self.gin_conv1 = GINConv(
            nn.Sequential(
                nn.Linear(drug_in_channels, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
        )

        # 第2层 GIN
        self.gin_conv2 = GINConv(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
        )

        # 第3层 GIN
        self.gin_conv3 = GINConv(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
        )

        # GIN 输出后的全连接层
        self.drug_fc = nn.Sequential(
            nn.Linear(hidden_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 256),  # 最终药物向量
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
            nn.Linear(512, 256),  # 最终细胞向量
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

        # GIN 卷积序列
        x = self.gin_conv1(x, edge_index)
        x = F.relu(x)

        x = self.gin_conv2(x, edge_index)
        x = F.relu(x)

        x = self.gin_conv3(x, edge_index)
        x = F.relu(x)

        # [修复] 使用自定义的 Add Pool，GraphDRP 偏好加法池化
        x = custom_global_add_pool(x, batch)

        drug_feat = self.drug_fc(x)

        # Cell
        cell_input = data.GEF
        cell_feat = self.cell_fc(cell_input)

        # Fusion
        combined = torch.cat((drug_feat, cell_feat), dim=1)
        output = self.predict_fc(combined)

        return output