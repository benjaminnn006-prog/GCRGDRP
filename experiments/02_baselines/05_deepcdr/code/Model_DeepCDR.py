import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


# ==========================================
# [核心修复] 手写全局最大池化 (支持 GPU + 梯度安全)
# ==========================================
def custom_global_max_pool(x, batch):
    """
    使用 PyTorch 原生函数实现的 Global Max Pool。
    修复了之前的 In-place operation 报错问题。
    """
    # 1. 计算 Batch 大小
    batch_size = int(batch.max().item()) + 1
    num_channels = x.size(1)

    # 2. 初始化输出矩阵 (使用极小值填充)
    # out 是一个全新的张量
    out = torch.full((batch_size, num_channels), float('-1e9'),
                     device=x.device, dtype=x.dtype)

    # 3. 扩展索引维度以匹配特征
    index = batch.unsqueeze(1).expand(-1, num_channels)

    # 4. 执行 Scatter Reduce (In-place)
    # 注意：这一步 In-place 是允许的，因为它是在计算图中创建版本1
    out = out.scatter_reduce_(0, index, x, reduce='amax', include_self=True)

    # 5. [关键修复点] 处理空值
    # 错误写法: out[out == float('-1e9')] = 0  <-- In-place 修改，会打断梯度
    # 正确写法: 使用 torch.where 创建一个新张量，保留原 out 供梯度计算使用
    mask = (out == float('-1e9'))
    out = torch.where(mask, torch.zeros_like(out), out)

    return out


class DeepCDR(nn.Module):
    def __init__(self, drug_in_channels, cell_in_channels, hidden_dim=256):
        super(DeepCDR, self).__init__()

        # ----------------------------------------
        # 1. 药物特征提取 (Drug Branch - GCN)
        # ----------------------------------------
        self.drug_conv1 = GCNConv(drug_in_channels, hidden_dim)
        self.drug_conv2 = GCNConv(hidden_dim, hidden_dim * 2)
        self.drug_conv3 = GCNConv(hidden_dim * 2, hidden_dim * 4)

        self.drug_fc = nn.Sequential(
            nn.Linear(hidden_dim * 4, 1024),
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
            nn.Linear(512, 1)  # 输出 IC50
        )

    def forward(self, data):
        # Drug
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # GCN 卷积
        x = F.relu(self.drug_conv1(x, edge_index))
        x = F.relu(self.drug_conv2(x, edge_index))
        x = F.relu(self.drug_conv3(x, edge_index))

        # 使用修复后的池化函数
        x = custom_global_max_pool(x, batch)

        drug_feat = self.drug_fc(x)

        # Cell
        cell_input = data.GEF
        cell_feat = self.cell_fc(cell_input)

        # Fusion
        combined = torch.cat((drug_feat, cell_feat), dim=1)
        output = self.predict_fc(combined)

        return output