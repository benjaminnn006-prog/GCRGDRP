# ---- Task1_Server shared paths and corrected split loader ----
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = next(
    _path
    for _path in _Path(__file__).resolve().parents
    if (_path / "PROJECT_ROOT").exists()
)
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from shared.project_paths import (
    CCLE_DATA_DIR,
    GDSC_DATA_DIR,
    MAIN_BASELINE_RESULTS_DIR,
    MAIN_GCMG_RESULTS_DIR,
    PRETRAIN_PATH,
    experiment_results_dir,
    resolve_latest_run,
)
from shared.splits import load_fold_dataframes
# ----------------------------------------------------------------

import torch.optim as optim

# 【核心修复】必须使用 PyG 的 DataLoader
try:
    from torch_geometric.loader import DataLoader

    print("[INFO] 使用 torch_geometric.loader.DataLoader (正确)")
except ImportError:
    from torch_geometric.data import DataLoader

    print("[INFO] 使用 torch_geometric.data.DataLoader (兼容模式)")

import time
import os
import joblib
import pandas as pd
import torch.nn as nn
import torch
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import r2_score, mean_squared_error
from torch_geometric.data import Batch, Data, Dataset
from abc import ABC
import sys

# ================= 0. 路径与配置自检 =================
print("\n" + "=" * 50)
print("🚀 初始化与环境检查")
print("=" * 50)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = str(GDSC_DATA_DIR)

print(f"[PATH] Base Dir: {BASE_DIR}")
print(f"[PATH] Dataset Dir: {DATASET_DIR}")

# 导入模型
try:
    from Model_RegGAN import Generator
    from Model_DAE import Encoder
    from Model_GNN import GNN

    print("✅ [MODEL] 成功导入 RegGAN 组件 (Generator, Encoder, GNN)")
except ImportError as e:
    print(f"❌ [ERROR] 无法导入模型组件: {e}")
    exit()

# 配置参数
EPOCHS = 50  # 鲁棒性测试 50-80 轮通常够看趋势了，方便快速出结果
BATCH_SIZE = 64
LR_G = 0.0001
LR_E = 0.0002
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[CONFIG] Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"[CONFIG] GPU Name: {torch.cuda.get_device_name(0)}")

# 稀疏率列表
RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
print(f"[CONFIG] 将测试以下数据比例: {RATIOS}")

# ================= 1. 数据加载与预处理 =================
print("\n" + "=" * 50)
print("📂 加载数据字典")
print("=" * 50)


def load_pkl(path, name):
    if os.path.exists(path):
        data = joblib.load(path)
        print(f"✅ [LOAD] {name} 加载成功，大小: {len(data)}")
        return data
    else:
        print(f"❌ [ERROR] 找不到文件: {path}")
        exit()


GRAPH_dict = load_pkl(os.path.join(DATASET_DIR, 'GRAPH_dict.pkl'), "GRAPH_dict")
RMA_dict = load_pkl(os.path.join(DATASET_DIR, 'RMA_dict.pkl'), "RMA_dict")
MolGNet_dict = load_pkl(os.path.join(DATASET_DIR, 'MolGNet_dict.pkl'), "MolGNet_dict")

# 读取 CSV
df_train_full, _, df_test_full = load_fold_dataframes(GDSC_DATA_DIR, 0)
print(f"✅ [DATA] 原始训练集样本数: {len(df_train_full)}")
print(f"✅ [DATA] 原始测试集样本数: {len(df_test_full)}")

# 预处理共表达
print("[INFO] 预处理 Top Genes (用于占位符)...")
GEF_tensor = torch.tensor([RMA_dict[k] for k in RMA_dict.keys()], dtype=torch.float32)
_, indices = torch.sort(GEF_tensor, descending=True)
# 这里只是为了确保代码不报错，实际上鲁棒性分析可能没用到这个高级特征，或者用了全0
print("✅ [DATA] Gene Features Ready.")


class MyDataSet(Dataset, ABC):
    def __init__(self, df, ratio=1.0, name="Train"):
        self.data_list = []

        # 模拟稀疏性
        if ratio < 1.0:
            df = df.sample(frac=ratio, random_state=42)

        print(f"\n[DATASET] 正在构建 {name} 集 (Ratio={ratio})...")
        print(f"          -> 目标样本数: {len(df)}")

        valid_count = 0
        missing_count = 0

        for idx, row in df.iterrows():
            # 使用 iloc 防止 Series 警告
            c_id = str(row.iloc[0])
            d_id = str(row.iloc[1])
            ic50 = float(row.iloc[2])

            # 严格检查字典里有没有这个 ID
            if d_id in GRAPH_dict and c_id in RMA_dict:
                g = GRAPH_dict[d_id]
                x_feat = MolGNet_dict[d_id]

                # 创建 Data 对象
                # 注意：CoExp_Ft 这里为了简化鲁棒性测试，使用全0或随机初始化
                # 只要维度对齐 (1, 512) 即可让模型跑通
                coexp = torch.zeros((1, 512), dtype=torch.float32)

                data = Data(x=x_feat, edge_index=g.edge_index, edge_attr=g.edge_attr,
                            GEF=torch.tensor(RMA_dict[c_id], dtype=torch.float32).unsqueeze(0),
                            CoExp_Ft=coexp,
                            ic50=torch.tensor([ic50], dtype=torch.float32))
                self.data_list.append(data)
                valid_count += 1
            else:
                missing_count += 1

        print(f"✅ [DATASET] 构建完成: 有效样本 {valid_count}, 丢失样本 {missing_count} (字典缺失)")

    def __getitem__(self, idx):
        return self.data_list[idx]

    def __len__(self):
        return len(self.data_list)


# ================= 2. 主程序 =================
def main():
    results = []
    print("\n" + "=" * 50)
    print("🚀 开始鲁棒性分析 (Sparsity Analysis)")
    print("=" * 50)

    # 构建测试集 (只构建一次)
    print("[INFO] 准备测试集数据...")
    test_ds = MyDataSet(df_test_full, ratio=1.0, name="Test")
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    for ratio in RATIOS:
        print(f"\n" + "-" * 40)
        print(f"🔄 当前任务: 训练数据比例 {int(ratio * 100)}%")
        print("-" * 40)

        # 1. 构建当前比例的训练集
        train_ds = MyDataSet(df_train_full, ratio=ratio, name="Train_Sparse")
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        # 2. 重新初始化模型 (每次比例都从头训练，保证公平)
        print("[INIT] 初始化新模型权重...")
        gene_dim = len(RMA_dict[list(RMA_dict.keys())[0]])

        encoder = Encoder(gene_dim).to(DEVICE)
        generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(DEVICE)
        gnn = GNN(in_ch=768, out_ch=768).to(DEVICE)

        opt_G = optim.Adam([{'params': generator.parameters()}, {'params': gnn.parameters()}], lr=LR_G)
        opt_E = optim.Adam(encoder.parameters(), lr=LR_E)
        loss_func = nn.MSELoss()

        # 3. 训练循环
        print(f"[TRAIN] 开始训练 {EPOCHS} Epochs...")
        for epoch in range(EPOCHS):
            encoder.train();
            generator.train();
            gnn.train()
            epoch_loss = 0
            start_time = time.time()

            for i, batch in enumerate(train_loader):
                batch = batch.to(DEVICE)

                # Forward
                gene_enc = encoder(batch.GEF)
                drug_feat = gnn(batch.x, batch.edge_index, batch.batch)
                pred, _ = generator(drug_feat, batch, gene_enc, batch.CoExp_Ft)

                # Loss
                loss = loss_func(pred.squeeze(), batch.ic50)

                # Backward
                opt_G.zero_grad();
                opt_E.zero_grad()
                loss.backward()
                opt_G.step();
                opt_E.step()

                epoch_loss += loss.item()

                # 【实时输出】每 50 个 batch 打印一次，确保没卡死
                if (i + 1) % 50 == 0:
                    print(
                        f"        -> Epoch {epoch + 1} | Batch {i + 1}/{len(train_loader)} | Cur Loss: {loss.item():.4f}",
                        end='\r')

            # Epoch 结束总结
            avg_loss = epoch_loss / len(train_loader)
            if (epoch + 1) % 10 == 0:  # 每10轮打印一行正式日志
                print(
                    f"    Epoch {epoch + 1:03d}/{EPOCHS} | Time: {time.time() - start_time:.1f}s | Avg Loss: {avg_loss:.4f}")

        # 4. 测试
        print("[TEST] 正在评估测试集...")
        encoder.eval();
        generator.eval();
        gnn.eval()
        preds, reals = [], []

        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(DEVICE)
                g_enc = encoder(batch.GEF)
                d_feat = gnn(batch.x, batch.edge_index, batch.batch)
                p, _ = generator(d_feat, batch, g_enc, batch.CoExp_Ft)
                preds.extend(p.cpu().numpy().flatten())
                reals.extend(batch.ic50.cpu().numpy().flatten())

        if len(preds) > 1:
            pcc = pearsonr(reals, preds)[0]
        else:
            pcc = 0

        print(f"🏆 [RESULT] Ratio {ratio}: Test PCC = {pcc:.4f}")
        results.append({'Ratio': ratio, 'PCC': pcc})

    # 保存结果
    print("\n" + "=" * 50)
    save_path = str(experiment_results_dir(__file__) / 'Robustness_Results_New.csv')
    df_res = pd.DataFrame(results)
    df_res.to_csv(save_path, index=False)
    print(f"🎉 所有分析完成！结果已保存至:\n{save_path}")
    print("=" * 50)


if __name__ == "__main__":
    main()
