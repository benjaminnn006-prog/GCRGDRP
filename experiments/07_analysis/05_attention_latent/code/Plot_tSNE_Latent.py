# 文件位置: Task1/RegGAN_Work/Plot_tSNE_Latent.py
import os
import sys
from pathlib import Path

PROJECT_ROOT = next(
    path for path in Path(__file__).resolve().parents
    if (path / "PROJECT_ROOT").exists()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.project_paths import (
    GDSC_DATA_DIR,
    MAIN_GCMG_RESULTS_DIR,
    experiment_results_dir,
    resolve_latest_run,
)

import matplotlib
matplotlib.use("Agg")
sys.stdout.reconfigure(encoding="utf-8")

# ==========================================
# 0. 环境变量与底层冲突修复 (必须放在最前面)
# ==========================================
# 解决 Windows 环境下 OpenMP 多线程冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 解决 joblib/loky 找不到物理核心的 WinError 2 报错
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # 强制指定核心数，跳过系统底层检测

import torch
import joblib
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# ================= 加入这两行，统一全局字体为 SCI 标配 =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
# ======================================================================

from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch

# ==========================================
# 1. 核心路径配置
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = str(GDSC_DATA_DIR)
OUT_DIR = experiment_results_dir(__file__)

TEST_CSV_PATH = os.path.join(DATASET_DIR, 'lenient_split_test.csv')

GRAPH_DICT_PATH = os.path.join(DATASET_DIR, 'GRAPH_dict.pkl')
MOLGNET_DICT_PATH = os.path.join(DATASET_DIR, 'MolGNet_dict.pkl')
RMA_DICT_PATH = os.path.join(DATASET_DIR, 'RMA_dict.pkl')
GENECOEXP_DICT_PATH = os.path.join(DATASET_DIR, 'GeneCoExp_dict.pkl')

# 👇 指向你的最优模型文件夹 👇
MODEL_RUN_DIR = resolve_latest_run(
    MAIN_GCMG_RESULTS_DIR,
    'Best_RegGAN_Fold*.pkl',
    env_var='GCMG_REGGAN_DIR',
)
MODEL_PATH = str(MODEL_RUN_DIR / 'Best_RegGAN_Fold0.pkl')

print(f"[*] Loading dictionaries from: {DATASET_DIR}")
try:
    from Model_RegGAN import Generator
    from Model_DAE import Encoder
    from Model_GNN import GNN
except ImportError:
    print("❌ Error: Cannot find Model definitions. Make sure you run this in RegGAN_Work folder.")
    exit()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 数据处理与加载逻辑
# ==========================================
print("[*] Loading dictionaries in memory...")
GRAPH_dict = joblib.load(GRAPH_DICT_PATH)
MolGNet_dict = joblib.load(MOLGNET_DICT_PATH)
RMA_dict = joblib.load(RMA_DICT_PATH)
CoExp_dict = joblib.load(GENECOEXP_DICT_PATH)

sample_key = list(RMA_dict.keys())[0]
GENE_DIM = len(RMA_dict[sample_key])

print("[*] Preparing Co-expression features...")
Cells = list(RMA_dict.keys())
GEF = torch.tensor([RMA_dict[c] for c in Cells], dtype=torch.float32)
values, indices = torch.sort(GEF, descending=True)
CoExpF_dict = dict()
gene_add_num = 256

for i in range(len(Cells)):
    k = 0
    feature = torch.zeros(512, dtype=torch.float32)
    for j in range(gene_add_num):
        if j >= indices.shape[1]: break
        # 【核心修复】: 加上 i, 精确提取第 i 个细胞系的第 j 个最高表达基因
        idx = int(indices[i, j])
        if idx in CoExp_dict:
            k += 1
            feature += torch.tensor(CoExp_dict[idx], dtype=torch.float32)
    CoExpF_dict[Cells[i]] = (feature / k).tolist() if k > 0 else feature.tolist()


class TestDataset(Dataset):
    def __init__(self, df):
        self.graphs = []
        for _, row in df.iterrows():
            c, d = str(row.iloc[0]), str(row.iloc[1])
            ic50 = float(row.iloc[-1])
            if d in GRAPH_dict and c in RMA_dict:
                g = GRAPH_dict[d]
                x_feat = MolGNet_dict[d]
                data = Data(x=x_feat, edge_index=g.edge_index, edge_attr=g.edge_attr,
                            GEF=torch.tensor(RMA_dict[c], dtype=torch.float32),
                            CoExp_Ft=torch.tensor(CoExpF_dict[c], dtype=torch.float32),
                            ic50=torch.tensor([ic50], dtype=torch.float32))
                self.graphs.append(data)

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


class CollateFn:
    def __init__(self, follow_batch=None, exclude_keys=None):
        self.follow_batch = follow_batch;
        self.exclude_keys = exclude_keys

    def __call__(self, batch):
        pyg_list = [Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr, ic50=g.ic50) for g in batch]
        pyg_batch = Batch.from_data_list(pyg_list, self.follow_batch, self.exclude_keys)
        GeneFt = torch.stack([g.GEF for g in batch])
        CoExpFt = torch.stack([g.CoExp_Ft for g in batch])
        return pyg_batch, GeneFt, CoExpFt


df_test = pd.read_csv(TEST_CSV_PATH, header=0)
test_loader = DataLoader(TestDataset(df_test), batch_size=64, shuffle=False, collate_fn=CollateFn())

# ==========================================
# 3. 模型特征提取
# ==========================================
encoder = Encoder(GENE_DIM).to(DEVICE)
generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(DEVICE)
gnn = GNN(in_ch=768, out_ch=768).to(DEVICE)

checkpoint = joblib.load(MODEL_PATH)
if isinstance(checkpoint, tuple):
    generator.load_state_dict(checkpoint[1].state_dict())
    encoder.load_state_dict(checkpoint[2].state_dict())
    if len(checkpoint) > 3: gnn.load_state_dict(
        checkpoint[3].state_dict() if hasattr(checkpoint[3], 'state_dict') else checkpoint[3])
else:
    generator.load_state_dict(checkpoint.state_dict())

encoder.eval();
generator.eval();
gnn.eval()

latent_features = []
true_ic50s = []

print(f"[*] Extracting Latent Features from Test Set (Total Batches: {len(test_loader)})...")
with torch.no_grad():
    for pyg_batch, GeneFt, CoExpFt in test_loader:
        pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)

        gene_enc = encoder(GeneFt)
        drug_feat = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)

        # 提取模型的内部特征 feat，而不是最后的单一预测值 p
        _, feat = generator(drug_feat, pyg_batch, gene_enc, CoExpFt)

        latent_features.append(feat.cpu().numpy())
        true_ic50s.append(pyg_batch.ic50.cpu().numpy())

latent_features = np.concatenate(latent_features, axis=0)
true_ic50s = np.concatenate(true_ic50s, axis=0).flatten()

# ==========================================
# 4. t-SNE 降维与高颜值绘图
# ==========================================
print("[*] Running t-SNE reduction (this may take 1-2 minutes)...")
# 设置 t-SNE 参数
tsne = TSNE(n_components=2, perplexity=40, random_state=42, init='pca', learning_rate='auto')
latent_2d = tsne.fit_transform(latent_features)

print("[*] Generating t-SNE Scatter Plot...")
plt.figure(figsize=(9, 7))

# 使用 'Spectral_r' 经典冷暖色调，直观展示 IC50 的高低过渡
scatter = plt.scatter(latent_2d[:, 0], latent_2d[:, 1],
                      c=true_ic50s, cmap='Spectral_r',
                      alpha=0.8, s=15, edgecolors='none')

# 添加颜色条，标明 IC50 的含义
cbar = plt.colorbar(scatter)
cbar.set_label('Measured processed normalized LN IC50', fontsize=12, fontweight='bold', rotation=270, labelpad=20)

plt.title('t-SNE Visualization of Fused Latent Representations', fontsize=16, fontweight='bold', pad=15)
plt.xlabel('t-SNE Dimension 1', fontsize=14, fontweight='bold')
plt.ylabel('t-SNE Dimension 2', fontsize=14, fontweight='bold')
plt.xticks([])  # 隐藏坐标刻度，让图看起来更干净
plt.yticks([])

# 加上漂亮的背景网格线
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()

save_path = str(OUT_DIR / 'Figure_tSNE_Latent.pdf')
plt.savefig(save_path, dpi=300, format='pdf', bbox_inches='tight')
print(f"✅ Plot saved as {save_path}")
plt.show()
