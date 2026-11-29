import sys
from pathlib import Path

PROJECT_ROOT = next(
    path for path in Path(__file__).resolve().parents
    if (path / "PROJECT_ROOT").exists()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.project_paths import GDSC_DATA_DIR, experiment_results_dir

import joblib
import numpy as np
import pandas as pd
import networkx as nx
from node2vec import Node2Vec
import os
import time

# ==========================================
# 1. 训练参数配置 (控制台输出核心关注点)
# ==========================================
EMBEDDING_DIM = 512  # 维度：必须与模型输入一致 (原文献为512)
CORRELATION_THRESHOLD = 0.6  # 阈值：决定了网络的稀疏程度
WINDOW_SIZE = 10  # Node2Vec：上下文窗口大小
WALK_LENGTH = 80  # Node2Vec：游走长度
NUM_WALKS = 10  # Node2Vec：每个节点的游走次数
WORKERS = 4  # 并行线程数

# ==========================================
# 2. 路径设置
# ==========================================
RESULT_DIR = experiment_results_dir(__file__)
RMA_PATH = str(GDSC_DATA_DIR / 'RMA_dict.pkl')
GENE_LIST_PATH = str(GDSC_DATA_DIR / 'gene_list_sel.txt')
SAVE_PATH = str(RESULT_DIR / 'GeneCoExp_dict.pkl')


def print_header():
    print("=" * 60)
    print(f"{'Gene Co-expression Network Construction':^60}")
    print("=" * 60)
    print(f"[*] Embedding Dimension : {EMBEDDING_DIM}")
    print(f"[*] Correlation Threshold: {CORRELATION_THRESHOLD} (Abs Value)")
    print(f"[*] Node2Vec Params     : Window={WINDOW_SIZE}, WalkLen={WALK_LENGTH}, NumWalks={NUM_WALKS}")
    print(f"[*] Workers             : {WORKERS}")
    print(f"[*] Input Data          : {RMA_PATH}")
    print(f"[*] Output Data         : {SAVE_PATH}")
    print("=" * 60 + "\n")


def main():
    print_header()
    start_total = time.time()

    # --- Step 1: 加载数据 ---
    print(f"[Step 1/5] Loading Gene Expression Data...")
    if not os.path.exists(RMA_PATH):
        print(f"Error: Data file not found at {RMA_PATH}")
        return

    RMA_dict = joblib.load(RMA_PATH)
    cells = list(RMA_dict.keys())
    print(f"   >>> Loaded {len(cells)} cell lines.")

    # 尝试加载基因列表以核对
    if os.path.exists(GENE_LIST_PATH):
        with open(GENE_LIST_PATH, 'r') as f:
            gene_list = [line.strip() for line in f]
        print(f"   >>> Target Gene List: {len(gene_list)} genes.")
    else:
        print("   >>> Warning: gene_list_sel.txt not found. Using dimensions from RMA_dict.")

    # 构建矩阵 (Genes x Cells)
    data_matrix = []
    for cell in cells:
        data_matrix.append(RMA_dict[cell])
    data_matrix = np.array(data_matrix).T
    num_genes = data_matrix.shape[0]
    print(f"   >>> Data Matrix Shape: {data_matrix.shape} (Genes x Cells)")

    # --- Step 2: 计算相关性 ---
    print(f"\n[Step 2/5] Calculating Pearson Correlation Matrix...")
    t0 = time.time()
    correlation_matrix = np.corrcoef(data_matrix)
    correlation_matrix = np.nan_to_num(correlation_matrix)
    print(f"   >>> Correlation calculated in {time.time() - t0:.2f}s")

    # --- Step 3: 构建网络 ---
    print(f"\n[Step 3/5] Building NetworkX Graph (Threshold > {CORRELATION_THRESHOLD})...")
    t0 = time.time()
    G = nx.Graph()
    G.add_nodes_from(range(num_genes))

    edge_count = 0
    for i in range(num_genes):
        for j in range(i + 1, num_genes):
            corr = abs(correlation_matrix[i, j])
            if corr > CORRELATION_THRESHOLD:
                G.add_edge(i, j, weight=corr)
                edge_count += 1

    print(f"   >>> Graph Stats: {G.number_of_nodes()} Nodes, {edge_count} Edges")
    print(f"   >>> Graph built in {time.time() - t0:.2f}s")

    if edge_count == 0:
        print("   !!! WARNING: No edges found. Your threshold might be too high.")

    # --- Step 4: 图嵌入 ---
    print(f"\n[Step 4/5] Running Node2Vec (This takes time)...")
    t0 = time.time()
    node2vec = Node2Vec(G, dimensions=EMBEDDING_DIM, walk_length=WALK_LENGTH,
                        num_walks=NUM_WALKS, workers=WORKERS, quiet=False)  # quiet=False 显示进度条

    print("   >>> Fitting model...")
    model = node2vec.fit(window=WINDOW_SIZE, min_count=1, batch_words=4)
    print(f"   >>> Node2Vec finished in {time.time() - t0:.2f}s")

    # --- Step 5: 保存 ---
    print(f"\n[Step 5/5] Saving dictionary to disk...")
    GeneCoExp_dict = dict()
    for i in range(num_genes):
        if str(i) in model.wv:
            GeneCoExp_dict[i] = model.wv[str(i)].tolist()
        else:
            GeneCoExp_dict[i] = [0.0] * EMBEDDING_DIM

    joblib.dump(GeneCoExp_dict, SAVE_PATH)
    print(f"\n[SUCCESS] Data saved to: {SAVE_PATH}")
    print(f"Total Time Elapsed: {time.time() - start_total:.2f}s")


if __name__ == "__main__":
    main()
