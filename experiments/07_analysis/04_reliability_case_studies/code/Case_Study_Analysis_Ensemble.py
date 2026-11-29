import pandas as pd
import numpy as np
import joblib
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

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

# ==========================================
# 1. 配置路径
# ==========================================
# [请修改] 你的数据集目录
DATASET_DIR = str(GDSC_DATA_DIR)
# [请修改] RegGAN 结果文件夹 (最新的)
RESULT_DIR = str(resolve_latest_run(
    MAIN_GCMG_RESULTS_DIR,
    'Best_RegGAN_Fold*.pkl',
    env_var='GCMG_REGGAN_DIR',
))
OUT_DIR = experiment_results_dir(__file__)

TEST_CSV = os.path.join(DATASET_DIR, 'lenient_split_test.csv')

# ==========================================
# 2. 读取原始数据 (Ground Truth)
# ==========================================
print("1. 读取原始测试集信息...")
if not os.path.exists(TEST_CSV):
    print(f"!!! Error: 找不到 {TEST_CSV}")
    exit()

df_test = pd.read_csv(TEST_CSV)
# 获取药物名称 (假设第2列是Drug)
drugs = df_test.iloc[:, 1].values

# ==========================================
# 3. 循环读取 5 折模型并取平均 (Ensemble)
# ==========================================
print("2. 正在集成 5 折模型的预测结果 (Ensemble)...")

all_preds = []
y_real = None  # 用来存真实值 (只需存一次)

for fold in range(5):
    model_path = os.path.join(RESULT_DIR, f'Best_RegGAN_Fold{fold}.pkl')

    if not os.path.exists(model_path):
        print(f"   [Warning] Fold {fold} 模型未找到，跳过。")
        continue

    print(f"   -> Loading Fold {fold}...")
    checkpoint = joblib.load(model_path)

    if isinstance(checkpoint, tuple) and len(checkpoint) >= 4:
        data_dict = checkpoint[3]
        # 第一次循环时，保存真实值
        if y_real is None:
            y_real = np.array(data_dict['real'])

        # 保存预测值
        pred = np.array(data_dict['pred'])
        all_preds.append(pred)
    else:
        print(f"   [Error] Fold {fold} 文件结构不对")

if not all_preds:
    print("!!! Error: 没有加载到任何模型数据！")
    exit()

# --- 核心步骤：计算 5 折平均值 ---
# 将列表转为 numpy 矩阵 (5, N)，然后按列取平均
ensemble_pred = np.mean(np.array(all_preds), axis=0)
print(f"   -> 集成完成！共融合了 {len(all_preds)} 个模型。")

# ==========================================
# 4. 数据对齐 (防止 drop_last 导致长度不一致)
# ==========================================
min_len = min(len(drugs), len(y_real), len(ensemble_pred))
if len(drugs) != min_len:
    print("   [Info] 正在对齐数据长度...")

drugs = drugs[:min_len]
y_real = y_real[:min_len]
y_pred = ensemble_pred[:min_len]  # 使用集成后的预测值

# 合并 DataFrame
df = pd.DataFrame({
    'Drug': drugs,
    'Real': y_real,
    'Pred': y_pred
})

# ==========================================
# 5. 寻找明星药物 (Best Case Analysis)
# ==========================================
print("3. 分析各药物预测精度...")
drug_stats = []
unique_drugs = df['Drug'].unique()

for drug in unique_drugs:
    sub = df[df['Drug'] == drug]
    # 筛选：样本数太少的药如果不具备统计意义，建议过滤 (例如 < 15)
    # 如果你想看所有药，可以把 15 改成 0
    if len(sub) < 15: continue

    # 计算 PCC
    if len(sub) > 1:
        pcc, _ = pearsonr(sub['Real'], sub['Pred'])
        rmse = np.sqrt(((sub['Real'] - sub['Pred']) ** 2).mean())
        drug_stats.append({'Drug': drug, 'Count': len(sub), 'PCC': pcc, 'RMSE': rmse})

# 排序
df_stats = pd.DataFrame(drug_stats)
df_stats = df_stats.sort_values(by='PCC', ascending=False)

print("\n" + "=" * 50)
print("🏆 [Ensemble] 预测最准的 Top 5 药物")
print("=" * 50)
print(df_stats.head(5))

# 自动选第一名
best_drug = df_stats.iloc[0]['Drug']
best_pcc = df_stats.iloc[0]['PCC']
print(f"\n[选定明星药物]: {best_drug} (PCC={best_pcc:.4f})")

# ==========================================
# 6. 高级 SCI 顶刊绘图 (Nature Style)
# ==========================================
import matplotlib.pyplot as plt
import seaborn as sns

# 设置全局 SCI 标配字体
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

plot_data = df[df['Drug'] == best_drug]

# 创建高清画布
fig, ax = plt.subplots(figsize=(6.5, 6), dpi=300)

# 计算坐标轴的绝佳边界 (留出一些 buffer)
min_val = min(plot_data['Real'].min(), plot_data['Pred'].min()) - 0.2
max_val = max(plot_data['Real'].max(), plot_data['Pred'].max()) + 0.2

# 1. 绘制对角线 (理想预测线，放置在底层)
ax.plot([min_val, max_val], [min_val, max_val], color='#404040', linestyle='--', linewidth=2, alpha=0.8, label='Ideal Identity', zorder=1)

# 2. 绘制拟合回归带 (使用带有透明度的高级蓝色带)
# ✅ 修复后的新代码：
sns.regplot(x='Real', y='Pred', data=plot_data, scatter=False, ax=ax,
            color='#4DBBD5', line_kws={'linewidth': 2.5, 'label': 'Linear Regression', 'zorder': 2})
# 3. 绘制散点 (使用 Nature 红色，黑色精细描边)
ax.scatter(plot_data['Real'], plot_data['Pred'], color='#E64B35', s=80, alpha=0.85, edgecolor='black', linewidth=0.8, zorder=3, label=f'Cell Lines (N={len(plot_data)})')

# 4. 坐标系与标签美化
ax.set_title(f'Targeted Therapy: {best_drug}', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Empirically Measured $IC_{50}$', fontsize=14, fontweight='bold')
ax.set_ylabel('RegGAN-ResGNN Predicted $IC_{50}$', fontsize=14, fontweight='bold')
ax.tick_params(axis='both', labelsize=12)

# 强制坐标轴为方形等比例，且截断合理范围
ax.set_xlim(min_val, max_val)
ax.set_ylim(min_val, max_val)
ax.set_aspect('equal', adjustable='box')

# 5. 图例与网格
ax.legend(loc='lower right', fontsize=11, frameon=True, edgecolor='black')
ax.grid(True, linestyle='--', alpha=0.5)

# 6. 添加极其专业的文本标注框 (PCC & RMSE)
textstr = f'PCC = {best_pcc:.4f}\nRMSE = {df_stats.iloc[0]["RMSE"]:.4f}'
props = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray')
ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12, fontweight='bold',
        verticalalignment='top', bbox=props)

# 7. 统一边框风格
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_linewidth(1.5)

# 保存为 PDF 矢量图
save_name = str(OUT_DIR / f'CaseStudy_Ensemble_{best_drug}.pdf')
plt.tight_layout()
plt.savefig(save_name, format='pdf', bbox_inches='tight')
print(f"✅ 顶级案例分析图已保存: {save_name}")
plt.show()
