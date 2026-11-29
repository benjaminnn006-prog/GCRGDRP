import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy import stats

# ==========================================
# 1. 数据准备 (基于你提供的真实Log数据)
# ==========================================
# Baseline (启动时的基准 - 更加公平的对照组)
base_pcc = np.array([0.9273, 0.9264, 0.9279, 0.9263, 0.9273])
base_r2 = np.array([0.8593, 0.8569, 0.8590, 0.8545, 0.8588])

# RegGAN (最终五折结果)
reg_pcc = np.array([0.9321, 0.9310, 0.9320, 0.9305, 0.9312])
reg_r2 = np.array([0.8684, 0.8661, 0.8674, 0.8639, 0.8663])

# ==========================================
# 2. 统计检验 (Paired t-test)
# ==========================================
# 计算 P 值
t_pcc, p_pcc = stats.ttest_rel(reg_pcc, base_pcc)
t_r2, p_r2 = stats.ttest_rel(reg_r2, base_r2)

print("=" * 40)
print(f"统计检验报告 (Paired t-test):")
print(f"PCC P-value: {p_pcc:.10f} {'(***)' if p_pcc < 0.001 else ''}")
print(f"R2  P-value: {p_r2:.10f} {'(***)' if p_r2 < 0.001 else ''}")
print("=" * 40)


# ==========================================
# 3. 绘图函数 (学术风格)
# ==========================================
def plot_significance(ax, data1, data2, label1, label2, title, ylabel, p_val):
    # 整理数据
    df = pd.DataFrame({
        'Model': [label1] * 5 + [label2] * 5,
        'Value': np.concatenate([data1, data2]),
        'Fold': list(range(5)) * 2
    })

    # 配色 (灰色对比红色)
    colors = ["#95a5a6", "#e74c3c"]

    # 1. 画箱线图 (Boxplot)
    sns.boxplot(x='Model', y='Value', data=df, ax=ax, width=0.5,
                palette=colors, showfliers=False, linewidth=1.5, hue='Model', legend=False)

    # 2. 画散点 (Swarmplot)
    sns.swarmplot(x='Model', y='Value', data=df, ax=ax, color=".2", size=7, alpha=0.6)

    # 3. 画配对连线 (灰色虚线) - 证明"每一折都在涨"
    for i in range(5):
        y1 = data1[i]
        y2 = data2[i]
        ax.plot([0, 1], [y1, y2], color='gray', linestyle='--', linewidth=1, alpha=0.5)

    # 4. 添加显著性支架 (Significance Bracket)
    y_max = max(np.max(data1), np.max(data2))
    # 动态调整支架高度
    y_h = (np.max(data1) - np.min(data1)) * 0.1  # 相对高度
    if y_h == 0: y_h = 0.001

    line_y = y_max + y_h * 0.5
    tick_h = y_h * 0.2

    # 画支架线 [左脚, 左顶, 右顶, 右脚]
    ax.plot([0, 0, 1, 1], [line_y, line_y + tick_h, line_y + tick_h, line_y], lw=1.5, c='black')

    # 标注星号
    if p_val < 0.001:
        sig_symbol = "***"
    elif p_val < 0.01:
        sig_symbol = "**"
    elif p_val < 0.05:
        sig_symbol = "*"
    else:
        sig_symbol = "ns"

    ax.text(0.5, line_y + tick_h, f"{sig_symbol}\n(p < 0.001)" if p_val < 0.001 else f"(p={p_val:.4f})",
            ha='center', va='bottom', color='black', fontweight='bold')

    # 美化
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlabel('')
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    # 调整Y轴上限，防止文字被切掉
    ax.set_ylim(bottom=min(np.min(data1), np.min(data2)) - y_h, top=line_y + y_h * 4)


# ==========================================
# 4. 生成画布
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# 左图 PCC
plot_significance(axes[0], base_pcc, reg_pcc,
                  'Baseline', 'RegGAN',
                  'Pearson Correlation (PCC)', 'PCC', p_pcc)

# 右图 R2
plot_significance(axes[1], base_r2, reg_r2,
                  'Baseline', 'RegGAN',
                  'Determination Coeff. ($R^2$)', '$R^2$', p_r2)

plt.tight_layout()
save_path = 'Statistical_Significance_Boxplot.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"✅ 统计显著性图表已保存: {save_path}")
plt.show()