import matplotlib.pyplot as plt
import numpy as np

# 1. 全局字体与 SCI 标配 (保持统一)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

# 2. 你的真实实测数据
lambdas = ['0.001', '0.005', '0.01', '0.05', '0.1', '0.5', '1.0', '5.0']
pcc_scores = [0.93387, 0.93396, 0.93383, 0.93392, 0.93385, 0.93442, 0.93446, 0.93177]
baseline_pcc = 0.9270  # w/o Adv 的 Fold 0 基准值

x = np.arange(len(lambdas))

# 3. 创建高清画布
fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)

# 4. 绘制基线 (红色虚线)
ax.axhline(y=baseline_pcc, color='#E64B35', linestyle='--', linewidth=2, label='Baseline (w/o Adv)')
# 添加基线文字说明
ax.text(x[-1]-0.5, baseline_pcc + 0.0003, 'Baseline = 0.9270', color='#E64B35', fontsize=11, fontweight='bold', ha='right')

# 5. 绘制敏感性折线 (带阴影点, Nature蓝)
ax.plot(x, pcc_scores, marker='o', markersize=8, linestyle='-', linewidth=2.5,
         color='#4DBBD5', label='RegGAN-ResGNN', markeredgecolor='black')

# 6. 设置坐标轴与刻度
ax.set_ylabel('Test PCC (Fold 0)', fontsize=14, fontweight='bold')
ax.set_xlabel(r'Adversarial Weight ($\lambda_{adv}$)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(lambdas, fontsize=12, fontweight='bold')
ax.tick_params(axis='y', labelsize=12)

# Y轴截断：让悬殊差距更加明显
ax.set_ylim(0.925, 0.936)

# 7. 美化网格与图例
ax.legend(loc='upper left', fontsize=12, frameon=True, edgecolor='black', framealpha=1.0)
ax.grid(True, linestyle='--', alpha=0.5)

# 8. 统一边框风格
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_linewidth(1.5)

# 9. 保存高清矢量图
plt.tight_layout()
plt.savefig('Figure_Sensitivity.pdf', format='pdf', bbox_inches='tight')
print("✅ 敏感性分析图已生成: Figure_Sensitivity.pdf")
plt.show()
