import matplotlib.pyplot as plt
import numpy as np

# Wang et al. (2024) Baselines vs Your Results
metrics = ['MBPP (Coding)', 'GSM8K (Math)']
wang_scores = [57.8, 80.0]   # Best reported in paper
our_scores = [88.3, 98.3]    # Your final results

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 6))
rects1 = ax.bar(x - width/2, wang_scores, width, label='MiPS (Wang et al. 2024)', color='#95a5a6')
rects2 = ax.bar(x + width/2, our_scores, width, label='Ours (Self-Refine)', color='#2ecc71')

ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Active Self-Refine vs. Passive MiPS', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=12)
ax.legend()
ax.set_ylim(0, 110)

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=300)
print("Generated 'accuracy_comparison.png'")


methods = ['MiPS (Selection)', 'Self-Refine (Correction)']
calls = [32, 2.5]  # 32 samples vs avg 2.5 refinements

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(methods, calls, color=['#e74c3c', '#3498db'])

ax.set_xlabel('Model Calls per Problem (Lower is Better)', fontsize=12)
ax.set_title('Computational Efficiency', fontsize=14, fontweight='bold')

for i, v in enumerate(calls):
    ax.text(v + 0.5, i, str(v), color='black', fontweight='bold', va='center')

plt.tight_layout()
plt.savefig('efficiency_comparison.png', dpi=300)
print("Generated 'efficiency_comparison.png'")

conditions = ['Paper Baseline', 'Ours (Raw)', 'Ours (+Context)']
scores = [57.8, 40.0, 88.3]
colors = ['#95a5a6', '#e74c3c', '#2ecc71']

fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.bar(conditions, scores, color=colors, width=0.6)

ax.axhline(y=57.8, color='gray', linestyle='--', alpha=0.7, label='SOTA Baseline')

ax.set_ylabel('Accuracy on MBPP (%)', fontsize=12)
ax.set_title('Ablation Study: Impact of Context Injection', fontsize=14, fontweight='bold')
ax.set_ylim(0, 100)

for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 1,
            f'{height}%', ha='center', va='bottom', fontweight='bold')

plt.legend()
plt.tight_layout()
plt.savefig('ablation_study.png', dpi=300)
print("Generated 'ablation_study.png'")

labels = ['MBPP Performance']
zero_shot = [40.0]
recovered = [48.3] 
failed = [11.7]

fig, ax = plt.subplots(figsize=(6, 6))
width = 0.5

# Stacked bars
p1 = ax.bar(labels, zero_shot, width, label='Passed Immediately', color='#3498db')
p2 = ax.bar(labels, recovered, width, bottom=zero_shot, label='Fixed by Context & Loop', color='#f1c40f')
p3 = ax.bar(labels, failed, width, bottom=np.array(zero_shot)+np.array(recovered), label='Failed', color='#e74c3c')

ax.set_ylabel('Percentage of Tasks', fontsize=12)
ax.set_title('Impact of Pipeline Improvements', fontsize=14, fontweight='bold')
ax.legend(loc='upper right')

# Add labels inside the bars
ax.bar_label(p1, label_type='center', color='white', fmt='%.1f%%', fontweight='bold')
ax.bar_label(p2, label_type='center', color='black', fmt='%.1f%%', fontweight='bold')
# Label the failure bar only if it's big enough, otherwise label above
ax.bar_label(p3, label_type='center', color='white', fmt='%.1f%%', fontweight='bold')

plt.tight_layout()
plt.savefig('success_breakdown.png', dpi=300)
print("Generated 'success_breakdown.png'")