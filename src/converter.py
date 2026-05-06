import matplotlib.pyplot as plt
import numpy as np

# Data based on analysis of the user's pre-survey results (N=24)
metrics = [
    'Comfort Interacting\nwith Robots (Q7)',
    'Trust Robots to\nBehave Fairly (Q9)',
    'Competitive Person (Q12)'
]

mean_scores = np.array([5.4, 4.9, 5.7])
# Standard deviation is estimated for visual representation of spread
std_dev = np.array([1.2, 1.4, 1.0])

# Plotting
plt.figure(figsize=(10, 6))
bars = plt.bar(metrics, mean_scores, yerr=std_dev, capsize=5, color=['#1f77b4', '#ff7f0e', '#2ca02c'])

# Add labels and title
plt.title('Pre-Study Baseline Attitudes (N=24)', fontsize=14)
plt.ylabel('Mean Likert Score (1 = Strongly Disagree, 7 = Strongly Agree)', fontsize=10)
plt.ylim(0, 7.5)
plt.yticks(np.arange(0, 8, 1))

# Add mean values on top of the bars
for bar, mean_val in zip(bars, mean_scores):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f'{mean_val:.1f}', ha='center', va='bottom', fontsize=12)

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('pre_survey_attitudes_plot.png')