#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# %%

df = pd.read_csv('/home/juan/Documentos/Python/machine_learning_teo_calvo/data/online_shoppers_intention.csv')
pd.set_option('display.max_columns', None)
df.head()
# %%
revenue_by_administrative = pd.crosstab(
    df['Administrative'],
    df['Revenue']
)

ax = revenue_by_administrative.plot(
    kind='bar',
    stacked=True,
    figsize=(10, 6)
)
ax.set_title('Revenue Outcome by Administrative Page Visits')
ax.set_xlabel('Number of Administrative Pages Visited')
ax.set_ylabel('Number of Sessions')
ax.legend(title='Revenue', labels=['No purchase', 'Purchase'])
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
# %%
