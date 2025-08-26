import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


df = pd.read_csv('rais_anonymized/csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv', encoding='utf-8')

df_clean = df.copy()
df_clean = df_clean.drop(columns=['Unnamed: 0'])
df_clean['bmi'] = pd.to_numeric(df_clean['bmi'], errors='coerce')

df_clean['date'] = pd.to_datetime(df_clean['date'], errors='coerce')
df_clean = df_clean.dropna(subset=['sleep_duration'])

# ---------
df_clean['sleep_duration'] = df_clean['sleep_duration'] / 60000 / 60
print(df_clean['sleep_duration'].describe())



# 1) distribution sleep duration and difference between <30 and >30:

# df_clean['age_group'] = np.where(df_clean['age'] == '<30', '<30', '>30')

# plt.figure(figsize=(10, 5))
# sns.histplot(data=df_clean, x='sleep_duration', hue='age_group', bins=50, kde=False, palette='Set1', alpha=0.5)
# plt.title('Sleep duration distribution by age group')
# plt.xlabel('Sleep duration (minutes)')
# plt.ylabel('Count')
# plt.show()


# 2) correlation between different features:

# correlation_matrix = df[['sleep_duration', 'calories', 'spo2', 'rmssd']].corr()
# sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
# plt.title('Correlation Matrix')
# plt.show()

# sns.pairplot(df, vars=['sleep_duration', 'calories', 'spo2', 'rmssd'], hue='age_group')
# plt.show()


# 3) new features and emissions cleaning

Q1 = df_clean['sleep_duration'].quantile(0.25)
Q3 = df_clean['sleep_duration'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df_filtered = df_clean[(df_clean['sleep_duration'] >= lower) & (df_clean['sleep_duration'] <= upper)]

df_filtered['sleep_x_calories'] = df_filtered['sleep_duration'] * df_filtered['calories']
df_filtered['sleep_x_rmssd'] = df_filtered['sleep_duration'] * df_filtered['rmssd']
df_filtered['spo2_per_hr'] = df_filtered['spo2'] / df_filtered['resting_hr']


# 4) correlation between new features

corr = df_filtered[['sleep_x_calories', 'sleep_x_rmssd', 'spo2_per_hr']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('New Feature Correlation Matrix')
plt.show()

# 5) 
df_filtered['rmssd_per_spo2'] = df_filtered['rmssd'] / df_filtered['spo2']

print(df_filtered['rmssd_per_spo2'].describe()[['min', '50%', 'max']])
