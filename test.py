import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Cargar TU dataset
df = pd.read_csv('FDIC_data.csv')

# Filtrar solo para visualizar promedios por año
df['year'] = pd.to_datetime(df['date']).dt.year
yearly_stats = df.groupby(['year', 'Failure'])['NI_to_TA'].mean().reset_index()

# Gráfica
plt.figure(figsize=(12, 6))
sns.lineplot(data=yearly_stats, x='year', y='NI_to_TA', hue='Failure', style='Failure', markers=True)
plt.title('La Señal de Muerte: Rentabilidad (ROA) de Bancos Sanos vs. Quebrados')
plt.ylabel('Retorno sobre Activos (NI_to_TA)')
plt.axvline(x=2008, color='r', linestyle='--', alpha=0.5, label='Crisis 2008')
plt.legend(title='¿Quebró en 1 año?')
plt.grid(True, alpha=0.3)
plt.show()