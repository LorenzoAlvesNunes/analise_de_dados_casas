# Importa as bibliotecas necessárias
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing

# --- Carregar os Dados ---
# Usando um dataset de exemplo do Scikit-learn
dados_brutos = fetch_california_housing(as_frame=True)
dados = dados_brutos.frame

print("Dados carregados com sucesso!")
print(dados.head())

# --- Análise e Visualização ---
# Exemplo de análise: veja a correlação entre a renda e o valor da casa
correlacao = dados['MedInc'].corr(dados['MedHouseVal'])
print(f"\nCorrelação entre renda média e valor da casa: {correlacao:.2f}")

# Gráfico de dispersão
plt.figure(figsize=(10, 6))
plt.scatter(dados['MedInc'], dados['MedHouseVal'], alpha=0.5)
plt.title('Renda Média vs. Valor da Casa')
plt.xlabel('Renda Média')
plt.ylabel('Valor da Casa')
plt.grid(True)
plt.show()