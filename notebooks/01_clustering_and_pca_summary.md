# Sprint 1 — Engenharia de Características, Clustering e PCA (Resumo Detalhado)

Este documento sintetiza a análise técnica do notebook `01_data_preparation.ipynb` (Secções D14 e D14b), focando na génese das **18 variáveis de séries temporais**, na **auditoria dos dados utilizados vs. omissões**, nas **métricas de validação de clustering** e nas **conclusões dos 5 principais componentes da PCA**.

---

## 1. Génese das 18 Variáveis de Clustering

Na secção **D14**, em vez de agrupar clientes por dados demográficos convencionais, construiu-se um vetor de características temporais por conta (inspirado no pacote `tsfeatures` de Rob Hyndman) para capturar o comportamento dinâmico e o perfil de risco de previsão face à métrica oficial da competição:

$$\text{MAPE} = \frac{1}{N}\sum_{t=1}^N \frac{|A_t - F_t|}{|A_t| + 1.0\text{ \euro}}$$

As 18 características distribuem-se por **4 famílias temáticas**:

```mermaid
mindmap
  root((18 Variáveis D14))
    Dependência Temporal
      acf1_level
      acf1_diff
      acf10_diff
      hurst_changes
    Estabilidade e Forma
      stability
      lumpiness
      kurtosis_changes
      longest_flat_spell
      activity
    Distância de Zero e Risco MAPE
      crossing_points
      zero_crossings_per_year
      share_near_zero
      share_negative
      log_cv
    Sazonalidade e Periodicidade
      strength_trend
      strength_weekly
      strength_monthly
      spectral_entropy
```

---

### A. Dependência Temporal e Memória (4 variáveis)

1. **`acf1_level` (Autocorrelação de lag 1 do saldo bruto):**
   * *Cálculo:* Correlação de Pearson entre $x_t$ e $x_{t-1}$.
   * *Justificação:* Avalia a persistência do nível de liquidez. Séries com $\text{ACF}_1 \approx 1$ aproximam-se de passeios aleatórios com elevada inércia, beneficiando de modelos de diferenciação ou *naive*.
2. **`acf1_diff` (Autocorrelação de lag 1 das primeiras diferenças):**
   * *Cálculo:* $\text{Corr}(\Delta x_t, \Delta x_{t-1})$, onde $\Delta x_t = x_t - x_{t-1}$.
   * *Justificação:* Mede o rebate imediato de choques diários. Coeficientes negativos (predominantes na base) indicam reversão à média no dia seguinte.
3. **`acf10_diff` (Intensidade das autocorrelações nos primeiros 10 lags):**
   * *Cálculo:* Soma dos quadrados das autocorrelações das variações: $\sum_{k=1}^{10} \hat{\rho}_k^2(\Delta x)$.
   * *Justificação:* Modela a memória de curto prazo (ordens autorregressivas mais elevadas ou processos de médias móveis).
4. **`hurst_changes` (Expoente de Hurst nas variações diárias):**
   * *Cálculo:* Estimador R/S sobre as diferenças diárias $\Delta x_t$.
   * *Justificação:* Testa a existência de memória longa ($H > 0.5$). O valor empírico abaixo de 0.5 confirmou a ausência de persistência longa, descartando a necessidade de modelos do tipo ARFIMA.

---

### B. Estabilidade e Forma da Distribuição (5 variáveis)

5. **`stability` (Estabilidade temporal do patamar de saldo):**
   * *Cálculo:* Padronização da série ($z_t$), divisão em blocos de 30 dias e cálculo da variância das médias de cada bloco: $\text{Var}_k(\bar{z}_k)$.
   * *Justificação:* Diferencia contas com saldo médio constante daquelas com derivas ou quebras estruturais de longo prazo.
6. **`lumpiness` (Irregularidade aos solavancos da volatilidade):**
   * *Cálculo:* Variância das variâncias dos blocos de 30 dias: $\text{Var}_k(s^2_{z_k})$.
   * *Justificação:* Distingue volatilidade distribuída uniformemente no ano de volatilidade concentrada em meses de choque (ex: amortizações pontuais ou cobrança de impostos).
7. **`kurtosis_changes` (Curtose das variações diárias):**
   * *Cálculo:* Curtose amostral de Fisher sobre $\Delta x_t$.
   * *Justificação:* Mede o peso das caudas. Clientes com curtose muito elevada apresentam raros movimentos de grande amplitude.
8. **`longest_flat_spell` (Período máximo sem alterações de saldo):**
   * *Cálculo:* Máximo de dias consecutivos com $\Delta x_t = 0$.
   * *Justificação:* Chave para identificar contas adormecidas (*dormant*) ou de reserva sem transações correntes.
9. **`activity` (Frequência de movimentação da conta):**
   * *Cálculo:* Percentagem de dias do calendário com variação de saldo ($\Delta x_t \neq 0$).
   * *Justificação:* Separa contas ativas no consumo diário de contas poupança ou estagnadas.

---

### C. Distância de Zero e Risco de MAPE (5 variáveis)

10. **`crossing_points` (Taxa de cruzamento da própria mediana):**
    * *Cálculo:* Fração de dias em que o saldo cruza o patamar da sua mediana histórica.
    * *Justificação:* Mede a ciclicidade e oscilação em torno do centro da distribuição.
11. **`zero_crossings_per_year` (Cruzamentos de zero anualizados):**
    * *Cálculo:* Número de alterações de sinal ($x_t > 0 \leftrightarrow x_t < 0$) normalizado para 365 dias.
    * *Justificação:* O preditor individual mais severo de erro no MAPE corrigido. Contas que alternam frequentemente entre saldo positivo e descoberto penalizam previsões pontuais ingénuas.
12. **`share_near_zero` (Fração de tempo na vizinhança de zero):**
    * *Cálculo:* Proporção de dias com $|x_t| < 10\text{ \euro}$.
    * *Justificação:* Zona de sensibilidade extrema onde pequenos erros absolutos produzem erros percentuais astronómicos.
13. **`share_negative` (Fração de tempo em descoberto bancário):**
    * *Cálculo:* Proporção de dias com $x_t < 0$.
    * *Justificação:* Isola clientes em sobre-endividamento crónico face a depositantes líquidos.
14. **`log_cv` (Logaritmo do Coeficiente de Variação):**
    * *Cálculo:* $\log_{10}(\frac{\sigma}{| \mu | + \epsilon})$.
    * *Justificação:* Mede a variabilidade normalizada pela escala financeira da conta.

---

### D. Sazonalidade e Periodicidade (4 variáveis)

15. **`strength_trend` (Força da componente de tendência MSTL):**
    * *Cálculo:* $\max(0, 1 - \frac{\text{Var}(R_t)}{\text{Var}(T_t + R_t)})$.
    * *Justificação:* Avalia a dominância de uma trajetória ascendente ou descendente sustentada.
16. **`strength_weekly (7)` (Força da sazonalidade semanal):**
    * *Cálculo:* $\max(0, 1 - \frac{\text{Var}(R_t)}{\text{Var}(S_{7,t} + R_t)})$.
    * *Justificação:* Avalia se o cliente apresenta hábitos semanais repetitivos (ex: gastos de fim de semana).
17. **`strength_monthly (30)` (Força da sazonalidade mensal):**
    * *Cálculo:* $\max(0, 1 - \frac{\text{Var}(R_t)}{\text{Var}(S_{30,t} + R_t)})$.
    * *Justificação:* Captura a entrada de salários, pensões e pagamentos fixos recorrentes (rendas, telecomunicações).
18. **`spectral_entropy` (Entropia Espectral de Shannon):**
    * *Cálculo:* Entropia normalizada calculada sobre a densidade espectral do periodograma.
    * *Justificação:* Valores perto de 1 indicam ruído branco puro (imprevisível); valores baixos indicam séries fortemente estruturadas por ciclos regulares.

---

## 2. Auditoria dos Dados Estudados e Pontos de Melhoria

### Conformidade com o EDA Pré-Existente
As 18 variáveis derivam rigorosamente das secções 1 a 13 do notebook:
* Secções 11 e D13: dependência temporal linear e teste de Hurst;
* Secções 3 e 6: quebras de atividade, extremos e caudas pesadas;
* Secções 4, 5 e D12: risco do denominador e contas próximas de zero;
* Secções 9 e D6: decomposição MSTL multissazonal e periodograma.
* **Escalonamento Robusto:** A conversão em *Rank-based Normal Scores* garantiu imunidade aos valores extremos de saldo, permitindo a comparação em escalas estatísticas equivalentes.

### Aspetos Relevantes que Ficaram de Fora (Potenciais Omissões)
1. **Marcadores Explícitos de Calendário Institucional (D2 e D3):**
   * O EDA revelou picos sistemáticos no pagamento de pensões (dias 8 a 10 com antecipação se coincidir com fim de semana) e salários (dias 20 a 25).
   * *Omissão:* A decomposição MSTL mede a energia agregada do ciclo mensal (`strength_monthly`), mas **não existe um indicador binário ou categórico de perfil de pensão/salário**.
2. **Rácio de Atividade Fim de Semana vs. Dia Útil (Secções 3 e 7):**
   * Mais de 95% das contas mantêm o saldo inalterado em sábados, domingos e feriados. A variável `activity` mede uma taxa anual indiferenciada.
3. **Agrupamento de Volatilidade / Efeitos ARCH (Secção 12 e D20):**
   * O teste de Engle comprovou que 25% a 33% das contas possuem dependência não-linear nos resíduos (*volatility clustering*). Essa dinâmica condicional não foi incluída como variável descritiva.
4. **Quebras Estruturais de Regime (D16 — Zivot-Andrews):**
   * Não foram incluídos indicadores sobre quebras de média associadas a eventos exógenos na vida do cliente.
5. **Correlações Cruzadas e Transferências Entre Contas (Secção 14 e D5):**
   * A extração tratou cada conta como um sistema univariado isolado, desconsiderando a rede de transferências espelhadas entre contas da mesma instituição.
6. **Prevenção de Fugas de Informação (*Data Leakage*):**
   * As 18 variáveis de D14 foram extraídas sobre a série temporal completa para fins de caracterização exploratória. Na modelação preditiva (Sprint 2), quaisquer variáveis descritivas devem ser estritamente recalculadas utilizando apenas a janela temporal anterior à data de previsão em cada *fold*.

---

## 3. Métricas de Validação das Alternativas de Clustering (Tabela D14b)

Para garantir que a partição encontrada não era um artefacto acidental de um algoritmo específico, compararam-se diferentes configurações através da função `judge()` no ficheiro `D14b_clustering_alternatives.csv`:

| Métrica | Propósito Metodológico | Critério | Interpretação no Projeto |
| :--- | :--- | :---: | :--- |
| **Silhouette Score** | Avalia a coesão interna vs. separação face aos vizinhos ($[-1, 1]$). | Maior | Mede a nitidez geométrica dos agrupamentos. |
| **Calinski-Harabasz** | Rácio entre a dispersão inter-cluster e a dispersão intra-cluster. | Maior | Premia partições com clusters densos e bem separados. |
| **Davies-Bouldin** | Similaridade média entre cada cluster e o mais próximo. | Menor | Penaliza agrupamentos dispersos com sobreposição. |
| **Estabilidade (ARI Bootstrap)** | Adjusted Rand Index entre 20 subamostras de 80% das contas e a partição total. | Maior ($\approx 1.0$) | Assegura que os clusters são consistentes e imunes a perturbações na amostra. |
| **$\eta^2$ (Dificuldade Explicada)** | Rácio de variância explicada de $\log_{10}(\text{naive MAPE})$. | Maior | **Critério de negócio central:** mede se a partição consegue separar contas fáceis de prever de contas difíceis. |
| *Smallest Group (%)* | Dimensão percentual do menor grupo formado. | Equilibrado | Identifica distorções (ex: o escalonamento robusto obteve silhueta 0.60 apenas por isolar 11% de outliers irrelevantes). |
| *Dimensions Used* | Número de componentes ou variáveis mantidas no espaço de treino. | Parcimonioso | Controla o risco de dimensionalidade excessiva. |

---

## 4. Análise e Conclusões dos 5 Principais Componentes (PCA)

A redução por PCA com retenção de 80% da variância selecionou exatamente **5 componentes principais**, acumulando **80.7% da variância total**:

$$\text{Variância Explicada}: \quad \text{PC1: } 39.3\% \quad|\quad \text{PC2: } 17.6\% \quad|\quad \text{PC3: } 10.1\% \quad|\quad \text{PC4: } 8.2\% \quad|\quad \text{PC5: } 5.6\%$$
$$\text{Cumulativo}: \quad [39.3\%, \; 56.9\%, \; 66.9\%, \; 75.1\%, \; 80.7\%]$$

### Matriz de Pesos (*Loadings*) dos 5 Componentes:

| Variável | PC1 (39.3%) | PC2 (17.6%) | PC3 (10.1%) | PC4 (8.2%) | PC5 (5.6%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `acf1_level` | **+0.35** | +0.06 | +0.15 | +0.15 | -0.12 |
| `strength_trend` | **+0.34** | +0.13 | +0.12 | +0.00 | **-0.28** |
| `stability` | **+0.34** | +0.04 | +0.12 | -0.03 | **-0.33** |
| `hurst_changes` | **+0.28** | **-0.24** | +0.01 | +0.02 | -0.13 |
| `crossing_points` | **-0.31** | +0.01 | -0.11 | +0.18 | +0.02 |
| `log_cv` | **-0.27** | -0.14 | +0.24 | **+0.27** | -0.23 |
| `zero_crossings_per_year`| **-0.26** | -0.03 | +0.20 | **+0.27** | **-0.28** |
| `lumpiness` | **-0.26** | **-0.34** | -0.15 | +0.04 | **+0.28** |
| `share_near_zero` | **-0.25** | -0.04 | **+0.32** | +0.13 | -0.15 |
| `share_negative` | **-0.23** | -0.02 | **+0.27** | +0.16 | -0.24 |
| `strength_monthly (30)`| -0.05 | **+0.50** | -0.02 | +0.06 | +0.12 |
| `strength_weekly (7)` | -0.20 | **+0.24** | -0.16 | **-0.37** | **-0.26** |
| `spectral_entropy` | +0.09 | **-0.50** | -0.03 | -0.05 | -0.14 |
| `kurtosis_changes` | +0.12 | **-0.45** | -0.08 | -0.10 | -0.04 |
| `longest_flat_spell` | -0.07 | -0.06 | **+0.55** | **-0.34** | +0.09 |
| `activity` | -0.01 | +0.01 | **-0.50** | **+0.41** | **-0.35** |
| `acf1_diff` | +0.17 | -0.05 | +0.13 | **+0.44** | **+0.48** |
| `acf10_diff` | -0.21 | -0.13 | -0.19 | **-0.35** | -0.13 |

---

### Conclusões de Negócio e de Modelação para Cada Componente:

#### PC1 (39.3% da variância) — Eixo da Persistência e Distância de Zero vs. Erratismo
* **Pesos Dominantes:** `acf1_level` (+0.35), `strength_trend` (+0.34), `stability` (+0.34) versus `crossing_points` (-0.31), `log_cv` (-0.27), `zero_crossings_per_year` (-0.26), `share_near_zero` (-0.25).
* **Interpretação:** É o eixo estrutural do problema. Discrimina contas patrimoniais com saldos elevados, estáveis e com tendência suave, de contas vulneráveis que cruzam constantemente a mediana e o patamar de zero.
* **Impacto no Sprint 2:** Valida o diagnóstico do *Oracle*: a divisão primária do sistema preditivo deve separar as contas de nível crítico perto de zero das contas positivas clássicas.

#### PC2 (17.6% da variância) — Eixo da Regularidade Cíclica vs. Ruído e Choques Extremos
* **Pesos Dominantes:** `strength_monthly (30)` (+0.50), `strength_weekly (7)` (+0.24) versus `spectral_entropy` (-0.50), `kurtosis_changes` (-0.45), `lumpiness` (-0.34).
* **Interpretação:** Opõe séries com ritmos orçamentais previsíveis (salários/pensões com baixa entropia espectral) a séries caóticas com transações de cauda pesada e variância imprevisível.
* **Impacto no Sprint 2:** Fundamenta o desenho do **Perfil de Calendário com Gating**, explorando a regularidade dos dias do mês nas contas com ciclos mensais nítidos.

#### PC3 (10.1% da variância) — Eixo da Dormência / Inatividade vs. Dinamismo Transacional
* **Pesos Dominantes:** `longest_flat_spell` (+0.55), `share_near_zero` (+0.32) versus `activity` (-0.50).
* **Interpretação:** Mede a inércia transacional. Contrasta contas paradas por longos meses com contas de utilização contínua e frequente.
* **Impacto no Sprint 2:** Justifica a criação de uma regra simples e eficaz para o segmento **Dormant** (previsão ingénua constante do último saldo observado).

#### PC4 (8.2% da variância) — Eixo da Dinâmica Diária de Curto Prazo vs. Sazonalidade Semanal
* **Pesos Dominantes:** `acf1_diff` (+0.44), `activity` (+0.41) versus `strength_weekly` (-0.37), `acf10_diff` (-0.35), `longest_flat_spell` (-0.34).
* **Interpretação:** Isola séries cuja dinâmica diária apresenta inércia consecutiva nas diferenças ($\Delta x_t$), separando-as daquelas que apenas respondem a calendários semanais fixos.
* **Impacto no Sprint 2:** Orienta a seleção de variáveis autorregressivas com *lags* curtos (1 a 7 dias) nos modelos globais de Gradient Boosting (LightGBM).

#### PC5 (5.6% da variância) — Eixo de Volatilidade aos Solavancos (*Lumpiness*)
* **Pesos Dominantes:** `acf1_diff` (+0.48), `lumpiness` (+0.28) versus `activity` (-0.35), `stability` (-0.33), `strength_trend` (-0.28).
* **Interpretação:** Caracteriza séries sem tendência definida, onde a volatilidade ocorre em picos episódicos espaçados por períodos calmos.
* **Impacto no Sprint 2:** Identifica os clientes voláteis que geram maior instabilidade preditiva, sustentando a regra de **zeramento de previsões residuais (*zeroing small forecasts*)** para prevenir penalizações desproporcionadas no MAPE.
