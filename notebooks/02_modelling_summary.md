# Sprint 2 — Modelos de Previsão de Saldos Bancários (Resumo de Modelação)

Este documento resume a metodologia, pressupostos, experiências empíricas e resultados obtidos no notebook `02_modelling.ipynb`, articulando as decisões com os diagnósticos e a preparação de dados desenvolvida no `01_data_preparation.ipynb`.

---

## 1. Enquadramento e Ligação com o Sprint 1

No **Sprint 1** (`01_data_preparation.ipynb`), a experiência do *Oracle* revelou a causa-raiz da fragilidade dos baselines:
* O erro astronómico do modelo ingénuo (**~736% de MAPE oficial**) resultava, em **~95%**, de errar o **nível de saldo** nas contas perto de zero ou a descoberto. Se um oráculo fornecesse apenas o nível médio correto para essas contas, o MAPE caía imediatamente para ~43%.
* O EDA fundamentou uma segmentação baseada em regras em **4 perfis comportamentais**:
  1. *Near-zero / Overdraft* (~39% das contas): contas que vivem perto de zero ou alternam sinal;
  2. *Stable positive* (~28% das contas): contas com saldo sempre positivo e baixo coeficiente de variação ($CV < 0.5$);
  3. *Volatile positive* (~33% das contas): contas positivas com flutuações e choques frequentes ($CV \ge 0.5$);
  4. *Dormant* (~0.2% das contas): contas inativas com atividade inferior a 5% dos dias nos últimos 365 dias (`0` contas nos folds de validação do `medium`, `1` conta no histórico completo do Sprint 1).

No **Sprint 2** (`02_modelling.ipynb`), a estratégia consistiu em desenhar uma **pipeline modular e especializada por segmento**, começando por resolver o "problema de nível" nas contas críticas e só depois modelar a dinâmica temporal (sazonalidade e tendências).

---

## 2. Métrica Oficial e a Regra de Decisão Multi-métrica

### A Métrica Oficial e o Efeito Denominador
A métrica de avaliação da competição é o **MAPE corrigido**:
$$\text{MAPE} = \frac{1}{N}\sum_{t=1}^N \frac{|A_t - F_t|}{|A_t| + 1.0\text{ \euro}}$$

* **Justificação do offset de 1.0 €:** O offset no denominador evita divisões por zero nas contas a descoberto ou zeradas, mas mantém uma assimetria severa: se o saldo real $A_t = 0.50\text{ \euro}$, qualquer previsão $F_t > 3\text{ \euro}$ gera erros de 100% a 1000%+, enquanto subestimar está limitado a $\le 100\%$.

### As Métricas de Guarda (*Companion Guards*)
Para evitar a "armadilha da métrica" (em que um modelo melhora o MAPE oficial sacrificando a precisão no negócio real), foram instituídas três métricas complementares:
1. **Mediana do MAPE por conta (*Typical Account*):** Mede o erro sentido pelo cliente mediano, impedindo que a decisão seja dominada por meia dúzia de contas anómalas.
2. **MAPE em $|A_t| \ge 100\text{ \euro}$:** Garante que a performance em contas com valor económico real não é prejudicada para sobreotimizar contas de cêntimos.
3. **WAPE ($\frac{\sum |A_t - F_t|}{\sum |A_t|}$):** Avalia o erro ponderado em euros absolutos.

> **Regra de Decisão:** Um modelo candidato só é aprovado se **reduzir o MAPE oficial sem degradar a mediana típica nem o MAPE dos saldos $\ge 100\text{ \euro}$** nos mesmos folds de validação cruzada temporal.

### A Realidade dos Outliers Extremos
No fold 1, uma única conta no segmento estável sofreu uma quebra abrupta e imprevisível de **134.000 € para 2 €**. Isso sozinho adicionou **~100 pontos percentuais** ao MAPE médio daquele fold.
* **Justificação:** Os modelos são reportados com "todas as contas" e "sem o principal outlier", garantindo transparência estatística sem deixar que um único evento exógeno distorça a escolha algorítmica.

---

## 3. Modelização por Segmento: Estratégias, Pressupostos e Justificações

### Segmento 1: Near-Zero / Overdraft (~39% da base)

* **Pressuposto 1: O "Zero Floor" (Prever sempre 0):** Prever $F_t = 0$ resulta num erro máximo por observação de $\frac{|A_t - 0|}{|A_t| + 1} < 100\%$. Dado o risco assimétrico do MAPE, prever 0 estabelece uma barreira de referência fortíssima (**97.0% de MAPE oficial**). Nenhum valor constante diferente de zero consegue bater esta marca por mais de ~1 ponto percentual.
* **Pressuposto 2: Rejeição do Modelo em Duas Etapas (*Hurdle Model*):** Um classificador LightGBM (sinal) + regressor (magnitude) obteve **113.6% de MAPE**, significativamente pior do que a simples mediana ponderada (104.3%). O classificador não extraiu sinal adicional além da frequência histórica de dias positivos, gerando ruído e sobreajuste.
* **Pressuposto 3: Perfil de Calendário com Gating (Vencedor):** A maioria das contas com saldo perto de zero tem movimentos em dias de pagamento ou despesas fixas. Calcula-se a mediana ponderada histórica para cada dia do mês ($1 \dots 31$), aplicando um filtro de consistência de sinal ($q=0.9$): se a conta não tiver sinal positivo consistente no passado para aquele dia do mês, a previsão colapsa para zero. Bateu o "Zero Floor" em todos os 5 folds (**93.8% de MAPE**).
* **Pressuposto 4: Guardas de Nível:** O perfil é truncado ao intervalo dos últimos 30 dias e forçado a zero se a mediana dos últimos 7 dias divergir significativamente da mediana anual, prevenindo aplicar perfis desatualizados após quebras estruturais de liquidez.

### Segmento 2: Stable Positive (~28% da base)

* **Pressuposto 1: O Filtro Preventivo de 20% (*Warning Flag*):** Contas com $CV < 0.5$ eram classificadas como estáveis no Sprint 1, mas ~25 contas por fold esvaziavam a conta no horizonte de teste. Adicionou-se uma regra de segurança: se $\min(\text{último ano}) < 0.20 \times \text{mediana}$, a conta é reclassificada preventivamente para o segmento *Near-Zero*. Capturou **80% das quedas**, reduzindo o MAPE das contas estáveis de **9.2% para 7.7%**.
* **Pressuposto 2: Séries Temporais Clássicas (AutoARIMA vs. AutoETS):** Ajuste individual de modelos univariados com base nos últimos 365 dias.
* **Pressuposto 3: Rejeição da Sazonalidade Semanal ($s=7$):** O AutoARIMA não-sazonal bateu o sazonal (**15.9% vs. 16.3%** sem outlier; **7.1% vs. 7.5%** na mediana típica). Forçar um ciclo semanal rígido de 7 dias em séries bancárias introduziu parâmetros desnecessários que não compensaram fora da amostra.

### Segmento 3: Volatile Positive (~33% da base)

* **Pressuposto 1: Modelo Global Gradient Boosting (LightGBM):** Séries com choques irregulares beneficiam de um modelo transversal global treinado em todas as contas, prevendo desvios normalizados em relação à mediana recente de 30 dias: $y_t = \frac{A_t - \text{median}_{30}}{\text{typical}_{90}}$, em que $\text{typical}_{90} = \max(\text{median}(|B_{90}|), 1\text{ \euro})$ é a mediana do saldo absoluto nos últimos 90 dias.
* **Pressuposto 2: Função de Perda Ponderada (*MAPE-Weighted L1 Loss*):**
  * Perda L2 (MSE): **115.1%** de MAPE;
  * Perda L1 simples (MAE): **173.0%** de MAPE;
  * **Perda L1 ponderada ($w_i = \frac{1}{|A_t| + 1}$):** **93.0%** de MAPE.
  A ponderação pelo inverso do nível alinha o gradiente com o impacto percentual real no saldo.
* **Pressuposto 3: Zeramento de Previsões Baixas (*Zeroing Small Forecasts*):** Se a previsão cair abaixo de um limiar $c \times \text{típico}$, força-se a zero. Reduziu o MAPE oficial de **93.0% para 89.3%**.
* **Pressuposto 4: Rejeição do `tsfresh`:** 30 features automáticas aumentaram o tempo em 10 minutos sem benefício no erro (**99.3% vs. 97.7%**).

### Segmento 4: Dormant (~0.2% da base)
* **Pressuposto:** Contas com atividade inferior a 5% nos últimos 365 dias (`0` contas nos folds do `medium`). Previsão Ingénua plana (último valor observado).

---

## 4. Registo de Decisões do Sprint 2 (`02_decision_log.csv`)

| ID | Segmento | Hipótese / Experiência | Resultado | Decisão |
| :--- | :--- | :--- | :--- | :--- |
| **D01** | Near-Zero | "Zero Floor" vs. Nível Constante | 0 é limite inferior (97.0% MAPE) | **Aprovado** como benchmark do segmento |
| **D02** | Near-Zero | Hurdle Model (LightGBM Sinal + Tamanho) | 113.6% MAPE vs. 104.3% Mediana Ponderada | **Rejeitado** (sem sinal adicional, gera ruído) |
| **D03** | Near-Zero | Perfil de Calendário com Gating | 93.8% MAPE (bate o piso de zero) | **Aprovado** para o segmento |
| **D04** | Stable | Alerta Preventivo de Queda (20% Min/Med) | Reduz erro de 9.2% para 7.7% | **Aprovado** na segmentação |
| **D05** | Stable | AutoARIMA vs. AutoETS vs. Sazonalidade | ARIMA não-sazonal vence (15.9% vs. 16.9% ingénuo) | **Aprovado** para o segmento |
| **D06** | Volatile | Função de Perda Personalizada LightGBM | L1 Ponderada (93.0%) esmaga L2 (115%) e L1 (173%) | **Aprovado** |
| **D07** | Volatile | Tuning de Complexidade de Árvores | `num_leaves=15` ótimo vs. 7 e 31 | **Aprovado** |
| **D08** | Volatile | Zeramento de Previsões Baixas | Baixa erro de 93.0% para 89.3% | **Aprovado** |
| **D09** | Volatile | Features Automáticas `tsfresh` | 99.3% vs. 97.7% (+10 min treino) | **Rejeitado** |
| **D10** | Pipeline | Pipeline Integrada vs. Baseline Ingénuo | **463.9% vs. 735.8%** oficial; **68.6% vs. 320.5%** s/ outlier; mediana **72.4% vs. 68.1%** | **Aceite apenas contra a previsão zero** (sem outlier); não aceite contra o último saldo na mediana típica |
| **D11** | Pipeline | Seleção por Conta em Janela Interna | 471% vs. 464% oficial (sobreajustou) | **Rejeitado** pela regra de decisão estrita |

---

## 5. Comparação de Resultados Finais

| Métrica | Baseline Ingénuo (Sprint 1) | Pipeline Especializada (Sprint 2) | Ganho Relativo / Impacto |
| :--- | :---: | :---: | :---: |
| **MAPE Oficial (Média 5 Folds)** | **735.8%** | **463.9%** | **-271.9 p.p.** (Melhoria substancial) |
| **MAPE Oficial (sem Outlier Top)** | **320.5%** | **68.6%** | **-251.9 p.p.** |
| **Mediana Típica por Conta** | **68.1%** | **72.4%** | **+4.3 p.p.** (Piora na mediana global; razão da não aceitação contra *last balance*) |
| **MAPE em Saldos $\ge 100\text{ \euro}$** | **88.3%** | **55.5%** | **-32.8 p.p.** |
| **WAPE (Erro Global em Euros)** | **11.7%** | **17.3%** | **+5.6 p.p.** (Custo em euros de otimizar o MAPE perto de zero) |
