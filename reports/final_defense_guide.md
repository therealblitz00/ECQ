# Guião de Apresentação & Defesa Técnica — Case Study III (Millennium BCP × FEP)

> **Modo de apresentação:** este guião está alinhado secção a secção com o notebook final autocontido [04_final_forecasts.ipynb](../notebooks/04_final_forecasts.ipynb), desenhado para ser apresentado ao vivo sem jargão interno.

---

## 1. Estrutura da Apresentação ao Vivo (~12–15 minutos)

| Bloco | Secção no Notebook | Tempo | O que mostrar no ecrã | Mensagem-chave ("Pitch" para o júri) |
| :--- | :--- | :---: | :--- | :--- |
| **1. Problema & Visão Global** | **Executive Summary** | `1,5 min` | Resumo executivo inicial | "O desafio pede previsões a 30 dias avaliadas por MAPE para apoiar **gestão de risco**, **serviço proativo ao cliente** e **planeamento financeiro**. Mostramos aqui o sistema completo ponta a ponta, validado sem *leakage*." |
| **2. Limpeza & Calendário** | **§1 Setup, Data Audit, and Calendar Repair** | `2 min` | Painel esquerdo de `04_calendar_and_portfolio_overview.png` | "Antes de modelar, detetámos que os rótulos pré-`2022-08-07` estavam deslocados 1 dia (atividade bancária aparecia de terça a sábado) e `2022-08-05` somava dois fechos. Reparámos o erro na fonte e mantivemos os `~1%` NaNs iniciais sem imputação artificial." |
| **3. Diagnóstico & Segmentação** | **§2 Exploratory Diagnostics & Segmentation** | `2 min` | Painel direito de `04_calendar_and_portfolio_overview.png` + fórmula MAPE (`+€1`) | "Os dados são um *random walk* no curto prazo (`99%` estacionários em 1.ªs diferenças), seguem um ciclo mensal *dente-de-serra* (pensões no dia 8 com `~2×` em jul/dez; salários no fim do mês) e são independentes entre contas. Quatro regras de negócio explicam `51,8%` da dificuldade de previsão (vs `34,0%` do *clustering* PCA/k-means)." |
| **4. Estratégia de Modelos & Decisões** | **§§3.1–3.3 Model Selection & Post-Baseline Tests** | `2,5 min` | Tabelas de decisão (`§3.2` e `§3.3`) | "Cada segmento exige um modelo distinto, sempre validado em 4 *folds* de *tuning* com *bootstrap* pareado a 95% (`>= 3/4` folds). O maior salto final veio de modelar **apenas em dias úteis bancários (seg–sex)** com *forward-fill* ao fim de semana: ganhou em **todas** as métricas (`-2,98 p.p.` MAPE, `-4,09 p.p.` mediana, `-€91` MAE)." |
| **5. Validação, Trade-off & Incerteza** | **§5 Historical Validation & Empirical Intervals** | `3 min` | Tabela `benchmark_cmp` + `04_model_evolution_and_overdraft_tradeoff.png` + `04_empirical_interval_coverage.png` | "No *fold* reservado, fora da afinação (`2022-12-02`), baixámos o MAPE oficial de `237,89%` para `75,55%`; na conta típica (`65,42%`) e em euros o último saldo continua melhor (`60,0%`, `€1 243` contra `€2 744`). Mas expusemos uma limitação crucial do MAPE: perto de zero, o modelo prevê `€0` em `80%` dos dias (`21,1%` *recall* de descoberto). Como os resíduos não são normais (`0%` Jarque–Bera, curtose ~99), construímos intervalos empíricos que atingem `74,7%`/`93,8%` de cobertura. O alerta de descoberto a `25%` ainda assinala quase todas as contas perto de zero, por isso não o vendemos como alerta." |
| **6. Produção Jan 2023 & Impacto no Banco** | **§§6–8 Production Run & Business Recommendations** | `2,5 min` | `04_jan2023_portfolio_risk_dashboard.png` + `04_jan2023_forecast_examples.png` | "Entregamos previsões 500×30 para Jan 2023 (pensão de janeiro devidamente prevista para segunda `2023-01-09`), bandas de incerteza 80%/95%, contas drenadas isoladas (`152`, `328`) e `15` alertas de drenagem gradual (`slow_drain_risk`) exclusivos para monitorização de risco." |

---

## 2. Resumo Completo dos Métodos Aplicados (para Defesa Técnica)

### A. Preparação de Dados & Análise Exploratória (EDA)
| Método Aplicado | Por que usámos | O que provou nos dados | Decisão / Impacto no Sistema |
| :--- | :--- | :--- | :--- |
| **Auditoria de convenção de calendário** | Atividade anómala de terça a sábado antes de `2022-08-07` | Rótulos pré-switch registavam fecho de `D-1`; `2022-08-05` somava 2 dias | Deslocação `-1d` + subtração de `2022-08-06`; restaura `0,0%` movimento ao fim de semana |
| **Tabela de calendário PT (`holidays`) + regra dia 8** | Capturar feriados nacionais, fins úteis do mês e subsídios | 40 contas (`8%`) recebem strictly no dia 8/dia útil seguinte (`~2,05×` jul, `~2,08×` dez) | Base exógena determinística (`is_last_2bday`, `is_day8_rule`, `is_extra_month`) até Jan 2023 (`2023-01-09`) |
| **Testes de estacionaridade (`ADF`, `KPSS`, `Zivot–Andrews`)** | Decidir diferenciação (`d`) e tratar quebras de nível | Em nível, `77,2%` não estacionários/conflituosos; em 1.ªs diferenças, **`99,0%` estacionários** | Usar `d = 1` em ARIMA/SARIMAX em vez de previsões estacionárias em nível |
| **MSTL / STL robusta & teste de sobrediferenciação** | Avaliar sazonalidade semanal/mensal vs ruído | STL marcou `~15%` de outliers; diferenciação sazonal `D = 1` aumenta a variância | **Rejeitada** diferenciação sazonal (`D = 0`); mês modelado por fase/regressores |
| **Rácio de Variância (`Lo–MacKinlay`) & `ARCH-LM` / `BDS`** | Testar *random walk* diário, heterocedasticidade e não-linearidade | VR cai de `0,75` (5d) → `0,24` (21d) → `0,13` (63d); `37,5%–43,5%` rejeitam linearidade após AR(5) | Reversão à média no horizonte mensal + dependência não-linear → justifica `LightGBM` nas voláteis |
| **Correlação cruzada (`CCF` pré-branqueada)** | Ver se há dependência conjunta entre contas (VAR) | Correlações cruzadas ao nível do acaso (`mediana lag-0 = 0,005`) | Modelação **independente por conta** + paralelização trivial para `10 000` contas |
| **`PCA` (80% var.) + `k`-means vs. Regras de Domínio** | Validar se *clustering* não supervisionado supera regras | `k`-means (`k=2`) explica **`34,0%`** ($\eta^2$) da dificuldade vs **`51,8%`** das 4 regras | **Adotadas as 4 regras causais** (`dormant`, `near-zero`, `stable positive`, `volatile positive`) |

---

### B. Validação, Métrica e Modelos por Segmento
| Componente | Método & Hiperparâmetros Principais | Racional Científico | Resultado Verificado (4 *Tuning Folds* / Reservado) |
| :--- | :--- | :--- | :--- |
| **Métrica & Validação** | $\text{MAPE} = \frac{100}{n}\sum\frac{\|A-F\|}{\|A\|+€1}$; 4 *tuning folds* + 1 *reserved fold*; *bootstrap* pareado (`1 000` rep.) | Evita divisão por zero (`6` zeros exatos; `2,43%` `\|B\|<€10`), mantém *ranking* idêntico (`€0,5/€1/€5`) e impede *overfitting* | Critério: melhorar MAPE oficial com `IC 95% < 0`, vencer `>= 3/4` folds e não piorar mediana nem `>= €100` |
| **`near-zero / overdraft`** (`~39%`) | Perfil de **mediana ponderada** (`w = 1/(\|B\|+1)`) **alinhado ao *payday*** (`±1bd`), **filtro Hampel reversivo** (`k=6, R<=2`), *gate* de sinal `q`, *range guard* 22d úteis | Perto de zero, errar o sinal faz o MAPE explodir; picos *pass-through* de 1–2 dias distorciam o perfil histórico | Alinhamento: `-0,24 p.p.` (`3/4`); Hampel estrito: `-0,26 p.p.` (`4/4`); dias úteis: `-1,28 p.p.` (`3/4`, `IC [-1,49, -1,08]`). Bate *two-step* e `€0` |
| **`stable positive`** (`CV < 0,3`, `~17%`) | **`SARIMAX`** por conta (`AutoARIMA`, `d=1`, `260` dias úteis + regressores de calendário e janela causal de *payday* + *stability guard*) | Captura persistência de nível e datas exatas de entrada/saída mensal sem ser confundido por fins de semana vazios | Regressores reduzem MAPE do segmento em `-5,49 p.p.` (`IC < 0`); `0` disparos de instabilidade; `CV 0,3` melhora fronteira |
| **`volatile positive`** (`CV >= 0,3`, `~44%`) | **`LightGBM` global** (`objective="l1"`, pesos `typical/(\|A\|+1)` teto `10`, 300 árvores, 15 folhas, `step=11` dias úteis + *zeroing* calibrado) | Aprende padrão não-linear e ciclo mensal comum a toda a carteira onde modelos univariados falham (`89%` vs `243%` Naive) | Com re-indexação útil, reduz mediana global `-2,45 p.p.` e MAE `-€75,10` (`EUR candidate`) |
| **Otimização Transversal** | **Re-indexação em dias úteis bancários (seg–sex) + *forward-fill* ao fim de semana** | Como `0,0%` das transações ocorrem ao fim de semana, remover sáb/dom limpa todos os lags e reduz o horizonte de `30` para `20–22` passos | **`558,91% → 555,93%`** oficial (`IC [-6,64, -0,13]`), mediana **`69,70% → 65,61%`**, `>=€100` **`53,58% → 51,70%`**, MAE **`-€91,0`**. Reservado: `75,55%` / `65,42%` |

---

### C. Anomalias, Risco e Testes Rejeitados com Evidência
| Técnica | Uso no Projeto | Resultado & Justificação |
| :--- | :--- | :--- |
| **`PELT l1` Change Points** (`pen = 5 log n`) | Deteção causal de quebras estruturais (`drained and stopped`) | Substituiu a flag ad-hoc de `20%` (falhava em 3/4 salariais). *Override* para *last balance* em contas drenadas e paradas (`152`, `328`) reduz o erro nesse grupo de **`84,8% → 0,17%`** no reservado. Outros grupos anomalia sem override (`+270,6 p.p.` se substituídos) |
| **Rastreio de tipologias de risco & `IForest/LOF`** | Diagnóstico descritivo de conformidade (6 observáveis + 2 proxies de 14 tipologias) | Detetou `70` *pass-throughs* rápidos (`>= €2,5k, <= 2d`), `6` drenadas, `6` dormentes reativadas, `18` descobertos profundos e `11` proxies de estruturação a `2022-12-01` |
| **Detetor *Mann–Kendall + Theil–Sen*** (`90d`) | Rastreio de **drenagens lentas em rampa** (contas `204`, `349`, `408`) | *Overrides* pioraram MAPE (`+0,44..+4,52 p.p.`); integrado **exclusivamente na tabela de risco** (`15` alertas a `2022-12-31`, `applied_to_point_forecast = False`) |
| **Diagnóstico ARIMA (`Ljung–Box` / `Jarque–Bera`) & Intervalos Empíricos** | Validar pressupostos para quantificação de incerteza | Linearidade capturada (`92,8%` passam `LB(7)`), mas **`0,0%` normais** (`skew 3,74`, `curtose 99,3`). Quantis empíricos normalizados atingem **`74,74%` (80%)** e **`93,75%` (95%)** out-of-sample ; o alerta `P >= 25%` chega a `100%` de *recall* só porque assinala 193 das 198 contas perto de zero (precisão `46,6%`) |
| **Rejeições documentadas** | *Per-account choice*, modelos *two-step*, truncagem ao regime atual, `tsfresh`, `asinh` no LightGBM, *soft-gating* `SARIMAX↔LightGBM` | Todos testados nos 4 *tuning folds* e rejeitados pelo critério estatístico oficial (embora *soft-gating* `all-positive` fique documentado como opção para foco em Euros: `-€216` MAE, `MASE 1,04`) |

---

## 3. Perguntas Prováveis do Júri & Respostas Diretas

1. **"Porque somaram `€1` ao denominador do MAPE? Não estão a distorcer a métrica oficial?"**
   * *Resposta:* Existem 6 saldos exatamente iguais a `€0` e `2,43%` abaixo de `€10`. Sem regularização, o MAPE puro é matematicamente indefinido (`divisão por 0`). O offset `+€1` é transparente, mínimo, e verificámos análise de sensibilidade com `€0,5`, `€1` e `€5`: o **ranking dos modelos não muda**.
2. **"Por que razão o vosso modelo prevê `€0` em ~80% dos dias do segmento `near-zero`? Isso serve ao banco?"**
   * *Resposta:* Sim, e mostramo-lo na secção 5. Com o erro `|A - F| / (|A| + €1)`, prever `€0` custa no máximo cerca de 100% num dia, enquanto prever `€50` num dia em que o saldo é `€2` custa cerca de 1 600%. Por isso a previsão pontual serve para a métrica MAPE, mas não serve para avisar descobertos: só encontra `21,1%` das contas que ficam negativas. O alerta de probabilidade `>= 25%` chega a `100%`, mas só porque assinala 193 das 198 contas perto de zero; acerta em 48% das contas. O sinal mais simples, o último saldo já negativo, acerta em 74,2% (precisão 97,6%). Para avisos ao cliente recomendamos esse sinal e o nível alto (`>= 50%`, precisão 95%).
3. **"Porque é que o MAE em Euros no *fold* reservado (`€2 744`) é superior ao do *Naive* (`€1 243`), se o vosso modelo é melhor?"**
   * *Resposta:* Porque o MAPE e o MAE medem coisas diferentes. O MAPE (`1/(|A|+1)`) dá muito peso às contas pequenas e perto de zero; o MAE é dominado por poucas contas muito grandes (a conta 192 tem 62% do saldo total). Otimizando o MAPE, aceitamos mais erro em euros: em dezembro o nosso MAE é `€2 744` contra `€1 243` do último saldo, e na conta típica o último saldo também ganha (mediana `60,0%` contra `65,4%`). O que ganhamos é o MAPE oficial (`237,9% → 75,6%`) e o MAPE nos saldos `>= €100` (`72,2% → 54,5%`). Se o banco preferir euros, há uma variante testada (LightGBM em todas as contas positivas, `MASE 1,04`), que ainda assim não bate o último saldo em euros.
4. **"Porque não usaram *Deep Learning* (`TFT`, `Chronos`) ou *clustering* `k-means` para segmentar?"**
   * *Resposta:* Testámos `PCA + k-means` (e 16 variantes incluindo `tsfresh`) e provámos que explicam menos dificuldade de previsão (`34%` vs `52%` das regras). Quanto a *Deep Learning* / *Foundation Models*, treinam com perdas MSE/quantis simétricas que colidem com a assimetria do MAPE perto de zero e trazem custo computacional elevado sem garantias de ganho em `500` contas; ficam fundamentados como evolução pós-projeto na Secção 8.2.
5. **"Porque rejeitaram a transformação `asinh` e o *soft-gating* se pareciam boas ideias teóricas?"**
   * *Resposta:* Pela disciplina estatística do nosso protocolo de validação. O `asinh` direto baixou o MAPE pontual médio, mas piorou a mediana por conta (`+1,88 p.p.`) e falhou o IC 95% de *bootstrap*; o *soft-gating* melhorou o MAE (`-€216`), mas não melhorou o MAPE oficial. Só promovemos para o pipeline final o que passou com segurança estatística (**dias úteis + *ffill***: `-2,98 p.p.` MAPE, `-4,09 p.p.` mediana, `-€91` MAE, IC 95% estritamente negativo).
6. **"Porque é que a banda de 95% da conta `152` (*Drained & stopped*) nos gráficos de exemplo parece tão larga?"**
   * *Resposta:* Porque `drained & stopped` tem pouquíssimos casos históricos (`2` contas a `2022-12-01`) para calibrar quantis próprios sem *overfitting*. Por conservadorismo de risco, herda os erros normalizados do seu segmento base (`near-zero`), refletindo o risco de cauda caso a conta volte subitamente a receber dinheiro em vez de fingir variância zero.
7. **"O código corre de verdade no dataset final de `10 000` contas sem alterações?"**
   * *Resposta:* Sim. É um único `.ipynb` autocontido sem imports locais nem caches externos; lê apenas `DATA_PATH` na primeira célula, usa álgebra vetorizada em `NumPy` para perfis/features e `joblib`/`StatsForecast` em paralelo (`500` contas correm ponta a ponta em **`~6 min`** neste portátil; no ThinkStation PGX com mais núcleos e 128 GB RAM escala linearmente).
