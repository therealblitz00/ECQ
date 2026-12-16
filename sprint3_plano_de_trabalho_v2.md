# Sprint 3 — Plano de trabalho (versão 2)

Atualização do plano de 28/11, com as lacunas da revisão do Sprint 2 incorporadas. Entrega do Sprint 3: **quinta-feira, 3/12/2026**. Entrega final: 17/12/2026.

O que mudou face à versão 1:

- 6 tarefas novas (20 a 25), assinaladas com **NOVA**, que cobrem o que o plano não tinha: validação sem sobreajuste, reconciliação dos números do Sprint 2, leitura de negócio das contas perto de zero, repetição das conclusões fracas, SARIMAX com calendário e intervalos de previsão.
- 4 tarefas existentes ganham passos (assinalados com **ALTERADA**): 14, 17, 18 e 19.
- A regra 12 passa a incluir incerteza (bootstrap) e um fold final reservado.
- Cada tarefa tem agora uma **prioridade** (P0, P1, P2) e há uma lista de cortes para o caso de faltar tempo.

---

## Indicações do professor na aula (registado a 06/12/2026)

1. **O Isolation Forest é um extra.** Não é obrigatório.
2. **O bootstrap pode ser considerado secundário.**
3. **O nosso foco deve ser o forecast.**

Implicações propostas (a confirmar com a equipa; ainda não alteram o resto do plano):

- **T6 (pontuação de anomalia com Isolation Forest ou LOF):** passa a extra. Só se faz se sobrar tempo depois das tarefas que mudam a previsão.
- **T20 e regra 12:** as decisões assentam nas medidas da regra 12 (MAPE oficial, conta típica, saldos de pelo menos 100 €, com e sem a conta de topo, erros em euros) e no número de janelas em que a alteração ganha. O intervalo do bootstrap continua a ser reportado onde já existe, mas deixa de ser condição para aceitar ou rejeitar. O fold final reservado (regra 17) mantém-se.
- **Prioridade às tarefas que mudam a previsão:** T11, T15, T16, T24, T19 e as previsões finais de janeiro de 2023. As tarefas que descrevem contas sem mudar a previsão (T6, T7, T8) ficam na versão mínima. Os grupos de anomalia da T3 servem para o relatório por grupo da T19, não para a previsão.

---

## Como organizar: por dependências, não por secções

Dividir por temas e ordenar pelas dependências, não pelas secções do notebook (as alterações atravessam secções, há uma ordem natural e cinco pessoas não devem editar o mesmo ficheiro ao mesmo tempo).

Cada pessoa fica com um tema do princípio ao fim (detetar, testar, escrever o texto da sua parte). Três fases, e dentro de cada fase as cinco pessoas trabalham em paralelo:

- **Fase 1:** tarefas de que outras dependem (métricas, calendário, dia de pagamento, pontos de mudança, fold final) e as que não dependem de ninguém (resíduos do ARIMA, texto do Sprint 1, reconciliação dos números).
- **Fase 2:** cada tema usa o que a fase 1 deixou. A segmentação de anomalias (T3) precisa dos pontos de mudança (T1), o perfil alinhado (T11) precisa do dia de pagamento (T10), e as variáveis do LightGBM (T15) e o limite do CV (T16) precisam de T3, T4, T10 e T11.
- **Fase 3:** junta-se tudo, corre-se o pipeline final e escreve-se o texto. Atenção: 1/12 foi feriado.

```
Fase 1:  T1  T9  T10  T18  T20  T21  T6  T5  T13  T14  T17(esqueleto)
Fase 2:  T2  T3  T4  T11  T12  T15  T16  T7  T8  T23  T24
Fase 3:  T19  T22  T25  T17(integração)
```

---

## Prioridades e lista de cortes

Com 25 tarefas e a entrega amanhã, nem tudo cabe. A prioridade diz o que protege primeiro.

| Prioridade | Significado | Tarefas |
|---|---|---|
| **P0** | Sem isto o Sprint 3 não se defende | T1, T3, T10, T11, T15, T17, T18, T19, T20, T21 |
| **P1** | Valor claro, entra se houver tempo | T2, T4, T6, T9, T12, T16, T22, T24 |
| **P2** | Versão mínima agora, resto na entrega final | T5, T7, T8, T13, T14, T23, T25 |

**Se faltar tempo, cortar por esta ordem:**

1. T8 reduz-se a 2 tipologias com assinatura clara (esvaziada e parada, conta de passagem). As restantes ficam descritas como "não detetáveis só com saldos diários".
2. T7 passa a uma tabela descritiva sem entrar nos modelos.
3. T25 e T23 passam para a entrega final.
4. T13 e T14 ficam só com o essencial (T14 só com a correção da §4 e a reconciliação da T21).
5. T16 usa uma grelha curta (0,4 / 0,5 / 0,6).

**Nunca cortar:** T20 (fold final e bootstrap), T21 (reconciliação) e T18 (euros). São o que torna credíveis todos os restantes resultados.

---

## Regras para trabalhar a cinco

### Regras do CLAUDE.md (aplicam-se a todas as tarefas)

1. Tudo o que entra no projeto é em inglês: código, comentários, texto, gráficos. Este plano está em português, mas o texto de cada tarefa entra no notebook em inglês.
2. Um único notebook autónomo. O `03_anomalies_optimization.ipynb` corre do princípio ao fim só com o CSV de saldos (`DATA_PATH` na primeira célula): não importa ficheiros `.py` locais nem lê resultados dos Sprints 1 e 2. O código reaproveitado dos notebooks 01 e 02 (D3, D7, D14, §8, §10…) é copiado para dentro do 03.
3. Tem de escalar ao dataset grande (~10 000 contas, no ThinkStation): cálculos vetorizados sobre a matriz contas × dias, modelos por conta em paralelo, gráficos por conta só numa amostra fixa.
4. Fluxo do notebook: desenvolver em `.py` no formato percent (`# %%`), correr primeiro no small e depois no medium, gerar o `.ipynb` com o jupytext e confirmar que corre sem erros. O `.ipynb` nunca se edita à mão.
5. Texto em storytelling: primeira pessoa do plural, cada secção abre com a pergunta a que responde e fecha com o que aprendemos; sem listas de negrito nem setas.
6. Resultados guardados com `save_result()` em `data/sprint3/`, com o número da secção no nome do ficheiro e uma descrição no `00_index.csv`.
7. O tratamento dos saldos perto de zero no MAPE tem de estar explícito (mantém-se o +1 € no denominador).
8. Depois de cada trabalho: atualizar o README (checklists, key findings, estrutura das pastas) e fazer commit e push para o ramo `case-study-iii`.

### Regras da equipa para este sprint

9. Um ficheiro de rascunho por pessoa: `notebooks/drafts/03_<tema>.py` (por exemplo `03_change_points.py`), no formato percent e em inglês. A Pessoa 5 copia o código e o texto de cada rascunho para o notebook 03 na fase 3. Os rascunhos não são entregáveis, e a pasta tem de aparecer na estrutura do README.
10. `git pull` antes de começar e antes de cada push. Ninguém edita o rascunho de outra pessoa sem combinar.
11. Só dados anteriores a cada corte. Limites, pontuações e variáveis novas aprendem-se só com o histórico antes do corte de cada janela; nunca se escolhem a olhar para as janelas de teste (foi esse o problema da regra dos 20%).
12. **ALTERADA.** A mesma regra de decisão para tudo. Uma alteração só entra se, nas mesmas janelas de validação:
    - melhorar o MAPE oficial sem piorar a conta típica (mediana por conta) nem os saldos de pelo menos 100 €;
    - for reportada com e sem a conta que mais pesa, com os erros em euros ao lado (T18);
    - mostrar um ganho que não seja compatível com sorte: intervalo de confiança por bootstrap de contas da diferença (T20), e melhoria em pelo menos 4 das 5 janelas (ou em 3 das 4 janelas de ajuste);
    - nunca ser escolhida olhando para o fold final reservado (regra 17).
13. Sem referências ao professor nem frases com ar de texto gerado no notebook. As justificações deste plano que citam o professor entram no notebook como conclusões nossas.
14. Dependências novas (por exemplo `ruptures`) entram no `requirements.txt` com versão fixa e têm de instalar no ThinkStation (Linux ARM64).
15. Cada tarefa fica registada no formato deste documento (nome, justificação, objetivo, execução, implicações) e entra na tabela de decisões do notebook 03, como na §14 do notebook 02.
16. Ponto de situação no fim de cada fase, de 15 minutos, para confirmar que o que a fase seguinte precisa está pronto.
17. **NOVA.** Fold final reservado. A última janela de 30 dias de 2022 fica fora de toda a afinação do Sprint 3: limiares, variáveis e modelos escolhem-se nas outras 4 janelas. O fold reservado é lido uma única vez, na T19, e o resultado reporta-se tal como sai. Nota honesta: as decisões herdadas do Sprint 2 foram afinadas nas 5 janelas, por isso este fold só é virgem para as decisões novas; isso deve ficar escrito.
18. **NOVA.** Toda a conclusão de rejeição ou aceitação indica a medida, o número de janelas e a incerteza. Frases como "não ajudou" sem estes três elementos não entram no notebook.

---

## Pessoa 1 — Anomalias: mudanças de nível e esvaziamentos

### Tarefa 1. Pontos de mudança por conta (fase 1, P0)

**Justificação:** a regra dos 20% da mediana é uma heurística sem base. Os saltos de nível são frequentes (notebook 01, §6 "Big moves"), e o detetor atual (D7, "When did each account last change?") marca uma mudança quando a mediana dos 30 dias seguintes difere muito da dos 30 anteriores.

**Objetivo:** saber, para cada conta e cada corte, quando o nível mudou e de quanto, com um método de deteção reconhecido.

**Execução:** ponto de partida no notebook 01, D7 (`level_change_points`, `CP_WINDOW = 30`). Usar a biblioteca `ruptures` (PELT ou segmentação binária, com custo robusto), só com dados antes de cada corte. Escolher a penalização em janelas anteriores ao primeiro corte. Comparar com o D7 nas mesmas contas. Correr em paralelo por conta (notebook 02, §11, `N_JOBS`). Dependência nova (regra 14).

**Implicações:** base das Tarefas 2, 3 e 4. Substitui o D7 como fonte das mudanças de nível.

### Tarefa 2. Tipos de esvaziamento e de mudança de nível (fase 2, P1)

**Justificação:** num teste rápido no medium, 18 contas esvaziam de repente (2 a 3 dias, na mediana) e ficam baixas durante 90 dias: 16 continuam ativas e 2 ficam paradas, entre elas a conta 328 (132 000 €), sem movimento depois.

**Objetivo:** classificar cada mudança: esvaziou e ficou parada (encerramento?), esvaziou e continua ativa (compra?), subiu de nível (herança, venda?), pico que reverte.

**Execução:** ponto de partida no notebook 02, §9 (`02_stable_accounts_ending_near_zero.csv`). A partir dos pontos da T1, medir a queda, a rapidez, o nível depois e a atividade nos dias seguintes. Regras simples, com limites testados em vários valores, e só com dados anteriores ao corte. Verificar a conta 152, que esvazia no dia reparado da mudança de calendário (05/08/2022; notebook 01, §3).

**Implicações:** dá a lista de contas anómalas e a explicação para a apresentação. As causas (compra, morte, herança) são hipóteses de leitura; os dados não as confirmam e o texto deve dizê-lo.

### Tarefa 3. Segmentação de anomalias (fase 2, P0)

**Justificação:** substituir a regra dos 20% por uma classificação baseada no que aconteceu à conta, e não só no seu mínimo do último ano.

**Objetivo:** antes dos segmentos normais, separar as contas pelo estado no corte: esvaziada e parada, em regime novo depois de uma mudança, ou sem mudança recente.

**Execução:** pontos de partida: notebook 01, §15 (`segment_with`); notebook 02, §10 (`segments_v2`, `FLAG_RATIO = 0.2`) e §12 (`level_shift_guard`, `recent_range_guard`, outras heurísticas que também se revêem). Aplicar a T2 em cada corte; as contas sem mudança recente seguem para a regra do Sprint 1 sem a condição dos 20%. Testar o novo pipeline contra o atual pela regra de decisão. **ALTERADA:** reportar também o tamanho de cada grupo em cada fold e quantas contas mudam de grupo face ao Sprint 2, para se ver se o ganho vem de reclassificar ou de prever melhor.

**Implicações:** a regra dos 20% sai e os grupos mudam de tamanho, por isso T15, T16 e T19 dependem desta.

### Tarefa 4. Níveis calculados no regime atual (fase 2, P1)

**Justificação:** medianas e perfis usam janelas fixas (30 a 365 dias), que misturam o nível antigo e o novo quando houve mudança.

**Objetivo:** calcular níveis, perfis e variáveis só desde o último ponto de mudança.

**Execução:** pontos de partida no notebook 02: §4 (`level_candidates`, `WINDOWS`), §8 (`profile_parts`, M=365) e §10 (`gbm_features`). Cortar o histórico de cada conta no último ponto da T1, com um mínimo de dias; comparar com as janelas fixas pela regra de decisão.

**Implicações:** entra nas variáveis do LightGBM (T15) e nos níveis das contas perto de zero.

---

## Pessoa 2 — Anomalias: dias e contas invulgares

### Tarefa 5. Limpeza de picos isolados (fase 1, P2) — CONCLUÍDA (`notebooks/drafts/03_unusual_days_accounts.py`)

**Justificação:** dinheiro que entra e sai em poucos dias distorce medianas, perfis e treino. A STL robusta marcava 15% dos dias (notebook 01, §9), demasiado.

**Objetivo:** identificar os dias anómalos que revertem e retirá-los do histórico de treino.

**Execução e resultados observados (`medium-dataset.csv`, 500 contas):** filtro de Hampel vetorizado sobre variações diárias (`scale = max(rolling median nonzero |dT|, 5% mediana |T|, 25 €)`) exigindo reversão junto do nível pré-salto em `1–3` dias (`rev_tol = 0.35`). Na grelha até `2022-11-01` (`half_win ∈ {15, 30}`, `k_thr ∈ {5, 6, 8, 10}`, `R ∈ {1, 2, 3}`), marca **`0.086%` a `0.905%`** dos dias observados (`~0.24–0.28s` por configuração), face a `~15%` na STL. Com `half_win = 15`, `k_thr = 6.0`, `R = 2`, marca **`0.323%`** (`1 654` dias em `298` contas) e capta o pico *pass-through* da conta `328` em `2022-11-15` (`235 118.78 €`). **A janela a prever nunca é limpa.**

**Implicações (Regra 12 nos 4 folds de ajuste sobre a base alinhada de T11):**
- **Perto de zero (`clean profile + guard`):** vence **`4 de 4` folds**, reduzindo o MAPE oficial em **`-0.261 p.p.`** (`IC95 [-0.538, -0.067]`), mediana por conta `-0.005 p.p.`, `|actual| >= 100 €` `-0.332 p.p.` e MAE `-1.95 €` (**aceite pela Regra 12 e pelo intervalo** como candidato a limpar o perfil perto de zero na §8).
- **LightGBM volátil (`clean features only` / `clean features + targets`):** **`+0.718 p.p.`** (`1/4` folds) e **`+3.047 p.p.`** (`0/4` folds) — **rejeitado**; o histórico do LightGBM não deve ser limpo.

### Tarefa 6. Pontuação de anomalia por conta (fase 1, P1) — CONCLUÍDA (`notebooks/drafts/03_unusual_days_accounts.py`)

**Justificação:** o Sprint 1 já tem as variáveis de cada conta (D14) e o matrix profile (D22).

**Objetivo:** dar a cada conta uma pontuação de "quão invulgar é", face às outras e face ao seu próprio passado.

**Execução e resultados observados (`medium-dataset.csv`):** 12 variáveis causais recalculadas estritamente antes de cada corte (D14 + taxa anual de picos de T5), normalizadas por posto, pontuadas com `IsolationForest` + `LocalOutlierFactor` (`2.23s` nas 500 contas) e complementadas pelo matrix profile de 30 dias numa amostra fixa de `100` contas (`r = 0.244` com `iso_score`). No corte de `2022-11-01`, o top-10 apanha claramente as contas erráticas e esvaziadas: `311` (`rank 1`), `152` (`rank 2`, esvaziada em 5 Ago), `221` (`rank 3`), `307` (`rank 4`), `449` (`rank 5`), `69` (`rank 6`), `376` (`rank 7`), `39`, `156`, `282`. A conta `328` mantém-se no meio da tabela (`rank 161` em `2022-11-01`, `215` em `2022-12-01`), mostrando que T5 (nível do dia) e T6 (nível da conta a 3 anos) são complementares.

**Implicações:** diagnóstico descritivo pronto para a secção 5/apresentação e candidato opcional (regra 11 caso entre como variável no LightGBM).

### Tarefa 7. Propensão para grandes compras (fase 2, P2) — CONCLUÍDA (`notebooks/drafts/03_typologies_purchases_t7_t8.py`)

**Justificação:** num teste rápido, 25% das contas têm até 2,7 grandes saídas por ano e 10% têm 19 ou mais.

**Objetivo:** medir, por conta, a frequência de grandes saídas fora dos dias de pagamento e dos débitos recorrentes.

**Execução e resultados observados (`medium-dataset.csv`, corte `2022-11-01`):** excluindo janelas `±1 dia` em torno das âncoras causais da T10 (payday) e T12 (débitos recorrentes), foram filtradas grandes saídas em `152/500` contas (`30.4%`). Acima do percentil 99 e do piso material `max(100 €, 25% saldo típico)`, `455/500` contas (`91.0%`) apresentam pelo menos uma grande compra discricionária (mediana `1.057/ano`, `p25=0.705`, `p75=1.409`, `p90=1.762/ano`, dimensão mediana `1 238.75 €`; sensibilidade `>p95`: mediana `4.228/ano`). Por segmento: `stable positive` tem menor propensão (`mediana 0.705/ano`), contra `1.070/ano` no `near-zero / overdraft` e `1.409/ano` no `volatile positive`.

**Implicações:** descrição clara de comportamento para a apresentação (§5), confirmando que datas irregulares de consumo não entram diretamente como previsão pontual.

### Tarefa 8. Scan de tipologias suspeitas (fase 2, P2) — CONCLUÍDA (`notebooks/drafts/03_typologies_purchases_t7_t8.py`)

**Justificação:** o README lista muitas tipologias, mas só algumas têm assinatura visível num saldo diário.

**Objetivo:** escolher as tipologias detetáveis com saldos diários e contar quantas contas têm cada assinatura.

**Execução e resultados observados (`medium-dataset.csv`, cortes `2022-11-01` e `2022-12-01`):**
- **Auditoria às 14 tipologias:** 6 diretamente detetáveis nos saldos (`account draining`, `pass-through`, `reactivated dormant`, `unexplained inflows` como proxy fora do payday/extras, `weekend movements`, `change of pattern`), 2 proxies parciais (`bust-out`, `structuring`) e 6 não observáveis sem transações individuais (`fabricated amounts`, `transfers/cycles`, `salami slicing`, `funnel accounts`, `kiting`, `pension/payroll fraud`).
- **Resultados no corte `2022-12-01`:**
  - `drained_and_stopped`: **`6`** contas (`3` em `2022-11-01`; `3` provisórias nos últimos 30d), destacando **`152`** (`2022-08-20`, `4 778 € → -7 230 €`) e **`328`** (`2022-11-28`, `133 406 € → -2.29 €`).
  - `pass_through` (regra apertada `>= 2 500 €`, reversão `<= 2d`, fora do payday): **`70`** contas (`14.0%`) com `>= 1` episódio e **`17`** (`3.4%`) recorrentes (`>= 2` episódios), incluindo **`328`** duas vezes (`15 Nov` e `24 Nov`, `+101 761.69 €` em `1d`), `11` (`+110 856.34 €` em `2d`), `398` (`+98 781.25 €` em `1d`) e `190` (`+95 513.19 €` em `1d`). Grelha de sensibilidade documentada em `03_t8_passthrough_sensitivity.csv`.
  - Outras assinaturas: `reactivated_dormant` **`6`**, `off_payday_unexplained_inflows (>=2)` **`67`**, `bust_out_overdraft` **`18`**, `structuring_round_proxy` **`11`**, `weekend_movers` **`0`**.

**Implicações:** secção 5 (anomalias de dias, contas e tipologias) completa e pronta para integrar no notebook 03, deixando explícito o limite metodológico do que exige dados transacionais.

### Tarefa 23. Repetir as conclusões fracas do Sprint 2 (fase 2/3, P2) — CONCLUÍDA (`notebooks/drafts/03_sprint2_rechecks_t23.py`)

**Justificação:** três rejeições do Sprint 2 assentam em evidência frágil: o `tsfresh` (medido antes do offset de 1 €), o modelo em duas etapas (uma só configuração) e o segmento dormant (cerca de 1 conta em 500, sem base para conclusões).

**Objetivo:** confirmar ou reverter essas decisões com as mesmas medidas e janelas do resto do Sprint 3.

**Execução e resultados observados (`medium-dataset.csv`, 4 folds de ajuste, offset de `1 €`, Regra 12 + bootstrap, notebook 03 §7.3.4):**
- **Two-step no perto de zero (6 variantes: margens `0.00, 0.15, 0.25` × tamanho `wmed90` / `lgb_size` vs `near_aligned`):** **todas rejeitadas (`0/4` folds ganhos)** no MAPE oficial (`+4.70` a `+74.23 p.p.` global; `+11.68` a `+185.87 p.p.` no segmento), embora `wmed90` baixe o MAE global em `-72.2` a `-72.5 €` (`-177.7` a `-178.6 €` perto de zero). Confirma a rejeição do Sprint 2.
- **Features automáticas (`auto-ts` equivalente a `tsfresh` sob offset `1 €`):** falham a Regra 12 (`+0.584 p.p.` MAPE oficial global, `1/4` folds, `IC95 [-0.174, +1.283]`, piora a mediana `+1.204 p.p.`, baixa MAE `-79.65 €`; nos voláteis `+1.835 p.p.`, `1/4` folds, `-246.92 €` MAE). Confirma a rejeição com rigor atual.
- **Segmento `dormant` (`activity < 5%`):** **`0` observações `(conta × fold)`** nos 4 folds de ajuste do `medium` (apenas `3`, `4` e `7` até `< 20%`). Mantém-se o último saldo por lógica e só faz sentido verificar no dataset de 10 000 contas.

**Implicações:** as três decisões do Sprint 2 ficam formalmente confirmadas com a métrica e os folds atuais antes da §8 final.

---

## Pessoa 3 — Calendário e dia de pagamento

### Tarefa 9. Tabela de calendário (fase 1, P1)

**Justificação:** várias tarefas precisam das mesmas datas e hoje cada secção calcula-as à sua maneira.

**Objetivo:** uma só tabela, uma linha por dia de 2020 a janeiro de 2023 inclusive, usada por todos.

**Execução:** pontos de partida no notebook 01: §7 (feriados com `holidays`) e D3 (regra do dia 8). Uma função no notebook 03 que constrói a tabela com colunas para dia útil, dia útil a contar do fim do mês, dia 8 ou dia útil seguinte, e meses com montantes extra. Durante o desenvolvimento pode partilhar-se um CSV, mas o notebook final calcula-a sempre (regra 2). **ALTERADA:** a tabela é também entregue à T24 (SARIMAX).

**Implicações:** usada nas T10, T11, T12, T15 e T24; deve ficar pronta cedo.

**Resultado (`notebooks/drafts/03_calendar_payday.py`, `medium`):** concluída. A função `build_calendar_table` gera a tabela diária de `2020-01-01` a `2023-01-31` (`1127 × 16`) em `0.01s`, validada nos dados históricos (`0.000` atividade ao fim de semana; `0.489` em feriados úteis vs `0.642` em dias úteis normais; `0.162` e `0.165` de grandes entradas na regra do dia 8 e no último dia útil vs `0.059` nos restantes dias úteis). Em janeiro de 2023, `is_day8_rule` cai a `2023-01-09` (segunda-feira) e os três últimos dias úteis são `27`, `30` e `31`.

### Tarefa 10. Dia de pagamento de cada conta (fase 1, P0)

**Justificação:** o dia de pagamento é o maior sinal de calendário nos dados (pensões no dia 8, salários no último dia útil) e estava por fazer no Sprint 2.

**Objetivo:** dar a cada conta três atributos: o dia de pagamento, a regra de fim de semana e os meses com montantes extra.

**Execução:** pontos de partida: notebook 01, D3 (`payday_mode`, `calendar_day_concentration`). Testar âncoras (dia k com as duas regras de fim de semana; 1.º a 3.º dia útil a contar do fim) com tolerância de ±1 dia; ficar com a melhor que passe 60% dos meses; controlo de acaso com uma âncora a meio do mês. Calcular de forma vetorizada (regra 3). Atributos aprendidos só com dados antes do corte (regra 11). Num teste rápido, 284 contas têm dia de pagamento.

**Implicações:** base das T11 e T15, e das entradas certas em janeiro de 2023 (pensões a 9).

**Resultado (`notebooks/drafts/03_calendar_payday.py`, `medium`):** concluída (`80.6 ms/corte` para 66 âncoras causais). Usar a **maior entrada do mês (`>= 5 EUR`)** reduz os falsos positivos no controlo de acaso (dias 15–16) de `16.8` (`5.5%`) para `1.0` (`0.4%`) mantendo `280.5` contas em média nos 4 cortes de ajuste (`271` em `2022-11-01`, `54.2%`; estabilidade de `89.9%` na âncora exata e `96.5%` na regra de fim de semana entre `2021-12-31` e `2022-11-01`). Principais âncoras em `2022-11-01`: `dom_next:8` (`59` contas, `52` com dobro em julho e dezembro), `bday_end:-1` (`40`), `bday_end:0` (`35`), `bday_end:-2` (`12`) e dias `19–26` (`prev_bday`). Nos salários, `extra_jul` e `extra_dec` comportam-se de forma distinta e devem entrar separados na T15.

### Tarefa 11. Perfil de calendário alinhado com o dia de pagamento (fase 2, P0)

**Justificação:** o perfil atual usa o dia do calendário com 2 dias de folga. Nos salários de fim do mês, só 33% dos pagamentos caem no mesmo dia do calendário, contra 69% no mesmo dia útil a contar do fim.

**Objetivo:** construir o perfil por "dias desde o pagamento esperado" de cada conta.

**Execução:** ponto de partida no notebook 02, §8 (`profile_parts`, `tol=2`, `gated`). Usar as T9 e T10; manter o perfil atual nas contas sem dia de pagamento; comparar pela regra de decisão nas contas perto de zero e como variável do LightGBM.

**Implicações:** muda a previsão das contas perto de zero e dá uma variável nova à T15.

**Resultado (`notebooks/drafts/03_calendar_payday.py`, `medium`, 4 folds de ajuste; `2022-12-02` reservado):** `aligned tol=1` é a melhor largura (`tol=0` tem pouca amostra; `tol=2` dilui o sinal).
- *Near-zero (`q=0.9`, com guardas §12):* vence **3/4 folds** (`4/4` no *tuned*) e melhora todas as métricas médias (`95.62%` vs `95.85%` oficial; `85.25%` vs `85.47%` sem *top outlier*; `94.52%` vs `94.75%` mediana; `81.65%` vs `82.58%` em `|A| >= 100`), com redução robusta em euros (**MAE `-6.11 €`, IC 95% `[-9.00, -3.73] €`** no segmento; **`-12.66 €`, IC `[-18.60, -8.14] €`** nas `~109` contas com payday), mas o IC 95% do MAPE oficial cruza zero (`[-0.94, +0.49] p.p.`).
- *LightGBM volátil (trocando só `profile` e `agree` para `aligned tol=1`, com zeroing):* **corrigido a 06/12/2026** (os números da versão anterior desta linha estavam trocados entre as duas versões; o ficheiro `03_aligned_profile_gbm.csv` e o notebook 03 dão os valores certos). Com o perfil alinhado, o MAPE oficial fica um pouco pior (`88.26%` contra `87.69%`, vence **1/4 folds**, IC 95% da diferença `[-0.55, +1.88] p.p.`), mas o erro em euros desce cerca de `433 €` (`4 956 €` contra `5 392 €`; IC `[-1 281, +1] €`). Não entra no LightGBM; fica como candidato para uma avaliação em euros e para a T15.

### Tarefa 12. Débitos recorrentes (fase 2, P1)

**Justificação:** num teste rápido, 161 contas têm saídas de valor igual ao cêntimo, no mesmo dia do mês, em pelo menos 6 meses.

**Objetivo:** projetar esses débitos para a janela a prever, com data e montante.

**Execução:** ponto de partida no notebook 01, D2. Listar as séries por conta só com dados antes do corte; somar a projeção à previsão ou usá-la como variável; testar pela regra de decisão.

**Implicações:** ajuda as T7 e T15. Limitação: com saldos líquidos, um débito só se vê nos dias em que é o único movimento.

**Resultado (`notebooks/drafts/03_calendar_payday.py`, `medium`, 4 folds de ajuste; `2022-12-02` reservado):** implementada deteção robusta sem teto de amostra (`±0.03 €` de tolerância + *Seed & Recover* com `>= 3` meses exatos e `>= 6` totais misturados na âncora + `lift >= 3` face ao fundo + filtro de vigência + *outflow anchor* complementar). Detetou `101–119` débitos ativos em `81–97` contas (`115` em `97` contas a `2022-11-01`, mediana de `28` meses totais / `20` misturados) mais `64–84` contas com *outflow anchor*.
- **Veredicto na previsão (rejeitada pela Regra 12):** somar `P_rec` diretamente ao *near-zero* piora o MAPE (`97.18%` vs `95.62%`, `+1.56 p.p.`, IC 95% `[+0.69, +2.85]`) por dupla contagem; somar ao *naive* reduz MAPE nas contas com débitos (`-56.28 p.p.`, IC `[-107.23, -12.25]`) mas piora a mediana global (`71.03%` vs `70.13%`). Como *features* no LightGBM volátil (*zeroed*), piora para `88.49%` vs `87.66%` (`+0.83 p.p.`, IC `[-0.62, +2.77]`, vence apenas `1/4` folds). Mantém-se para **explicação de negócio e exclusão de grandes saídas na T7**, sem entrar no pipeline de previsão.

---

## Pessoa 4 — Modelos e texto

### Tarefa 13. Diagnóstico dos resíduos do ARIMA (fase 1, P2) — CONCLUÍDA (`notebooks/drafts/03_arima_residuals.py`)

**Justificação:** o Sprint 1 (§4) prometeu testar a normalidade nos resíduos dos modelos.

**Objetivo:** verificar se os resíduos do ARIMA das contas estáveis são ruído branco e se são normais.

**Execução e resultados observados (`medium-dataset.csv`, corte `2022-11-01`, notebook 03 §7.3.1):** todas as **`138`** contas `stable positive` (`27.6%` das 500 contas) ajustadas via `StatsForecast AutoARIMA`, descartando `5` observações iniciais (`burn-in`):
- **Ruído branco (Ljung–Box `α = 0.05`):** **`92.75%`** passam no lag 7 e **`81.88%`** no lag 14 (a dinâmica linear média está maioritariamente capturada).
- **Normalidade (Jarque–Bera `α = 0.05`):** **`0.0%`** passam no teste de normalidade devido a forte assimetria (`mediana skew = 3.741`) e caudas extremas (`mediana excess kurtosis = 99.3`), ilustradas nos gráficos Q–Q e histogramas (`reports/figures/sprint3/03_s7_t13_arima_qq.png`).

**Implicações:** confirma que não faz sentido otimizar mais ordens ARIMA para intervalos paramétricos (`±1.96σ`), que falham sistematicamente nos dias de salto e sobrelotam períodos calmos; fundamenta intervalos empíricos / bootstrap por blocos na **T25**.

### Tarefa 14. Correções de texto do Sprint 1 e reconciliação do Sprint 2 (fase 1, P2) — CONCLUÍDA (`notebooks/01_data_preparation.py`)

**Justificação:** a revisão do notebook 01 encontrou afirmações feitas antes da evidência (§4: "random walk" e "stationary" sem teste na secção) e explicações pouco claras (§3: porque se corrigiu o calendário).

**Objetivo:** corrigir o texto sem mudar resultados.

**Execução:** ponto de partida no notebook 01, §3 e §4. Na §4: remeter para a evidência (§8, §10 e D18); escrever "from one day to the next"; dizer que a mediana, os extremos e a percentagem de saldos negativos descrevem o período observado; explicar "describe each account separately" e "level of the balance". Na §3: exemplos concretos (a pensão do dia 8 aparecia no dia 9, o salário de 31 de março aparecia a 1 de abril, e a janela a prever segue a convenção nova). Editar o `01_data_preparation.py` em inglês, voltar a correr e confirmar que os números não mudaram.

**Implicações:** só texto. É a única tarefa que mexe no notebook 01; voltar a corrê-lo regenera os CSVs com pequenas diferenças de casas decimais. A reconciliação do Sprint 2 está na T21.

### Tarefa 15. Variáveis novas no LightGBM (fase 2, P0) — CONCLUÍDA (`notebooks/drafts/03_gbm_features_t15.py`)

**Justificação:** o LightGBM é o melhor modelo nas contas voláteis, mas só recebe o dia do mês, o dia da semana e o perfil por dia do calendário.

**Objetivo:** dar-lhe o calendário certo de cada conta e o regime atual.

**Execução e resultados observados (`medium-dataset.csv`, 4 folds de ajuste, seleção *forward stepwise* pela Regra 12, notebook 03 §7.3.2):**
Testados 4 grupos causais sobre o LightGBM `base` dentro do melhor pipeline atual (`aligned_profile` no perto de zero + guard de intervalo recente):
- **`payday_clock`** (5 variáveis: `has_payday`, `days_since_payday`, `days_to_payday`, `profile_aligned`, `agree_aligned`): **`-0.234 p.p.`** MAPE oficial (`2/4` folds, IC95 `[-2.271, +2.317]`) — **rejeitado** pela Regra 12, embora melhore a mediana por conta (`-1.046 p.p.`) e o MAE (**`-212.0 €` global / `-661.6 €` nos voláteis**).
- **`calendar`** (5 variáveis da T9: dia útil, feriado, dias úteis até ao fim, regra do dia 8, julho/dezembro): **`+0.159 p.p.`** MAPE oficial (`2/4` folds, IC95 `[-0.333, +0.675]`, `-223.5 €` MAE global) — **rejeitado**.
- **`spending_speed`** (5 variáveis causais: saída pós-payday 2d/5d, taxa 14d, *drawdown* atual, saída média 30d): **`+0.199 p.p.`** MAPE oficial (`2/4` folds, IC95 `[-0.798, +1.286]`, `-187.9 €` MAE global) — **rejeitado**.
- **`level_change`** (2 variáveis: `med30 / med365`, fração últimos 90d abaixo de 10% da mediana anual): **`+0.113 p.p.`** MAPE oficial (`2/4` folds, IC95 `[-1.041, +1.272]`) — **rejeitado no MAPE oficial**, mas consegue a **maior redução em euros entre os grupos individuais: `-240.2 €` MAE global (`-751.2 €` nos voláteis)** e melhora `|actual| >= 100 €` (`-0.115 p.p.`).
- **Diagnóstico `all_4_groups`:** **`-0.318 p.p.`** MAPE oficial (`2/4` folds, IC95 `[-2.397, +1.719]`), melhorando mediana (`-1.887 p.p.`), `|actual| >= 100 €` (`-0.433 p.p.`) e MAE (`-253.9 €` global / `-791.4 €` voláteis).

**Implicações:** **`base` mantém-se vencedor pela Regra 12 no MAPE oficial** (nenhum grupo passa a Ronda 1, vencendo todos apenas 2/4 folds). O LightGBM usa intensamente as novas variáveis (`profile_aligned` é a 2.ª por ganho, com `neg_flow_30d`, `days_since_payday` e `med30_over_med365` no top-10) e reduz claramente o erro em euros; `level_change` e `payday_clock` ficam documentados como candidatos claros caso a avaliação final dê peso aos euros (§8.2).

### Tarefa 16. Limite do coeficiente de variação na segmentação (fase 2, P1)

**Justificação:** o coeficiente de variação (desvio-padrão do saldo a dividir pelo módulo da média, nos últimos 12 meses) separa as contas estáveis (< 0,5) das voláteis. Esse limite é o mais frágil: com 0,4 ou 0,6 mudam de grupo 22 a 27 contas.

**Objetivo:** escolher o limite pelo resultado da previsão, e não à partida.

**Execução:** pontos de partida: notebook 01, §15 (`segment_with`, `THRESHOLD_GRID`); notebook 02, §10 (`segments_v2`). Correr o pipeline com o limite entre 0,3 e 0,75, escolhendo só com dados antes de cada corte e nas janelas de ajuste (regra 17), e aplicar a regra de decisão. **ALTERADA:** testar também uma alternativa ao limite fixo, usando o cluster k-means do D14 ou a pontuação da T6 como segunda variável de segmentação, e reportar se o resultado melhora; se não melhorar, dizer que os clusters ficam apenas como verificação.

**Implicações:** depende da nova segmentação (T3) e pode mudar a composição dos grupos estável e volátil.

### Tarefa 21. Reconciliar os números do Sprint 2 e rever a decisão D10 (fase 1, P0) — NOVA

**Justificação:** o resumo do modelo (`02_modelling_summary`) e o README contradizem-se em duas medidas. O WAPE: o resumo diz que o pipeline melhora (11,2% para 10,5%); o README diz que é pior do que o último saldo em euros (17% contra 12%). A mediana por conta: o resumo diz 72,4% para 68,7%; o README diz 72,4% contra 68,1% e que o pipeline não foi aceite nessa medida. Se o README estiver certo, a D10 ("campeão global") viola a regra de decisão que nós próprios fixámos.

**Objetivo:** ter um único conjunto de números do Sprint 2, com origem num ficheiro de resultados, e uma decisão D10 coerente com a regra 12.

**Execução:** reler `data/sprint2/` (começar pelo `00_index.csv` e pelo `02_decision_log.csv`) e recalcular as 4 medidas do pipeline e do último saldo nas 5 janelas. Se o README estiver certo, reescrever a D10 como "aceite contra o zero, não contra o último saldo na conta típica" e corrigir o resumo; se o resumo estiver certo, corrigir o README. Escrever o resumo em inglês (o `02_modelling_summary` atual está em português e não deve ser entregue assim).

**Implicações:** todas as comparações do Sprint 3 partem destes números de referência. Deve ficar pronta antes da T19.

### Tarefa 24. SARIMAX com calendário para as contas estáveis (fase 2, P1) — CONCLUÍDA (`notebooks/drafts/03_sarimax_t24.py`)

**Justificação:** o ARIMA das contas estáveis usa 365 dias sem regressores nem tratamento de quebras, e a tabela de calendário (T9) não chega ao SARIMAX. Foi listada no README como pendente.

**Objetivo:** ver se regressores de calendário e o regime atual melhoram o ARIMA das contas estáveis.

**Execução e resultados observados (`medium-dataset.csv`, 4 folds de ajuste, 0 ativações do guard de estabilidade, notebook 03 §7.3.3):**
- **`SARIMAX (365d + T9 calendar)`** (apenas dia útil, 2 últimos dias úteis, dia 8 e jul/dez): `-2.132 p.p.` MAPE oficial global (`-7.764 p.p.` estáveis), vence só `2/4` folds, IC95 `[-5.936, +0.063]` e sobe a mediana global (`+0.481 p.p.`) — **rejeitada**.
- **`SARIMAX (365d + T9 + payday)`** (calendário T9 + janela causal `is_payday_win` da T10 por conta): ganha `2/4` folds e sobe ligeiramente a mediana global (`+0.388 p.p.`), pelo que **não passa a Regra 12 isoladamente**, mas consegue redução estatisticamente consistente no MAPE oficial nos dois âmbitos e sem falhas de estabilidade:
  - **Todas as contas:** **`-1.503 p.p.` MAPE oficial** (`IC95 [-3.661, -0.011]`), `-0.885 p.p.` sem a pior conta, `-0.104 p.p.` em `|actual| >= 100 €`, `-2.53 €` MAE.
  - **Contas `stable positive`:** **`-5.491 p.p.` MAPE oficial** (`IC95 [-13.455, -0.054]`), `-1.609 p.p.` sem a pior conta, `-0.097 p.p.` mediana por conta, `-0.312 p.p.` em `>= 100 €`, `-9.52 €` MAE.
- **`SARIMAX (current regime + T9)`** (`90–365d` desde o último grande *change point*): `-0.149 p.p.` global (`2/4` folds, mediana `+0.673 p.p.`, `>= 100 €` `+0.508 p.p.`, `+125.3 €` MAE; `+450.7 €` nas estáveis) — **rejeitada**, confirmando T4.

**Implicações:** como `SARIMAX (365d + T9 + payday)` tem IC95 estritamente abaixo de zero e ganho expressivo nas contas estáveis, **transita para o teste de combinação da §8 (T19)** ao lado de `T5` e do limiar `CV`, onde a combinação com `CV 0.3` passa a Regra 12.

**Implicações:** só vale a pena se o ganho for medível nas contas estáveis (28% da base). O ganho em euros deve ser reportado ao lado.

### Tarefa 25. Intervalos de previsão (fase 3, P2) — CONCLUÍDA (`notebooks/04_final_forecasts.py`)

**Justificação:** as previsões são só pontuais, e para o risco e o planeamento financeiro (os objetivos do banco) a incerteza importa.

**Objetivo:** dar um intervalo de previsão a cada conta e verificar a sua cobertura.

**Execução e resultados verificados (`medium-dataset.csv`, calibrado nos 4 folds de ajuste e testado no fold reservado `2022-12-02`):** implementados intervalos empíricos não-paramétricos normalizados pela escala recente (`scale_i = max(median(|B_{e-90:e}|), €10)`) por segmento e banda de horizonte (`1–7`, `8–15`, `16–30` dias) + probabilidades diárias de descoberto `P(B < 0)`. No fold reservado, a cobertura empírica atingiu **`75.85%`** (alvo 80%, largura mediana `€1 296.44`) e **`94.39%`** (alvo 95%, largura mediana `€3 829.13`), e o alerta `T25 P(overdraft 30d) >= 0.25` recuperou o *recall* de descoberto em `near-zero` de `20.0%` para **`100.0%`** (`46.6%` precisão). Para janeiro de 2023, os intervalos foram recalibrados com os 5 folds históricos completos e exportados em `data/final/`.

**Implicações:** não muda o MAPE. Entra na apresentação como proposta de uso para o banco. Se não houver tempo, passa para a entrega final.

---

## Pessoa 5 — Avaliação e integração

### Tarefa 17. Esqueleto do notebook 03 e integração (fases 1 e 3, P0) — CONCLUÍDA (Fases 1 e 3 integradas em `notebooks/03_anomalies_optimization.py`)

**Justificação:** cinco pessoas a trabalhar ao mesmo tempo precisam de um sítio comum, e o Sprint 3 entrega-se como notebook novo e autónomo.

**Objetivo:** criar o `03_anomalies_optimization.py` com a preparação dos dados, as janelas de validação e as funções de avaliação; na fase 3, juntar os rascunhos de todos.

**Execução e resultado:** notebook completo e autónomo (`6 800+` linhas em formato percent) cobrindo `§0`–`§9`: base de avaliação e `§4` (`T1`–`T4`), `§5` (`T5` Hampel+reversão, `T6` score causal + *matrix profile*, `T8` auditoria das 14 tipologias), `§6` (`T9`–`T12` + `§6.6` `T7`/`T8` *scan* com exclusão causal), `§7` (`T16`, `T21` e `§7.3` `T13`/`T15`/`T24`/`T23`), `§8` (`T19`, `T22`, re-teste de guardas, alternativas em euros e leitura única do *fold* reservado) e `§9` tabela de decisões completa. Sintaxe e *AST* validados a 100%, pronto para geração do `.ipynb` via `jupytext` + `nbconvert`.

**Implicações:** permite trabalhar em paralelo sem conflitos. Quem integra deve reservar o dia anterior à entrega para isso.

### Tarefa 18. Erros em euros, sMAPE e MASE (fase 1, P0)

**Justificação:** a referência de 224 é um erro em euros, e o pipeline otimizado para o MAPE é pior do que o último saldo em euros (WAPE 17% contra 12%).

**Objetivo:** reportar, em todas as comparações, o erro absoluto médio e mediano em euros, o sMAPE e o MASE, ao lado do MAPE.

**Execução:** pontos de partida: notebook 02, §2 (`evaluate`, `METRICS`); notebook 01, D9 e D10 (o oráculo). Acrescentar as medidas à função `evaluate`; MASE com o erro do último saldo como escala. **ALTERADA:** a função `evaluate` devolve também os resultados por conta e por janela, para que o bootstrap (T20) possa usá-los; sensibilidade do offset (0,5 €, 1 €, 5 €) para o pipeline.

**Implicações:** todas as tarefas passam a ver o efeito em euros. Pode mudar o que se considera o melhor modelo, consoante o que se esclarecer sobre a referência dos 224 €.

### Tarefa 20. Fold final reservado e bootstrap por conta (fase 1, P0) — NOVA

**Justificação:** os limiares (q=0,9, os 20%, o zeramento, `num_leaves`, as guardas de nível) foram escolhidos nos mesmos 5 folds onde se reportam os resultados, e várias vitórias são de 0,4 a 1 ponto percentual (por exemplo ARIMA 15,9% contra 16,9%, sazonal 15,9% contra 16,3%). Sem medida de incerteza, isso não se distingue de sorte. O Sprint 3 vai testar bastante mais candidatos, o que agrava o risco.

**Objetivo:** que cada decisão do Sprint 3 tenha uma medida de incerteza e um teste final que não influenciou nenhuma escolha.

**Execução:**
1. Reservar a última janela de 30 dias de 2022 como fold final (regra 17); a afinação usa as outras 4 janelas.
2. Bootstrap por conta: reamostrar contas com reposição (1 000 repetições) e calcular a diferença pareada entre o candidato e o campeão atual, em MAPE oficial, MAPE sem a conta de topo e erro em euros. Reportar o intervalo a 95%. As contas reamostradas são as mesmas em todas as janelas.
3. Acrescentar à regra de decisão (regra 12) o critério do intervalo e o das janelas em que melhora.
4. Implementar como função de `evaluate` (T18) para ser reutilizada por todos, e vectorizada para escalar (a matriz de erros por conta × janela é pequena).

**Implicações:** é o que dá credibilidade a todos os resultados. Deve ficar pronta na fase 1, porque as tarefas da fase 2 já a usam.

### Tarefa 19. Pipeline final e avaliação por grupo (fase 3, P0) — ALTERADA — CONCLUÍDA (`03_anomalies_optimization.py` §8)

**Justificação:** o professor pediu, logo na primeira aula, o MAPE geral e o MAPE dos clientes com comportamento estranho.

**Objetivo:** correr o pipeline com tudo o que passou a regra de decisão e reportar o resultado geral, por segmento e para as contas anómalas (T2, T6 e T8), em percentagem e em euros.

**Execução e resultados verificados (`medium-dataset.csv`, 500 contas, execução final de `10/12/2026`):**
- **Combinação final nas 4 janelas de ajuste (§8.1, contra a base da §6 `561.84%` MAPE oficial, `70.01%` mediana, `54.71%` em `|A| >= 100 €`, `3 071.5 €` MAE, MASE `1.31`):**
  - `+ T5 limpeza perto de zero`: `4/4` janelas ganhas, `-0.11 p.p.` global (`-0.26 p.p.` dentro do segmento, `IC95 [-0.54, -0.07]`), **aceite**.
  - `+ T5 + T24 SARIMAX (365d + T9 + payday)`: `3/4` janelas ganhas, `-1.61 p.p.` (`IC95 [-3.72, -0.15]`), mas mediana quase neutra (`+0.001 p.p.`), falhando por pouco a Regra 12 isoladamente.
  - **`+ T5 + T24 + CV 0.3` (campeão oficial Regra 12 nas 4 janelas de ajuste):** **`3/4` janelas ganhas**, **`-2.93 p.p.` MAPE oficial** (`558.91%`, `IC95 [-6.52, -0.30]`), `-2.14 p.p.` sem conta de topo, **`-0.31 p.p.` mediana (`69.70%`)**, **`-1.13 p.p.` em `|A| >= 100 €` (`53.58%`)** e **`-221.9 €` MAE (`2 849.6 €`, MASE `1.15`)**.
  - **Re-teste das guardas (T3) sobre o pipeline final:** `recent_range_guard` sozinha mantém-se ótima; removê-la piora `+0.26 p.p.` (`0/4` folds), repor `level_shift_guard` piora `+0.30 p.p.` (`1/4` folds) e usar só `level_shift_guard` piora `+0.57 p.p.` (`0/4` folds).
- **Leitura única do fold final reservado (`2022-12-02`, Regra 17, sem qualquer re-afinação posterior):**
  - **Global (500 contas):** `naive` `237.89%` (`1 242.8 €` MAE), `Sprint 2` `76.22%` (`4 293.0 €` MAE), `Secção 6` `76.46%` (`1 429.9 €` MAE), **`Final Sprint 3` `77.22%`** (`69.50%` sem conta de topo), melhorando a **mediana por conta (`68.81%` vs `69.45%` Sprint 2 / `69.87%` §6)**, igualando a §6 em **`|A| >= 100 €` (`54.75%` vs `55.41%` Sprint 2)** e reduzindo o MAE dos `volatile positive` (`1 165.0 €` vs `1 204.2 €`), embora aumente o MAE global (`2 561.2 €`, MASE `2.06`) por contas calmas de dezembro em `new level, 30+d` passarem ao LightGBM com `CV 0.3` (`5 731.5 € → 15 290.8 €`, ainda metade dos `30 183.7 €` do Sprint 2).
  - **Por segmento e grupo de anomalia (§8.3):** `drained and stopped` fica em **`0.17%`** MAPE oficial / `13.7 €` MAE (contra `84.80%` / `3 984.7 €` no Sprint 2), `near-zero / overdraft` em `97.97%` (`832.8 €` MAE no segmento; `477.1 €` MAE nos sem mudança recente), `stable positive` `25.02%` (`19.13%` nos sem mudança recente) e `volatile positive` `97.41%` (`1 165.0 €` MAE).

**Implicações:** entrega o pipeline final completo e honesto do Sprint 3 (§8 e §9) e a base para as previsões de janeiro de 2023.

### Tarefa 22. Leitura de negócio das contas perto de zero (fase 3, P1) — NOVA — CONCLUÍDA (`03_anomalies_optimization.py` §8.4)

**Justificação:** prever zero dá 97% nas contas perto de zero (39% da base) e a melhor solução dá 93,8%; a diferença vem de gerir a assimetria do denominador, não de prever melhor. Para o objetivo do banco (risco, planeamento financeiro), uma previsão de zero para quase 4 em cada 10 clientes tem pouco valor.

**Objetivo:** dizer com clareza, na apresentação, o que o MAPE oficial mede e o que não mede nestas contas, e apresentar alternativas que tenham sentido para o banco.

**Execução e resultados observados (`near-zero / overdraft` nos 4 folds de ajuste e no fold reservado `2022-12-02`):**
- Prever sempre `0 €` obtém `96.96%` (ajuste) / `97.99%` (reservado) de MAPE oficial, mas acerta `0%` dos episódios de descoberto e tem `878–920 €` de MAE.
- O pipeline final reduz o MAPE oficial (`91.26%` ajuste / `97.97%` reservado) e melhora `|A| >= 100 €` (`90.8%`), mas fá-lo prevendo **`0 €` exatos em `80.7%–83.7%` dos dias do segmento** (`86.2%–93.5%` quando `|actual| < 10 €`), captando apenas `17.9%–20.0%` dos descobertos.
- Repetir o último saldo (`naive`) tem MAPE oficial enorme (`715.6%` / `422.2%`), mas ganha em **acerto de sinal (`76.3%` / `83.7%` vs `71.0%` / `80.5%`)**, **mais de dupla a deteção de descobertos (`36.5%–44.4%` *recall*)** e tem **MAE muito inferior (`495–637 €` vs `833–841 €`)**.

**Implicações:** documenta explicitamente na secção 8.4 que o campeão do MAPE oficial deve ser acompanhado pelos alertas de descoberto do último saldo e pelas alternativas em euros da §8.2 (`T16 all-positive LightGBM` + `T15 level_change`).

---

## Fica para depois do Sprint 3

- Transformação asinh e indicador da COVID: ganho incerto e pouco tempo; ficam para a fase de otimização final, se sobrar tempo.
- Previsões finais de janeiro de 2023 para todas as contas: são da entrega final e usam o pipeline da T19.
- Escolha conta a conta nas contas perto de zero: testada no Sprint 2 e rejeitada; só volta se a nova segmentação (T3) mudar o grupo de forma clara.
- T23 e T25 se não couberem (ver lista de cortes).

## Aviso: referência dos 224 €

Não é uma tarefa de ninguém: vamos esclarecê-la na aula. Não se sabe se os 224 € (lista do Sprint 2 no README) são um erro médio ou mediano, nem se foram calculados sobre os mesmos dados. No medium, o erro médio do último saldo é 1 832 € e o do oráculo 954 €, por isso uma média de 224 € é inatingível; os erros medianos são 331 € e 141 €.

Se a avaliação final for em euros, a regra de decisão e o modelo das contas perto de zero têm de ser revistos. Até lá, seguimos o MAPE e reportamos também os erros em euros (T18).

---

## Resumo por pessoa

| Pessoa | Tarefas | Observação |
|---|---|---|
| 1 | T1, T2, T3, T4 | Carga alta; T1 e T3 são P0, T2 e T4 P1 |
| 2 | T5, T6, T7, T8, T23 | **Todas concluídas:** T5/T6 (`03_unusual_days_accounts.py`), T7/T8 (`03_typologies_purchases_t7_t8.py`) e T23 (`03_sprint2_rechecks_t23.py`: confirma rejeições two-step e auto-ts, dormant=0 no medium) |
| 3 | T9, T10, T11, T12 | T9–T12 concluídas em `notebooks/drafts/03_calendar_payday.py` (T9/T10 base ativa; T11 `tol=1` melhoria direcional + robustez em euros; T12 rejeitada na previsão e mantida para T7/negócio) |
| 4 | T13, T14, T15, T16, T21, T24, T25 | **Todas concluídas:** T16, T21 no notebook 03; T13 (`03_arima_residuals.py`), T14 (`01_data_preparation.py`), T15 (`03_gbm_features_t15.py`), T24 (`03_sarimax_t24.py`: integrada na §8) e **T25** (`04_final_forecasts.py`) |
| 5 | T17, T18, T19, T20, T22 | **Todas concluídas em `03_anomalies_optimization.py` (§§0–9):** T17 (integração total + execução limpa `198` células, `0` erros), T18/T20 (métricas+ICs), T19 (`+ T5 + T24 + CV 0.3`, `558.91%` ajuste / `77.22%` reservado, mediana `68.81%`), T22 (auditoria near-zero vs `0 €` e `naive`) |

Se a Pessoa 4 ficar sobrecarregada, T24 pode passar para a Pessoa 2 (depois de T5 e T6) e T25 para a Pessoa 5 (depois da T19).

## Checklist de arranque (fase 1)

- [x] T17: esqueleto do 03 com 4 folds de ajuste e o fold final reservado
- [x] T18: `evaluate` com euros, sMAPE, MASE e resultados por conta e janela
- [x] T20: bootstrap por conta e regra 12 atualizada
- [x] T21: números do Sprint 2 reconciliados e D10 revista
- [x] T9: tabela de calendário partilhada
- [x] T10: dia de pagamento por conta
- [x] T1: pontos de mudança com `ruptures`
- [x] T5: limpeza Hampel de picos isolados (`-0.261 p.p.` perto de zero; rejeitada no LightGBM)
- [x] T6: pontuação de anomalia por conta (`IsolationForest`, `LOF`, matrix profile em amostra fixa)
- [x] T13: diagnóstico dos resíduos do ARIMA (`03_arima_residuals.py`)

---

## 2. Resumo do Projeto e Decisões de Modelação (Sprints 1–3)

### 2.1 Enquadramento e descobertas estruturais (Sprint 1)
O objetivo (`problem-description.md`) é prever **30 dias consecutivos de saldos diários de fecho** por conta (50 contas em *small*, 500 em *medium*, ~10 000 em *large*) para apoiar gestão de risco, ofertas proativas e planeamento financeiro do cliente, sendo a métrica oficial do desafio o MAPE.

A preparação e EDA do Sprint 1 revelaram cinco factos que moldaram toda a arquitetura:
- **Quebra de convenção de calendário em `2022-08-07`:** antes dessa data, cada coluna guardava o fecho do dia anterior, e `2022-08-05` somava dois fechos consecutivos. Corrigir esta anomalia de raiz evitou distorcer todos os lags, dias da semana e ciclos mensais.
- **Valores em falta (`~1%`):** ocorrem exclusivamente no início da série (contas abertas mais tarde), sem falhas internas — logo **sem imputação**.
- **Física bancária da série:** `0%` de movimentos ao fim de semana (segunda a sexta); padrão mensal em **"dente de serra"** (pensões ao dia 8 ou dia útil seguinte com duplicação em Julho/Dezembro; salários nos últimos dias úteis; saídas concentradas nos dias 1–5); contas mutuamente independentes.
- **Zona crítica perto de zero:** `22%` das observações são saldos negativos, `17%` estão dentro de `€100` de zero e `358/500` contas cruzam zero (descobertos com mediana de 8 dias).
- **Não-estacionariedade local:** comportamento diário próximo de *random walk* com reversão mensal à média e mudanças de nível frequentes (~50% das contas mudaram de patamar nos últimos ~2 meses). A diferenciação sazonal tradicional sobre-diferenciou e piorou previsões.

### 2.1b Modelos e Testes do Tratamento Inicial (Sprint 1) → Decisões
Além da limpeza estrutural (reparação de `2022-08-05`, realinhamento do calendário e decisão de não imputar os `1.07%` de valores em falta iniciais), o Sprint 1 aplicou uma bateria de testes estatísticos que fundamentaram todas as escolhas de modelação:

| Modelo / Teste Aplicado (Sprint 1) | Evidência Empírica Verificada | Tomada de Decisão Resultante |
| :--- | :--- | :--- |
| **Eta-quadrado ($\eta^2$) + Feriados PT (`holidays`)** | Dia do mês explica `~60%` das grandes entradas; dia da semana `~45%` da atividade; mês `<5%`; fins de semana = `0%` atividade. | Construir regressores determinísticos de calendário (`T9`/`T10`) em vez de sazonalidade anual genérica. |
| **MSTL e STL robusta (§9, D17/D17b)** | STL robusta marcou `86 689` dias (`~15%`) como *outliers* por meses de duração variável; diferenciação sazonal ($D=1$) aumentou a variância. | Rejeitar diferenciação sazonal e substituir STL por Hampel+reversão (`T5`) no Sprint 3. |
| **ADF + KPSS (§10) e Zivot–Andrews (D16)** | Em níveis: `47.8%` conflituosos (mudanças de nível), `29.4%` raiz unitária, `21.4%` estacionários; em 1.ªs diferenças: **`99.0%` estacionários**. | Usar diferenciação $d=1$ em ARIMA/SARIMAX e deteção explícita de quebras estruturais (PELT em Sprint 3). |
| **Lo–MacKinlay Variance Ratio (D18)** | VR mediana cai de `0.75` (5d úteis) para `0.24` (21d) e `0.13` (63d); `84.2%` das contas significativamente $< 1$ a 1 mês. | Comportamento próximo de *random walk* diário, mas forte reversão à média mensal → perfis mensais e janelas longas (365d). |
| **AR(AIC) + Ljung–Box + ARCH-LM (§11–12)** | Ordem AR mediana `7`; após pré-branqueamento, `27.0%` das contas mantêm efeitos ARCH (`36.8%` em bruto). | Confirma *clustering* de volatilidade (períodos calmos vs dias de salário/débitos) e variância não-constante. |
| **Teste BDS (D20)** | `37.5%` (dim 2) e `43.5%` (dim 3) das contas rejeitam resíduos i.i.d. após AR(5). | Confirma estrutura não-linear remanescente → justifica modelos globais não-lineares (`LightGBM`) nas contas voláteis. |
| **CCF pré-branqueada (§14) + Permutação (D5)** | Correlações cruzadas significativas ao nível do acaso (`~5%`). | Contas tratadas como independentes (dispensa VAR multivariado entre contas e permite paralelismo). |
| **PCA (80% var.) + K-Means / GMM + `tsfresh` (D14/D14b)** | K-means (`k=2`) explica apenas `0.34` da dificuldade de previsão vs **`0.52`** das **4 regras de negócio**. | Adotar segmentação por regras de domínio em vez de *clustering* não supervisionado. |
| **Transformações `asinh` e Yeo–Johnson (D19)** | `asinh` reduz assimetria mediana de `1.422 → 0.474` e curtose `2.312 → 0.892`. | Diagnosticada no Sprint 1, mas ainda não aplicada nos modelos (candidata prioritária em Trabalhos Futuros). |

### 2.2 Por que segmentação por regras e não *clustering*?
No Sprint 1/2 testou-se `PCA + k-means` (`k=2`, 18 variáveis), que explicou apenas **`0.34`** da dificuldade de previsão, contra **`0.52`** explicado pelas **4 regras de domínio**. A razão é estrutural: um modelo único (ou clusters puramente estatísticos) mistura contas cujo erro é dominado por **explosão de denominador perto de zero** com contas onde o desafio é **capturar o nível estável + picos salariais** ou **volatilidade recorrente**.

### 2.3 Mapa de Populações-Alvo → Modelos Escolhidos e Justificação

| População-alvo (regra de negócio) | Peso aprox. (`medium`) | Modelo final escolhido | Por que este modelo e não outro? |
| :--- | :---: | :--- | :--- |
| **`dormant`** (atividade `< 5%`) | `0.2%` (`0` nos folds de tuning) | **Último saldo (`last balance`)** | Sem movimentos relevantes, o nível atual é praticamente exato. Qualquer modelo complexo só introduziria variância (a validar no dataset de 10k). |
| **`near-zero / overdraft`** (`>25%` dias `\|B\|<€100` ou `>25%` negativos) | `~39%` | **Perfil de calendário alinhado ao *payday*** (`tol=1`, mediana ponderada por MAPE `w = 1/(\|B\|+1)`, *gate* de concordância de sinal `q` calibrado causalmente, apenas `recent_range_guard`) **+ limpeza `T5`** (Hampel + reversão) | 12 níveis constantes e 6 modelos *two-step* (sinal + magnitude) não conseguiram bater `€0` (`96.96%`). Perto de zero, **errar o sinal faz o MAPE explodir**; por isso, só prever quando o histórico concorda no sinal (`> q`) e abster-se em `€0` caso contrário foi a única estratégia que bate consistentemente `€0` (`91.26%` nos 4 folds). A limpeza `T5` remove picos *pass-through* de 1–2 dias (`0.323%` dos dias) e ganha `4/4` folds (`-0.261 p.p.`). |
| **`stable positive`** (`CV < 0.3` na combinação final §8; antes `0.5`) | `~28%` (a `0.5`) | **`SARIMAX` por conta (janela completa de 365d + calendário `T9` + janela de *payday* `T10`)** | Contas com nível persistente e pulsos mensais regulares. `AutoARIMA`/`ETS` com sazonalidade semanal pioraram (atividade seg–sex não equivale a ciclo de saldo de 7 dias). Truncar a janela ao último regime (`T4`) piorou porque o modelo deixa de aprender a reversão pós-salário. Adicionar regressores determinísticos `T9` + *payday* causal `T10` (`T24`) reduziu `-1.50 p.p.` no MAPE oficial global (`-5.49 p.p.` no segmento, IC95 abaixo de zero) com `0` disparos de instabilidade; embora isolado ganhe `2/4` folds, integrado com `T5` e `CV 0.3` na §8 passa a Regra 12. |
| **`volatile positive`** (`CV >= 0.3` em §8; antes `0.5`) | `~33%` (a `0.5`) | **`LightGBM` global** (`objective="l1"`, pesos MAPE `typical/(\|A\|+1)` com teto `10`, 15 folhas, 300 árvores + *zeroing* calibrado por fold) | O *pooling* entre contas aprende o padrão de calendário e dente-de-serra onde o ARIMA univariado falha redondamente (`89%` vs `243%` do Naive no Sprint 2). Baixar o limiar de `CV` de `0.5` para `0.3` deslocou contas moderadamente voláteis do SARIMAX para o LightGBM, ganhando nos 4 folds de tuning junto com `T5 + T24` (`-2.93 p.p.`, `3/4` folds). |
| **Anomalia: `drained and stopped`** (PELT `l1`, `pen = 5 log n`, `§4.2–4.3`) | `2` contas a `2022-12-01` (`152`, `328`) | **Override para `last balance`** | Substituiu o indicador ad-hoc de 20% do Sprint 2 (que falhava em 3 de cada 4 contas salariais normais) e eliminou o `level_shift_guard` manual (`-0.33 p.p.`, `4/4` folds). Neste grupo, o override reduziu o erro no fold reservado de **`84.80% / €3 985`** para **`0.17% / €13.7`**. |
| **Outros grupos PELT** (`new level`, `steady trend`) | ~50% das contas | **Sem override** (segue o modelo do segmento) | Dar medianas recentes ou projeções de tendência a estes grupos explodiu o MAPE (`+271 p.p.`, `0/4` folds). |

### 2.4 Principais ideias testadas e rejeitadas (e porquê)
O ponto forte do Sprint 3 foi a disciplina estatística (**Regra 12**: melhorar MAPE oficial em ≥3/4 folds, sem piorar a mediana nem `|actual|>=100`, e com IC 95% favorável):
- **Escolha de modelo por conta em `near-zero` (`T21`):** `+10.6 p.p.`, `0/4` folds — duas janelas pré-corte são demasiado ruidosas para distinguir contas realmente planas de contas temporariamente planas.
- **Modelos *two-step* sinal + dimensão (Sprint 2 §5 e reteste `T23`):** `0/4` folds nas 6 configurações (`+1.7` a `+73.6 p.p.`).
- **Features automáticas `tsfresh` (Sprint 2 §10 e `T23`):** falharam a Regra 12 sob o offset `+€1` (`+0.58 p.p.` global em `1/4` folds, IC `[-0.17, +1.28]`, piorando a mediana `+1.20 p.p.`, apesar de baixar o MAE `-€79.6`).
- **Truncar o histórico ao regime atual (`T4`):** piorou o ARIMA (`+0.06 p.p.`, `+€108` MAE) e o perfil `near-zero` (`+1.92 p.p.`, `0/4` folds).
- **Limpeza de picos `T5` no LightGBM (`volatile`):** piorou (`+0.72 p.p.` só features; `+3.05 p.p.` features + alvos), porque grandes movimentos em contas voláteis contêm sinal útil.
- **Débitos recorrentes (`T12`) na previsão:** geraram dupla contagem em adição direta (`+1.56 p.p.`) e falharam no LightGBM (`+0.83 p.p.`, `1/4` folds); mantiveram-se com grande valor para o diagnóstico de saídas discricionárias (`T7`) e reporte de negócio.
- **4 grupos causais no LightGBM (`T15`):** nenhum passou a Regra 12 no MAPE oficial (todos venceram `2/4` folds: `payday_clock -0.23 p.p.`, `calendar +0.16 p.p.`, `spending_speed +0.20 p.p.`, `level_change +0.11 p.p.`, diagnóstico `all_4_groups -0.32 p.p.`), embora **`level_change` tenha reduzido o MAE em `-€240.2`** (`-€751.2` em voláteis) e **`payday_clock` em `-€212.0`** (`-€661.6` em voláteis, `-1.05 p.p.` mediana) — prova clara da tensão entre MAPE oficial e erro em euros.

### 2.5 Resumo dos números finais (`medium-dataset.csv`, 500 contas — execução de `10/12/2026`)

> **Verificação técnica:** `notebooks/03_anomalies_optimization.ipynb` correu de ponta a ponta em `10/12/2026` (`198` células: `85` de código, `113` markdown, **`0` erros**, **`0` células por executar**). Pequeno detalhe de rigor causal registado para melhoria: em `near_forecast_clean`, a deteção `T5` é aplicada a `B[:, :e]` antes de fatiar `e - 60` e `e - 30` para calibrar `(q, s)` (sem qualquer fuga para o conjunto de teste `>= e`).

| Conjunto de avaliação | Sistema | MAPE oficial (+1€) | Sem conta de topo | Mediana por conta | MAPE `\|A\|>=100€` | WAPE | MAE (€) | MASE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 folds de tuning** | Naive (`last balance`) | `860.27%` | — | `70.13%` | `92.37%` | `13.23%` | `€2 471.6` | `1.00` |
| **4 folds de tuning** | Secção 6 (melhor anterior, CV 0.5) | `561.84%` | — | `70.01%` | `54.71%` | `16.55%` | `€3 071.5` | `1.31` |
| **4 folds de tuning** | **Final Sprint 3** (`+T5+T24+CV 0.3`) | **`558.91%`** (`-2.93 p.p.`, 3/4) | `-2.14 p.p.` | **`69.70%`** | **`53.58%`** | `15.18%` | `€2 849.6` | `1.15` |
| **4 folds de tuning** | Alternativa Euros (`+CV 0.3 + all-pos GBM`) | `559.35%` | `-1.59 p.p.` | **`69.38%`** | **`53.52%`** | `14.10%` | **`€2 626.0`** | `1.04` |
| **Fold reservado (`2022-12-02`)** | Naive (`last balance`) | `237.89%` | `223.75%` | `60.02%` | `72.23%` | `5.66%` | **`€1 242.8`** | `1.00` |
| **Fold reservado (`2022-12-02`)** | Pipeline Sprint 2 | **`76.22%`** | **`68.64%`** | `69.45%` | `55.41%` | `19.53%` | `€4 293.0` | `3.45` |
| **Fold reservado (`2022-12-02`)** | Secção 6 (CV 0.5) | `76.46%` | `68.88%` | `69.87%` | `54.75%` | `6.51%` | `€1 429.9` | `1.15` |
| **Fold reservado (`2022-12-02`)** | **Final Sprint 3** (CV 0.3) | `77.22%` | `69.50%` | **`68.81%`** | **`54.75%`** | `11.65%` | `€2 561.2` | `2.06` |

### 2.6 Fraudes e Movimentos Estranhos Identificados (`T5`, `T6`, `T7`, `T8`)

> **Nota de rigor:** os dados são **fictícios** e contêm apenas **saldos líquidos diários de fecho**, sem contrapartes, canais ou registos individuais de transação. Os resultados abaixo são **assinaturas estatísticas compatíveis com tipologias suspeitas**, e não confirmações de fraude.

- **Auditoria às 14 tipologias (`03_s5_t8_typology_observability.csv`):** **`6`** diretamente rastreáveis nos saldos (`account draining`, `pass-through / money mules`, `reactivated dormant`, `unexplained inflows` como proxy fora do *payday*/subsídios, `weekend movements`, `change of pattern`), **`2`** proxies parciais (`bust-out`, `structuring`) e **`6`** não observáveis sem dados transacionais (`fabricated amounts`, `transfers/cycles`, `salami slicing`, `funnel accounts`, `kiting`, `pension/payroll fraud`).

| Assinatura / Indicador | `2022-11-01` | `2022-12-01` | Contas / Casos Verificados |
| :--- | :---: | :---: | :--- |
| **`drained_and_stopped`** (`T8`) | `3` (`1` prov.) | **`6`** (`3` prov. ≤30d) | **`328`** (`2022-11-28`, `€133 406.07 → -€2.29`), **`152`** (`2022-08-20`, `€4 778.28 → -€7 230.38`), `305`, `161`, `270`, `443`. *(Na regra PELT mais restrita da §4.3: apenas `152` e `328`.)* |
| **`pass_through`** (`>=€2 500`, `<=2d`, fora de *payday*) | `66` (`17` ≥2×) | **`70`** (**`17`** ≥2×) | **`328`** (2 episódios antes de drenar: `2022-11-15` `+€101 761.69` pico `€235 118.78` em `1d`; `2022-11-24` `+€101 761.69` → `-€2.29`), **`11`** (`+€110 856.34`, `2d`), **`398`** (`+€98 781.25`, `1d`), **`190`** (`+€95 513.19`, `1d`), `330`, `95`. |
| **`off_payday_unexplained_inflows`** (`>=2`) | `63` | **`67`** | Entradas `>= max(€1 000, p99, 5×escala)` fora de `T10` e meses jul/dez. |
| **`bust_out_overdraft`** (`>=15d` profundos) | `19` | **`18`** | Descoberto profundo prolongado que fecha em `<= €0`. |
| **`structuring_round_proxy`** | `11` | **`11`** | Múltiplos exatos de `€100` `>= 20%` ou `>= 2` entradas entre `€9 000–€9 999.99`. |
| **`reactivated_dormant`** (`>=90d` plana) | `6` | **`6`** | Contas imóveis `>=90d` que retomam atividade ou saltam `>=€500`. |
| **`weekend_movers`** | `0` | **`0`** | Confirma integridade da reparação de calendário do Sprint 1. |
| **Picos isolados `T5`** (`hw=15, k=6, R=2`) | `1 654` dias (`0.323%`) | — | Em `298` contas (vs `~15%` na STL); capta o pico de `2022-11-15` da conta `328`. |
| **Score global `T6`** (`IsolationForest` + `LOF`) | Top-10 | — | Top-4: **`311`**, **`152`**, **`221`**, **`307`** (conta `328` fica no rank `161`/`215`, provando complementaridade com `T5`/`T8`). |
| **Grandes saídas discricionárias `T7`** | `455/500` (`91.0%`) | — | Mediana `1.057/ano` (`€1 238.75`): `0.705/ano` em `stable`, `1.070` em `near-zero`, `1.409` em `volatile`. |

---

## 3. Guia Claro das Métricas e Análise Crítica

### 3.1 Como ler cada coluna das tabelas de métricas

| Coluna na tabela | O que calcula (intuição) | Como interpretar na prática |
| :--- | :--- | :--- |
| **`MAPE (official)`** | Média de $\frac{100 \times \|A_t - F_t\|}{\|A_t\| + 1}$ em todas as contas e 30 dias (`+€1` evita divisão por zero). | É a métrica oficial de competição. **Atenção:** é altamente sensível a contas com saldos perto de `€0` — uma única conta pode alterar a média global em centenas de pontos percentuais. |
| **`without largest contributor`** | O mesmo MAPE oficial retirando a 1 conta com maior erro absoluto no período (`499` contas). | Mede se um ganho/perda é **real na carteira** ou apenas ruído causado por um único cliente extremo (ex.: no fold de Novembro de tuning, 1 conta domina o agregado; no reservado cai de `77.22%` para `69.50%`). |
| **`median per-account MAPE`** | Calcula o MAPE de cada uma das 500 contas e toma a **mediana** (o cliente "típico"). | É o melhor indicador da qualidade para o **cliente médio**, imune a *outliers*. Quanto mais baixo, melhor o modelo no grosso da carteira. |
| **`MAPE \|actual\|>=100`** | MAPE oficial apenas nos dias em que o saldo real está a pelo menos `€100` de zero. | Isola o desempenho de previsão **fora da zona patológica perto de zero**, onde erros de poucos euros não distorcem a percentagem. |
| **`WAPE`** | $\frac{100 \times \sum \|A_t - F_t\|}{\sum \|A_t\|}$ (erro total em euros a dividir pelo volume total de saldos). | É o "MAPE ponderado por saldo": diz que percentagem do **volume financeiro total do banco** estamos a errar. Dá peso proporcional às contas maiores. |
| **`MAE (EUR)`** | Média de $\|A_t - F_t\|$ em euros. | Erro médio em euros por conta/dia. Fundamental para risco e tesouraria, mas dominado pelas contas de maior saldo. |
| **`median AE (EUR)`** | Mediana de $\|A_t - F_t\|$ em euros. | Erro típico em euros numa conta/dia comum (cerca de `€247–€360`). |
| **`sMAPE`** | Erro percentual simétrico com $(\|A_t\| + \|F_t\|)/2$ no denominador (`0%` a `200%`). | Penaliza igualmente sub-previsão e sobre-previsão, mas quando `F_t = 0` e `A_t != 0` dá automaticamente `200%` — por isso o nosso pipeline (que prevê `€0` muitas vezes em `near-zero`) tem `sMAPE ~102%` vs `62%` do Naive. |
| **`MASE vs last balance`** | $\text{MAE}_{\text{modelo}} / \text{MAE}_{\text{naive}}$. | **Regra de ouro em euros:** `< 1.0` significa que batemos o `last balance` em euros; `> 1.0` significa que em euros puros o último saldo conhecido ainda erra menos! |
| **`IC 95% (bootstrap)`** | Intervalo de confiança emparelhado por conta da diferença `(candidato - referência)`. | Se o intervalo está **todo abaixo de 0** (ex.: `[-7.40, -0.07]`), a melhoria é estatisticamente consistente entre clientes e não sorte de poucas contas. |
| **`Regra 12` & `Regra 17`** | **Regra 12:** aceitar só se melhorar ≥3/4 folds, sem piorar mediana nem `>=€100` e com IC favorável. **Regra 17:** o fold `2022-12-02` só pode ser lido **uma única vez** no final. | Garante que não fazemos *overfitting* nem *cherry-picking* de modelos. |

### 3.2 Análise crítica às métricas (o que realmente revelam)

1. **A armadilha matemática do `€0` em `near-zero` (descoberta chave do `T22`):**
   - Sob MAPE (`+€1`), prever `F_t = 0` garante sempre um erro limitado a `< 100%` ($\frac{|A|}{|A|+1} < 100\%$), enquanto prever o saldo real com pequeno desvio ou sinal trocado pode gerar `500%–5000%`.
   - Resultado verificado na auditoria `03_s8_t22_near_zero_audit.csv` (`notebooks/03_anomalies_optimization.py`, §8.4): o pipeline final obtém `91.26%` (tuning) / `97.97%` (reservado) contra `715.56% / 422.19%` do Naive, **mas à custa de prever exatamente `€0` em `83.7%` (tuning) e `80.7%` (reservado) dos dias** (`86.2%–93.5%` quando `|A|<€10`).
   - **Impacto de negócio severo:** o *recall* de descoberto (*overdraft*) é de apenas **`17.9%–20.0%`** (vs **`36.5%–44.4%`** no Naive!), a concordância de sinal é pior que o Naive (`71.0%–80.5%` vs `76.3%–83.7%`) e o MAE em `near-zero` é pior que o Naive (`€833–€841` vs `€495–€637`). Isto é um **artefacto da função de avaliação (MAPE)** — e documentá-lo de forma transparente no relatório final é um dos maiores diferenciais técnicos do trabalho.
2. **Conflito estrutural entre MAPE e Euros (`MASE > 1`):**
   - No fold reservado, o pipeline final esmaga o Naive no MAPE (`77.22%` vs `237.89%`) e em `|A|>=100€` (`54.75%` vs `72.23%`), mas perde no MAE (`€2 561.2` vs `€1 242.8`, `MASE = 2.06`).
   - Porquê? Porque o `LightGBM` foi treinado com pesos MAPE (`1/(|A|+1)`) e *loss* L1, concentrando a capacidade nas contas de baixo/médio saldo e aceitando desvios maiores em contas de dezenas/centenas de milhares de euros. Se o banco valorizar euros/tesouraria, as alternativas da Secção 8.2 (`+ all-positive LightGBM`, com `MASE 1.02–1.04` e `MAE €2 587–€2 626` nos 4 folds) oferecem um compromisso muito mais equilibrado.
3. **A lição honesta do fold reservado (`2022-12-02`):**
   - O `Final Sprint 3` venceu em **mediana (`68.81%` vs `69.45%` Sprint 2 / `69.87%` §6)**, igualou a §6 em **`|A|>=100€` (`54.75%`)**, melhorou os **`volatile positive` (`€1 165.0` vs `€1 204.2`)** e manteve **`drained & stopped` (`0.17%` vs `84.80%`)**.
   - Contudo, baixar o corte de `CV` de `0.5` para `0.3` deslocou contas calmas com mudança recente de nível (`new level, 30+d`) em Dezembro do `SARIMAX` para o `LightGBM`, subindo o MAE desse grupo de `€5 731.5` para `€15 290.8` e o MAE total de `€1 429.9` (Secção 6) para `€2 561.2` (ainda muito abaixo dos `€4 293.0` do Sprint 2). Isto demonstra o risco de fronteiras rígidas (*hard thresholds*) entre modelos.
4. **Limitação dos 4 folds de tuning:**
   - Os cortes (`2021-12-31`, `2022-09-02`, `2022-10-02`, `2022-11-01`) concentram-se no outono e em Janeiro, deixando sub-representados meses com dinâmicas específicas (férias de verão, subsídio de férias em Julho, Natal em Dezembro).

---

## 4. Trabalhos Futuros

### 4.1 O que poderíamos ter feito diferente na Preparação e Sprint 1
- **Modelar fluxos líquidos diários ($\Delta B_t = B_t - B_{t-1}$) em paralelo com níveis ($B_t$):** o saldo bancário é o integral acumulado de depósitos e despesas; o sinal físico está nos **fluxos** (salário que entra, renda que sai), enquanto o nível é um passeio aleatório. Prever fluxos e integrar $\hat{B}_{t+h} = B_t + \sum_{k=1}^{h} \widehat{\Delta B}_{t+k}$ (com amortecimento de deriva) preserva naturalmente o patamar atual da conta após uma mudança de regime.
- **Transformação `asinh(B / s)` (seno hiperbólico inverso):** ao contrário de `log(B)` (que falha com negativos e zero), $\text{asinh}(B / s)$ comporta-se como linear perto de zero e logarítmica nas caudas positivas e negativas, estabilizando a variância entre contas de `€50` e `€500 000` sem criar descontinuidades.
- **Re-indexação em dias úteis bancários + feriados oficiais portugueses:** como `0%` das transações ocorre ao fim de semana, incluir sábados e domingos nos modelos temporais dilui autocorrelações e distorce lags (`lag 7` ≠ `5` dias úteis). Modelar apenas em calendário bancário útil (com feriados PT oficiais que deslocam *paydays* e débitos) e fazer *forward-fill* nos fins de semana é mais limpo e reduz ~28% o número de passos de previsão efetivos (de 30 dias corridos para ~21–22 dias úteis).
- **Deteção de drenagem gradual (*ramps*), não apenas degraus:** o PELT `l1` deteta muito bem quebras abruptas de nível, mas tem dificuldade com contas em esvaziamento lento (tendência linear contínua). Combinar PELT com regressão linear segmentada ou teste de Mann-Kendall cobriria esse ângulo.
- **Enriquecimento de features de perfil logo no Sprint 1:** capturar a assimetria de fluxos (rácio entradas/saídas), concentração de movimentos por dia do mês (entropia do calendário de conta) e persistência de descoberto.

### 4.2 O que poderíamos ter feito diferente no Sprint 2 (validação e arquitetura)
- **Validação *rolling-origin* ao longo de 12 meses completos e causalidade estrita na limpeza `T5`:** testar 12 cortes mensais (um por mês do ano) para eliminar viés sazonal e avaliar explicitamente Julho e Dezembro (subsídios). Em paralelo, recalcular `detect_reverting_spikes` estritamente dentro de cada janela interna (`e - 60`, `e - 30`) na função `near_forecast_clean` garante causalidade 100% isolada na calibração de `(q, s)`.
- **Otimização multi-objetivo / perda alinhada ao negócio:** treinar uma versão orientada ao **negócio bancário** (ex.: perda assimétrica que penaliza falhar um descoberto + Huber/WAPE para euros), apresentando lado a lado a solução "campeã de MAPE" e a solução "pronta para produção no banco" (reforçada pelo diagnóstico `T22`: `80.7%–83.7%` de previsões `€0` em `near-zero`).
- **Mistura suave (*soft-gating / stacking*) em vez de corte rígido em `CV = 0.3` ou `0.5`:** em vez de trocar bruscamente de `SARIMAX` para `LightGBM` num único limiar (o que causou o salto de MAE em Dezembro, `€1 429.9 → €2 561.2`), combinar ambos via peso contínuo $w(\text{CV}, \text{estabilidade}, \text{tamanho})$ aprendido por meta-modelo regularizado.
- **Intervalos de previsão não-paramétricos (`T25` — *Conformal Prediction* / *Block Bootstrap*):** o diagnóstico `T13` provou que `0%` das contas passam o teste de normalidade de Jarque-Bera (curtose excessiva mediana `99.3`); intervalos gaussianos do ARIMA não são válidos, sendo obrigatórios intervalos empíricos/conformais para quantificar risco de descoberto (`P(B < 0)`).

### 4.3 Modelos que faziam sentido face à EDA inicial e não foram testados

1. **Modelos de Duas Partes (*Hurdle* / *Zero-Inflated* / Intermitentes sobre $\Delta B_t$)**
   - *Por que faz sentido pela EDA:* a maior parte dos dias tem variação nula ou residual, interrompida por saltos grandes e assimétricos em datas específicas (salários, pensões, rendas). Um modelo *Hurdle* prevê primeiro a probabilidade de movimento relevante (classificador) e depois a distribuição/magnitude do salto — muito mais fiel ao processo gerador real do que regressão direta de níveis.
2. **Modelos Estruturais de Espaço de Estados (*Unobserved Components Model* / *Dynamic Linear Models* com inovações *Student-t*)**
   - *Por que faz sentido pela EDA:* o `T13` mostrou caudas extremamente pesadas (curtose ~99) e a EDA mostrou meses de comprimento variável (28–31 dias). Um modelo de espaço de estados com nível local + termos de Fourier mensais + dummies exatas de *payday* e **erros *Student-t*** (em vez de gaussianos) evita que um único pico *pass-through* distorça o nível estimado.
3. **Modelos Globais de Deep Learning com Covariáveis Futuras Conhecidas (TFT — *Temporal Fusion Transformer*, N-BEATSx / N-HiTS, PatchTST)**
   - *Por que faz sentido pela EDA:* temos centenas a 10 000 contas com o mesmo padrão mensal em dente-de-serra e covariáveis futuras **100% conhecidas** (`T9`, `T10`, feriados, dia útil do mês). O **TFT** ou **N-HiTS** aprende representações partilhadas em toda a carteira e produz **previsões multi-quantil (`P10`, `P50`, `P90`)** nativamente — permitindo usar `P50` para previsão pontual e `P10` para alerta precoce de descoberto.
4. ***Time-Series Foundation Models* (Chronos / TimesFM / Moirai) em *zero-shot* ou *fine-tuning***
   - *Por que faz sentido pela EDA:* excelente *benchmark* moderno para séries diárias heterogéneas (especialmente em `medium` e `large`), com suporte crescente a covariáveis externas (ex.: Chronos-2 / TimesFM com covariáveis) e previsão probabilística direta sem ajuste manual por conta.
5. **CatBoost / GBDT Multi-Quantil sobre `asinh(B/s)` ou $\Delta B_t$ com saída multi-horizonte direta (1 modelo por horizonte ou *embedding* de horizonte)**
   - *Por que faz sentido pela EDA:* o LightGBM atual trata o horizonte apenas como feature num modelo global L1 de níveis; testar CatBoost com *ordered boosting* sobre `asinh` (ou fluxos) + perda *Quantile/Huber* reduziria o sobreajuste a contas de grande escala e estabilizaria o MAE.
6. **Modelos de Mudança de Regime Probabilísticos (HMM / *Bayesian Online Change-Point Detection* — BOCPD)**
   - *Por que faz sentido pela EDA:* o PELT tem um ponto cego nos últimos ~30 dias (onde `new level, last 30 days` não pode ser detetado com confiança). Um modelo BOCPD atualiza em tempo real a probabilidade de mudança de regime a cada novo dia, permitindo um *shrinkage* gradual em direção ao novo nível em vez de uma regra binária tudo-ou-nada.
7. **Deteção de Fraude / Anomalias baseada em *Autoencoders* Temporais ou Grafos Transacionais (`GNNs`)**
   - *Por que faz sentido pela EDA:* a auditoria `T8` demonstrou que `6` das `14` tipologias de fraude (ciclos entre contas, *funnel accounts*, *salami slicing*, *kiting*, fraude de pensões e montantes fabricados) são invisíveis em saldos líquidos diários. Quando existirem metadados transacionais (movimentos brutos, contrapartes/IBAN, canal e hora), *Graph Neural Networks* sobre redes de transferências e *Autoencoders* sequenciais permitem detetar anéis de *money mules* e desvios comportamentais em tempo real.

---

## 5. Proposta de Roadmap de Implementação (Decisão da Equipa)

Este guia foi estruturado para ser lido em 3 minutos e servir de base à decisão da equipa sobre **o que é obrigatório fechar antes de `17/12`**, **o que vale a pena testar ainda este semestre** e **o que fica documentado como evolução futura para o banco**.

### Fase A — Obrigatório antes da Entrega Final (`17/12/2026`)
Sem estes itens a entrega final fica incompleta face ao plano e ao enunciado:

| ID | O que fazer | Ficheiro / Alvo | Critério de Fecho |
| :---: | :--- | :--- | :--- |
| **A1** | Sincronizar texto dos notebooks `01` (`T14`) e `03` (`§§7.3–8.3`) e `README.md` com os CSVs finais | `notebooks/01_data_preparation.py` & `03` → `.ipynb` | **Concluído:** `.ipynb` atualizados via `jupytext --update` preservando todos os outputs. |
| **A2** | Esclarecer referência `€224` na aula | Apresentação / Relatório | Confirmar se `€224` é MAE ou MedAE e se é no mesmo dataset (`T14` já concluída). |
| **A3** | Implementar **`T25` (Intervalos de Previsão Empíricos)** | `notebooks/04_final_forecasts.py` | **Concluído (`medium`):** cobertura `75.85%` (80%) / `94.39%` (95%) no fold reservado; *recall* de descoberto `100%` (`P>=0.25`). |
| **A4** | **Notebook de Produção (`large` ~10 000 contas) + Previsões Jan 2023** | `notebooks/04_final_forecasts.ipynb` (`data/final/`) | **Pronto e validado em `medium`** (paridade exata `558.91%` / `77.22%`, `500×30` exportado); falta apenas mudar `DATA_PATH` para `large-dataset.csv` no ThinkStation PGX e auditar `dormant`. |
| **A5** | Apresentação e visuais finais (incluindo leitura de negócio `T22`) | Slides / `reports/` | Explicar claramente o ganho em MAPE, o compromisso com euros (`MASE`) e a recomendação de alertas de descoberto em paralelo. |

### Fase B — Melhorias Opcionais de Alto Retorno (Concluídas e avaliadas em `case-study-iii-phase-draft`)
Implementadas em `notebooks/drafts/04_phase_b_experiments.py` (`data/phase_b/`) contra a V1 (`558.91%` tuning / `77.22%` reservado):

| ID | Iniciativa | Problema que Resolve | Resultado Quantificado (4 Folds Tuning + Reservado) | Critério de Aceitação (Regra 12) |
| :---: | :--- | :--- | :--- | :--- |
| **B1** | ***Soft-gating* contínuo entre `SARIMAX` e `LightGBM`** | Testar suavização contínua na fronteira `CV = 0.3`. | `SARIMAX↔vo LGB`: `+0.08 p.p.` (`2/4`, `CI [-0.49, +0.75]`); `allpos`: `+0.61 p.p.` (`1/4`), MAE **`-€216.3`** (`MASE 1.042`). | **REJEITADO** no MAPE oficial (alternativa em euros documentada). |
| **B2** | **Transformação `asinh(B / s)` no `LightGBM`** | Comprimir caudas extremas sem perder sinal perto de zero. | `dev`: `-0.06 p.p.` (`CI [-0.32, +0.19]`, `+€139` MAE); `abs`: `-1.46 p.p.` (`CI [-3.48, +0.16]`, mediana `+1.88 p.p.`, reservado `73.13%` / MAE `€3,201`). | **REJEITADO** (IC cruza 0 / piora mediana ou MAE). |
| **B3** | **Detetor de drenagens graduais (*Mann–Kendall + Theil–Sen*)** | Captar esvaziamentos em rampa falhados pelo PELT (`204`, `349`, `408`). | Deteta `15` contas a `2022-12-31`; *overrides* pioram MAPE (`+0.44` a `+4.52 p.p.`, `0–1/4` folds). | **REJEITADO** para previsão; **INTEGRADO exclusivamente na tabela de risco** (`04_jan2023_slow_drain_accounts.csv`). |
| **B4** | **Re-indexação em dias úteis bancários (`B4_all` + *ffill*)** | Eliminar diluição de lags nos fins de semana (`0%` atividade). | **`555.93%` (`-2.98 p.p.`, `CI [-6.64, -0.13]`, `3/4` folds)**, mediana **`65.61%` (`-4.09 p.p.`)**, `>=€100` **`51.70%` (`-1.88 p.p.`)**, MAE **`€2,758.59` (`-€91.0`)**; reservado **`75.55%`** / mediana **`65.42%`**. | **ACEITE EM TODAS AS MÉTRICAS** — promovido a `notebooks/04_final_forecasts.py`. |
| **B5** | **Causalidade estrita de `T5` nas janelas internas** | Remover qualquer fuga de escala entre `e-60`/`e-30` e `e`. | Paridade exata **`0.000 p.p.`** nos 4 folds e no reservado. | **ACEITE** (rigor causal) — promovido a `notebooks/04_final_forecasts.py`. |

### Fase C — Evolução Pós-Projeto / Arquitetura Bancária (para o Relatório Final)
Iniciativas de maior fôlego que requerem novo ciclo de modelação ou dados transacionais adicionais:

1. **Fluxos líquidos $\Delta B_t$ com modelos *Hurdle / Zero-Inflated* (C1):** separar probabilidade de movimento e magnitude do salto, integrando $\hat{B}_{t+h}$.
2. **Espaço de Estados (*UCM / DLM*) com erros *Student-t* (C2):** lidar nativamente com caudas pesadas (`excess kurtosis ~99`) e calendário variável sem distorção por *pass-throughs*.
3. **Deep Learning Global Multi-Quantil (`TFT` / `N-HiTS`) e *Foundation Models* (`Chronos-2` / `TimesFM`) (C3):** explorar GPU NVIDIA GB10 nos `10 000` clientes usando covariáveis futuras conhecidas (`T9`, `T10`) para gerar `P10` (alerta de descoberto) e `P50` (previsão central).
4. **`CatBoost` Multi-Quantil + Função de Perda de Negócio (C4):** apresentar uma variante paralela orientada a risco de descoberto e euros (`Huber` / `WAPE`) ao lado da campeã de MAPE.
5. **`BOCPD` + Validação em 12 Folds Mensais (C5):** substituir cortes sazonais concentrados e eliminar o ponto cego dos últimos 30 dias.
6. ***Autoencoders* / `GNNs` com Metadados Transacionais (C6):** desbloquear as `6` tipologias invisíveis em saldos líquidos (`T8`).

### Tabela-Resumo para Decisão Rápida da Equipa

| ID | Iniciativa | Fase | Esforço | Impacto verificado (MAPE / Negócio) | Estado / Decisão |
| :---: | :--- | :---: | :---: | :--- | :---: |
| **A1–A5** | Sincronização, `T14`, `T25`, `10k` Jan 2023, Slides | **A (Obrigatória)** | Obrigatório | Código/notebooks/previsões `medium` fechados (`A2`/`A5` em aula/slides + `10k` se lançado) | `[x] Técnico pronto` |
| **B5** | Causalidade estrita `T5` nas janelas internas | **B (Opcional)** | ~1 hora | Paridade exata (`0.000 p.p.`) + rigor causal absoluto | `[x] Promovido (`04_final`)` |
| **B4** | Modelação só em dias úteis bancários (`B4_all`) | **B (Opcional)** | Concluído | **`-2.98 p.p.` MAPE, `-4.09 p.p.` mediana, `-€91` MAE** (`3/4` folds + reservado `75.55%`) | `[x] Promovido (`04_final`)` |
| **B3** | Detetor de drenagens lentas (*Mann–Kendall + Theil–Sen*) | **B (Opcional)** | Concluído | `15` alertas a `2022-12-31` (`204`, `349`, `408`); overrides rejeitados | `[x] Só tabela de risco` |
| **B2** | `LightGBM` sobre `asinh(B / s)` | **B (Opcional)** | Concluído | Rejeitado pela Regra 12 (`dev -0.06` / `abs` piora mediana `+1.88`) | `[x] Testado & Rejeitado` |
| **B1** | *Soft-gating* `SARIMAX ↔ LightGBM` | **B (Opcional)** | Concluído | Rejeitado no MAPE oficial (`all-pos` corta `-€216` MAE como alternativa em euros) | `[x] Testado & Rejeitado` |
| **C1–C6** | *Hurdle* $\Delta B_t$, *Student-t*, `TFT`/`Chronos`, `BOCPD`, `GNN` | **C (Futuro)** | Longo prazo | Arquitetura bancária de produção pós-projeto | `[x] Documentado (§8.2)` |

### 4 Perguntas Rápidas para Fechar na Reunião da Equipa
1. **Avaliação (`€224`):** após confirmar na aula se a métrica final valoriza apenas MAPE ou também Euros, queremos submeter apenas o campeão oficial (`+ T5 + T24 + CV 0.3`) ou destacar lado a lado a alternativa em Euros (`+ CV 0.3 + all-positive LightGBM`, MAE `€2 626`)?
2. **Escopo opcional antes de `17/12`:** além dos itens obrigatórios (Fase A + `B5`), escolhemos testar **`B1` (*soft-gating*)** ou **`B2` (`asinh`)** no tempo livre, ou focamo-nos 100% em `T25` e na execução nos `10 000` clientes?
3. **Anomalias (`B3`):** incluímos um detetor rápido de rampa (*Mann–Kendall / Theil–Sen*) apenas como diagnóstico de risco nos slides/tabela `T8`, sem mexer no pipeline de previsão?
4. **Notebook 03 (`A1`):** reconstruímos o `.ipynb` com `jupytext` antes do congelamento final para garantir que as células markdown atualizadas ficam guardadas dentro do `.ipynb` executado?

