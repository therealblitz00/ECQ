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

### Tarefa 5. Limpeza de picos isolados (fase 1, P2)

**Justificação:** dinheiro que entra e sai em poucos dias distorce medianas, perfis e treino. A STL robusta marcava 15% dos dias (notebook 01, §9), demasiado.

**Objetivo:** identificar os dias anómalos que revertem e retirá-los do histórico de treino.

**Execução:** pontos de partida no notebook 01: §9 (`stl_outliers`) e §6. Filtro de Hampel sobre as variações diárias, vetorizado sobre a matriz contas × dias, exigindo que o saldo volte ao nível anterior em poucos dias. Testar janela e limite em vários valores e comparar a percentagem de dias marcados com a da STL.

**Implicações:** os modelos passam a treinar num histórico limpo, se a regra de decisão o aceitar. **A janela a prever nunca é limpa.**

### Tarefa 6. Pontuação de anomalia por conta (fase 1, P1)

**Justificação:** o Sprint 1 já tem as variáveis de cada conta (D14) e o matrix profile (D22).

**Objetivo:** dar a cada conta uma pontuação de "quão invulgar é", face às outras e face ao seu próprio passado.

**Execução:** Isolation Forest ou LOF (`scikit-learn`) sobre as variáveis do D14, como em Hyndman, Wang e Laptev (2015). O mês mais invulgar de cada conta pelo matrix profile (`stumpy`), numa amostra fixa no dataset grande. Inspecionar à mão as 10 contas de topo. As variáveis têm de ser recalculadas dentro do notebook 03 (regra 2).

**Implicações:** lista de contas estranhas para a apresentação e uma variável para os modelos. Cruza com a T2: as contas esvaziadas devem aparecer no topo. A variável só entra no LightGBM se passar a regra 11 (calculada com dados anteriores ao corte).

### Tarefa 7. Propensão para grandes compras (fase 2, P2)

**Justificação:** num teste rápido, 25% das contas têm até 2,7 grandes saídas por ano e 10% têm 19 ou mais.

**Objetivo:** medir, por conta, a frequência de grandes saídas fora dos dias de pagamento e dos débitos recorrentes.

**Execução:** pontos de partida: notebook 01, §6 e D1. Limite exigente (acima do percentil 99 das saídas da conta), excluindo os dias das T10 e T12; taxa por ano. Versão mínima: tabela descritiva.

**Implicações:** descrição de clientes na apresentação. Pouco ganho direto na previsão, porque as datas são imprevisíveis.

### Tarefa 8. Scan de tipologias suspeitas (fase 2, P2)

**Justificação:** o README lista muitas tipologias, mas só algumas têm assinatura visível num saldo diário.

**Objetivo:** escolher as tipologias detetáveis com saldos diários e contar quantas contas têm cada assinatura. **ALTERADA:** começar por 2 (esvaziada e parada, conta de passagem); acrescentar mais só se sobrar tempo.

**Execução:** pontos de partida: README (lista de tipologias); notebook 01, D5 e D15. Uma regra por tipologia, inspeção manual dos casos de topo, e uma lista clara do que não se pode detetar sem transações.

**Implicações:** parte da história das anomalias na apresentação. Não muda as previsões, a não ser que uma tipologia defina um grupo próprio.

### Tarefa 23. Repetir as conclusões fracas do Sprint 2 (fase 2/3, P2) — NOVA

**Justificação:** três rejeições do Sprint 2 assentam em evidência frágil: o `tsfresh` (medido antes do offset de 1 €), o modelo em duas etapas (uma só configuração) e o segmento dormant (cerca de 1 conta em 500, sem base para conclusões).

**Objetivo:** confirmar ou reverter essas decisões com as mesmas medidas e janelas do resto do Sprint 3.

**Execução:** repetir o tsfresh com o offset de 1 € e as 5 janelas, no segmento volátil; repetir o modelo em duas etapas com 2 ou 3 configurações (limiar de classificação, regressor); para o dormant, dizer que no medium há demasiado poucas contas e juntá-lo a outro grupo no pipeline ou testá-lo só no dataset grande. Regra de decisão e bootstrap (T20).

**Implicações:** fecha o registo de decisões do Sprint 2 com evidência atual. Se não houver tempo, passa para a entrega final com uma nota "não repetido" na tabela de decisões.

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

### Tarefa 13. Diagnóstico dos resíduos do ARIMA (fase 1, P2)

**Justificação:** o Sprint 1 (§4) prometeu testar a normalidade nos resíduos dos modelos.

**Objetivo:** verificar se os resíduos do ARIMA das contas estáveis são ruído branco e se são normais.

**Execução:** notebook 02, §11 (`classical_forecasts`, `CLASSICAL`); materiais do curso (SARIMA, teste de Box e análise dos resíduos). Ljung–Box, Jarque–Bera e gráfico Q–Q por conta, em paralelo; percentagem de contas que passa; 2 ou 3 contas exemplo.

**Implicações:** se os resíduos não forem normais, os intervalos de previsão do ARIMA não são fiáveis (a previsão pontual não muda). Alimenta a T25.

### Tarefa 14. Correções de texto do Sprint 1 e reconciliação do Sprint 2 (fase 1, P2) — ALTERADA

**Justificação:** a revisão do notebook 01 encontrou afirmações feitas antes da evidência (§4: "random walk" e "stationary" sem teste na secção) e explicações pouco claras (§3: porque se corrigiu o calendário).

**Objetivo:** corrigir o texto sem mudar resultados.

**Execução:** ponto de partida no notebook 01, §3 e §4. Na §4: remeter para a evidência (§8, §10 e D18); escrever "from one day to the next"; dizer que a mediana, os extremos e a percentagem de saldos negativos descrevem o período observado; explicar "describe each account separately" e "level of the balance". Na §3: exemplos concretos (a pensão do dia 8 aparecia no dia 9, o salário de 31 de março aparecia a 1 de abril, e a janela a prever segue a convenção nova). Editar o `01_data_preparation.py` em inglês, voltar a correr e confirmar que os números não mudaram.

**Implicações:** só texto. É a única tarefa que mexe no notebook 01; voltar a corrê-lo regenera os CSVs com pequenas diferenças de casas decimais. A reconciliação do Sprint 2 está na T21.

### Tarefa 15. Variáveis novas no LightGBM (fase 2, P0)

**Justificação:** o LightGBM é o melhor modelo nas contas voláteis, mas só recebe o dia do mês, o dia da semana e o perfil por dia do calendário.

**Objetivo:** dar-lhe o calendário certo de cada conta e o regime atual.

**Execução:** ponto de partida no notebook 02, §10 (`gbm_features`, `gbm_forecast`, `GBM_VARIANTS`). Acrescentar, uma de cada vez e testando cada uma pela regra de decisão: o perfil alinhado (T11), os dias até ao pagamento seguinte (T10), os débitos recorrentes (T12), os níveis no regime atual (T4), a velocidade de despesa, as saídas imediatas após o pagamento e a pontuação de anomalia (T6). **ALTERADA:** com 7 variáveis candidatas, fazer correção para testes múltiplos (aceitar a mais forte e repetir; ou exigir o critério do bootstrap com intervalo a 99%), para não aceitar uma por sorte. Ordenar as variáveis a testar pela expectativa de ganho: perfil alinhado e dias até ao pagamento primeiro.

**Implicações:** é onde se espera o maior ganho. Só pode começar quando T4, T10 ou T11 estiverem prontas, e vai crescendo à medida que chegam.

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

### Tarefa 24. SARIMAX com calendário para as contas estáveis (fase 2, P1) — NOVA

**Justificação:** o ARIMA das contas estáveis usa 365 dias sem regressores nem tratamento de quebras, e a tabela de calendário (T9) não chega ao SARIMAX. Foi listada no README como pendente.

**Objetivo:** ver se regressores de calendário e o regime atual melhoram o ARIMA das contas estáveis.

**Execução:** ponto de partida no notebook 02, §11 (`classical_forecasts`). Acrescentar regressores da T9 (dia útil, dia útil a contar do fim, dia 8, julho/dezembro) e treinar só desde o último ponto de mudança (T1); comparar com o ARIMA sem regressores e com o último saldo pela regra de decisão, em paralelo por conta.

**Implicações:** só vale a pena se o ganho for medível nas contas estáveis (28% da base). O ganho em euros deve ser reportado ao lado.

### Tarefa 25. Intervalos de previsão (fase 3, P2) — NOVA

**Justificação:** as previsões são só pontuais, e para o risco e o planeamento financeiro (os objetivos do banco) a incerteza importa.

**Objetivo:** dar um intervalo de previsão a cada conta e verificar a sua cobertura.

**Execução:** versão mínima: intervalos empíricos a partir dos erros de cada segmento nas janelas de validação (quantis dos erros por horizonte); cobertura a 80% e 95% nas janelas de teste. Se a T13 mostrar resíduos não normais, não usar os intervalos paramétricos do ARIMA.

**Implicações:** não muda o MAPE. Entra na apresentação como proposta de uso para o banco. Se não houver tempo, passa para a entrega final.

---

## Pessoa 5 — Avaliação e integração

### Tarefa 17. Esqueleto do notebook 03 e integração (fases 1 e 3, P0)

**Justificação:** cinco pessoas a trabalhar ao mesmo tempo precisam de um sítio comum, e o Sprint 3 entrega-se como notebook novo e autónomo.

**Objetivo:** criar o `03_anomalies_optimization.py` com a preparação dos dados, as janelas de validação e as funções de avaliação; na fase 3, juntar os rascunhos de todos.

**Execução:** ponto de partida no notebook 02, §0 a §2 (`DATA_PATH`, `save_result`, `realign_calendar`, `evaluate`, `passes_decision_rule`, cortes `origins`), com os resultados a ir para `data/sprint3/`. Fase 1: esqueleto com as secções vazias de cada tema, a pasta `notebooks/drafts/` e o README atualizado. **ALTERADA:** o esqueleto define já os 4 folds de ajuste e o fold final reservado (regra 17). Fase 3: copiar código e texto de cada rascunho, correr no small e no medium, gerar o `.ipynb` e confirmar que corre do princípio ao fim.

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

### Tarefa 19. Pipeline final e avaliação por grupo (fase 3, P0) — ALTERADA

**Justificação:** o professor pediu, logo na primeira aula, o MAPE geral e o MAPE dos clientes com comportamento estranho.

**Objetivo:** correr o pipeline com tudo o que passou a regra de decisão e reportar o resultado geral, por segmento e para as contas anómalas (T2, T6 e T8), em percentagem e em euros.

**Execução:** pontos de partida: notebook 02, §12 (`pipeline_forecast`), §13 e §14; `reports/sprint2_sections_12_13_briefing.md`. Juntar a segmentação de anomalias (T3), as variáveis novas (T15) e o limite do CV (T16); comparar com o pipeline do Sprint 2 pela regra de decisão. **ALTERADA:**
- ler o fold final reservado uma única vez e reportar o número tal como sai, ao lado do resultado nas janelas de ajuste;
- reportar três medidas lado a lado em todas as tabelas: MAPE oficial (com e sem a conta de topo), mediana por conta e erro em euros;
- tabela de decisões final, incluindo as rejeitadas;
- visuais para a apresentação.

**Implicações:** é o resultado do Sprint 3 e a base das previsões finais de janeiro de 2023.

### Tarefa 22. Leitura de negócio das contas perto de zero (fase 3, P1) — NOVA

**Justificação:** prever zero dá 97% nas contas perto de zero (39% da base) e a melhor solução dá 93,8%; a diferença vem de gerir a assimetria do denominador, não de prever melhor. Para o objetivo do banco (risco, planeamento financeiro), uma previsão de zero para quase 4 em cada 10 clientes tem pouco valor.

**Objetivo:** dizer com clareza, na apresentação, o que o MAPE oficial mede e o que não mede nestas contas, e apresentar alternativas que tenham sentido para o banco.

**Execução:** para o segmento perto de zero, reportar ao lado do MAPE oficial: erro em euros (T18), acerto do sinal da previsão (positivo ou descoberto), acerto da probabilidade de descoberto na janela, e a comparação com o último saldo em euros. Dizer em texto quando o resultado "bom" no MAPE é consequência do offset. Tratar como parte do raciocínio da T19, não como pipeline novo.

**Implicações:** não altera o campeão do MAPE, mas protege a apresentação de uma crítica previsível e sustenta a proposta de usar também os erros em euros se a avaliação final os usar.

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
| 2 | T5, T6, T7, T8, T23 | Carga repartida; T8 e T7 em versão mínima, T23 é a primeira a passar para a entrega final |
| 3 | T9, T10, T11, T12 | T9–T12 concluídas em `notebooks/drafts/03_calendar_payday.py` (T9/T10 base ativa; T11 `tol=1` melhoria direcional + robustez em euros; T12 rejeitada na previsão e mantida para T7/negócio) |
| 4 | T13, T14, T15, T16, T21, T24, T25 | Carga alta: T15 e T21 são P0; T13, T14 e T25 em versão mínima |
| 5 | T17, T18, T19, T20, T22 | T17, T18 e T20 na fase 1; T19 e T22 na fase 3 |

Se a Pessoa 4 ficar sobrecarregada, T24 pode passar para a Pessoa 2 (depois de T5 e T6) e T25 para a Pessoa 5 (depois da T19).

## Checklist de arranque (fase 1)

- [ ] T17: esqueleto do 03 com 4 folds de ajuste e o fold final reservado
- [ ] T18: `evaluate` com euros, sMAPE, MASE e resultados por conta e janela
- [ ] T20: bootstrap por conta e regra 12 atualizada
- [ ] T21: números do Sprint 2 reconciliados e D10 revista
- [x] T9: tabela de calendário partilhada
- [x] T10: dia de pagamento por conta
- [ ] T1: pontos de mudança com `ruptures`
- [ ] Ponto de situação de 15 minutos (regra 16)
