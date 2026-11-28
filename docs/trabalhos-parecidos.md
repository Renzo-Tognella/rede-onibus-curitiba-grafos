# Trabalhos parecidos com a análise da rede de ônibus de Curitiba: o que aproveitar no estudo da rede

_Pesquisado em 2026-11-28 · precisão temporal: ano · modo: Padrão (acadêmico) · parou por: teto do modo (sem R4)_

## Resumo

**Tese.** Nos trabalhos parecidos, a conclusão sobre a rede depende mais da representação (L, P ou C, regra de agrupar paradas, peso) e do modelo nulo do que da forma do gráfico. Os números do projeto já caem na faixa da literatura (local). O ganho está em testes e números-resumo comparáveis, não em métricas novas.

- O caminho médio em P do projeto, 2,8 (1,8 baldeação), fica perto de Paris (1,7) e no topo da faixa de 22 cidades polonesas (local) [^sh05, vf09]. _Consolidado, confiança alta._
- O único estudo de rede de Curitiba cobre a rede metropolitana. O 3,37 dele não se compara direto com o nosso [^deb16]. _Consolidado, alta._
- Distribuição de grau, intermediação e comunidades mudam de veredito com o espaço, o limiar de agrupamento e o nulo [^bar11, sha18]. _Consolidado, alta._
- Na robustez, a área sob a curva de remoção resume a curva inteira num número e serve para comparar anos [^vf12]. A previsão a priori falha no ataque por intermediação [^ber09]. _Consolidado, mas um grupo de autores só._
- Ler laço forte ou fraco pelo peso bruto é arriscado [^nea24]. _Especulação para ônibus (fonte única, sem rede de ônibus)._

## i1. Trabalhos parecidos

De Bona et al. (2016) tem 60 citações no OpenAlex; das 50 lidas na perseguição de citações, nenhuma analisa de novo a rede de Curitiba.

| Trabalho | Cidade/rede | Espaços | Métricas | Achado principal |
|---|---|---|---|---|
| De Bona et al. 2016 [^deb16] | Curitiba, rede metropolitana integrada (14 municípios, 615 linhas) | P | grau, caminho, clustering, comunidades, intermediação | caminho em P 3,37; clustering 0,809; top-10 de intermediação são terminais, nenhum no centro |
| Izawa 2010 [^iza10] | Distrito Federal, ônibus convencional | P, C e bipartida | baldeações, clustering, grau ponderado | mundo pequeno em P; no máximo 3 baldeações, ou seja, 4 linhas |
| Sienkiewicz e Hołyst 2005 [^sh05] | 22 cidades polonesas, ônibus e bonde | L, P | grau, caminho, clustering, assortatividade, c(k), intermediação | grau em L com cauda de potência; em P exponencial; caminho em P de 1,80 a 2,90 |
| von Ferber et al. 2009 [^vf09] | 14 cidades, inclui São Paulo | L, P, C e bipartida | as mesmas, mais harness | quase qualquer combinação de distribuições em L e P; Paris 1,7 baldeação |
| Berche et al. 2009 [^ber09] | as mesmas 14 cidades | L, P | 16 cenários de remoção | ordem de vulnerabilidade muda entre L e P |
| Shanmukhappa et al. 2018 [^sha18] | Hong Kong, Londres, Bengaluru | L dirigido | grau, caminho, eficiência, centralidade x demanda | fundir paradas a 100 m muda o veredito de livre de escala em Hong Kong |

Berche et al. e von Ferber et al. (2009 e 2012) são do mesmo grupo de autores. Contam como uma linha de pesquisa, não como confirmações independentes.

## i2. Métricas usadas

- **Caminho médio em P como baldeações.** Vale d_P − 1 baldeações [^sh05]. Paris tem ⟨ℓ_P⟩ − 1 = 1,7 [^vf09]. De Bona chama 3,37 de "trocas", mas por definição isso dá cerca de 2,37 baldeações (cálculo nosso) [^deb16].
- **Clustering em P** é sempre alto (0,7 a 0,9), porque cada linha vira um subgrafo completo [^vf09]. Só informa depois de normalizar por uma rede de referência; Izawa usa a rede regular de mesmo N e grau [^iza10].
- **Assortatividade em P** passa de negativa a positiva acima de cerca de 500 nós [^sh05].
- **c(k) e intermediação por grau.** c(k) em P cai como potência (β de 0,54 a 0,93), lido como hierarquia [^sh05]. A intermediação média cresce como k^η, com η de 2 a 3 [^vf09].
- **Força s(k).** Expoente β maior que 1 indica peso correlacionado com a topologia; pesos aleatórios dão β = 1 [^bar11].
- **Harness.** Mede quantas linhas correm em paralelo ao longo de s paradas seguidas; L, P e C simples não mostram isso [^vf09].

P e C são as duas projeções da relação parada–linha. O projeto não usa a rede bipartida (pedido do professor), mas trabalha com essas projeções (local).

## i3. Como leem os gráficos e o que concluem

| Gráfico | O que se olha | O que se conclui | O que não se conclui | Fonte |
|---|---|---|---|---|
| CCDF de grau em P (semi-log) | reta = exponencial | crescimento sem ligação preferencial | lei de potência só porque a curva parece reta em log-log | [^sh05] |
| CCDF de grau em L (log-log) | faixa de k | grau estreito, preso a limites físicos | livre de escala com uma década de dados | [^bar11] |
| c(k) em log-log | inclinação β | módulos densos ligados por caminhos longos | expoente firme com ajuste de uma década | [^bar11] |
| Intermediação x grau | dispersão a grau fixo | o espaço puxa a centralidade para o baricentro | intermediação como carga real sem fluxo medido | [^bar11] |
| Distribuição de caminhos | segundo pico na cauda | duas comunidades separadas | sem esse pico, que não há comunidades | [^vf09] |
| Máximo de baldeações | cauda, não só a média | média baixa não prova eficiência: 3 baldeações são 4 linhas | eficiência da rede pela média | [^iza10] |
| Mapa do peso de aresta | cauda nos corredores | trechos com mais linhas sobrepostas | sobrecarga sem dado de passageiros | [^sha18] |

Três leituras merecem destaque:

- Na rede ferroviária europeia, o grau previu a carga real melhor que a intermediação, que teve correlação fraca com a carga [^bar11]. É um estudo só.
- Dos 130 nós mais centrais em Hong Kong, cerca de 80 coincidem com os de maior demanda estimada [^sha18]. Centralidade topológica captura só parte da importância.
- O Louvain é estocástico e tem muitas partições quase ótimas; por isso Sarzynska et al. rodam 100 vezes e usam consenso [^sar15].

## i4. Robustez

- **Números-resumo.** Berche et al. usam cs, a fração removida quando o maior componente cai à metade [^ber09]. Von Ferber et al. usam a área A = 100 ∫ S(c) dc; Paris tem 37,93 contra 29,31 de Londres no aleatório [^vf12].
- **Recálculo.** Recalcular os alvos a cada passo muda pouco no ataque por grau e muito no ataque por intermediação [^ber09].
- **Molloy-Reed.** Em L, κ alto indica mais robustez no aleatório e no grau recalculado; no ataque por intermediação a previsão a priori não é confiável [^ber09].
- **P é diferente.** Remover parada ao acaso em P dá quase S = 1 − c [^ber09]. Logo, em P no aleatório, um limiar perto da metade das paradas é quase automático. No ataque por intermediação em P, a rede mais estável, Hong Kong, teve cs de 0,285 [^ber09].
- **Pico de ℓmax.** O caminho máximo sobe com os desvios e cai de repente quando a rede se parte; isso marca a quebra [^ber09].
- **Cascata.** Tirando a parada e todas as linhas que passam nela, Paris e Londres se partem ao meio com 0,47% das paradas [^vf12]. O artigo faz isso na rede bipartida. Equivalente sem bipartida: apagar da lista de linhas as que passam na parada, reconstruir P e C e medir o maior componente em P.

## i5. Evolução, cortes e peso

- Kar et al. medem corte de oferta pela perda de acesso por bairro: isócronas de 30 e 45 min, raio de meia milha por parada, no máximo uma baldeação [^kar22]. Agências que cortaram mais no lockdown recuperaram melhor, e cidades espraiadas perderam acesso em mais bairros.
- Topologia sozinha não vê corte de frequência. Isso vale para o projeto, em que a oferta caiu 20% e o desenho quase não mudou (local).
- Neal mostra que o mesmo peso pode ser forte para um par e fraco para outro [^nea24]. Em redes ponderadas, 20 a 40% dos pesos são ambíguos; em projeções bipartidas, 60 a 100%. A recomendação é usar um modelo de backbone e não o peso bruto.
- A evolução topológica entre anos ficou sem texto integral (ver lacunas).

## i6. O que aproveitar no projeto

| # | O que fazer | Por quê | Custo | Onde muda a leitura |
|---|---|---|---|---|
| 1 | Tabela de caminho em P e baldeações ao lado de Paris, Polônia e De Bona, com nota d_P − 1 (local) | [^sh05, vf09] | 30 min | 2,8 / 1,8 fica perto de Paris 2,7 / 1,7 e no topo de 1,80 a 2,90; o 3,37 é rede metropolitana (local) |
| 2 | cs e área A por ano, cenário e espaço, com alvo recalculado e ℓmax(c) | [^ber09, vf12] | 1 a 2 h | 2018, 2022 e 2026 viram um número por cenário; a ordem L x P pode inverter |
| 3 | Restringir Molloy-Reed ao aleatório; não usar para intermediação | [^ber09] | 15 min | 0,56 contra 0,50 vale para falha; o 0,22 a 0,24 do ataque fica sem previsão a priori (local) |
| 4 | Intermediação x grau com faixa de nulo, x distância ao Centro e x partidas/dia | [^bar11] | 1 a 2 h | separa ponte por estrutura de ponte por geografia nas 23 paradas (local) |
| 5 | Teste formal de grau: potência com kmin e p, contra exponencial e Poisson; em P espera-se exponencial | [^sh05, sha18] | 1 h | evita dizer livre de escala sem teste |
| 6 | Laços fracos com backbone (Disparity Filter) e fração de pesos ambíguos | [^nea24] | 1 a 2 h | o resultado inverso a Onnela pode sumir (local) |
| 7 | Louvain com 100 rodadas e consenso, mais varredura de resolução | [^sar15] | 1 h | Q 0,90 e AMI 0,65 ganham faixa de estabilidade (local) |
| 8 | Sensibilidade do agrupamento: 0, 25, 50 e 100 m | [^sha18] | 2 a 3 h | em Hong Kong, 100 m levou de 4065 a 2251 nós e o caminho de 14 a 8 |

(local) = contexto local, não verificado; origem em contexto-local.md.

**Manter:** eficiência em baldeações, dano maior na periferia e jackknife por linha (local). **Suavizar:** mundo grande em L sem comparação; em 15 cidades o caminho em L foi de 6,4 a 52,0 [^bar11]. **Tirar:** Louvain em P, onde cada linha é um subgrafo completo e as comunidades saem infladas [^vf09].

### Frases para a apresentação

1. Em Curitiba, uma viagem típica pede 1,8 baldeação; em Paris, com metrô, 1,7 (local) [^vf09].
2. Nas 22 cidades polonesas o caminho médio em P vai de 1,80 a 2,90; Curitiba, com 2,8, fica no topo dessa faixa (local) [^sh05].
3. Como na rede metropolitana de 2016, os terminais de integração lideram a intermediação; nós achamos também 4 pontos centrais (local) [^deb16].
4. No mapa de paradas, 17 saltos em média é comum para rede espacial: em 15 cidades o valor ficou entre 6,4 e 52,0 (local) [^bar11].

## Temas

1. **A representação decide o veredito.** O agrupamento de paradas muda grau, caminho e eficiência [^sha18]. A ordem de vulnerabilidade muda entre L e P [^ber09].
2. **Forma do gráfico não prova mecanismo.** Ajustes cobrem uma década e um logaritmo pode parecer potência [^bar11].
3. **O espaço confunde centralidade e comunidade.** A escolha do nulo muda as comunidades achadas e o que elas significam [^sar15].
4. **Robustez depende do número-resumo e do cenário.** cs, A e alvo recalculado dão ordens diferentes [^ber09].

## Tensões

| Tipo | Posição A | Posição B | Leitura adotada | O que mudaria |
|---|---|---|---|---|
| Empírica | grau em P de Curitiba segue potência, por ajuste visual [^deb16] | grau em P é exponencial nas cidades polonesas [^sh05] | B, porque A não fez teste; von Ferber acha qualquer combinação [^vf09] | teste formal na rede do projeto |
| Metodológica | 3,37 lido como trocas [^deb16] | caminho em P = baldeações + 1 [^sh05] | B | nenhuma; é definição |
| Teórica | intermediação reflete estrutura e cresce como k^η [^vf09] | espaço gera grandes flutuações; grau previu melhor a carga [^bar11] | B para leitura de carga | estudo com carga medida em rede de ônibus |
| Metodológica | laço forte = peso alto (Onnela, local) | peso é ambíguo; usar backbone [^nea24] | B, como teste | backbone que confirme as pontes de muito ônibus |

## Linha do tempo

- 2005: L e P em 22 cidades; L com cauda de potência, P exponencial [^sh05].
- 2009: 14 cidades em quatro espaços e 16 cenários de ataque [^vf09].
- 2010 e 2011: revisão de redes espaciais; o espaço pesa na centralidade [^bar11].
- 2012 a 2018: área A e cascata; nulos espaciais; Curitiba em P; agrupamento de paradas [^sha18].
- 2022 e 2024: corte medido como acesso; peso como sinal ambíguo [^nea24].

O foco passou de descrever distribuições para desconfiar da representação, do nulo e do peso.

## Lacunas e limitações

- **Bloqueados por HTTP 403:** Cats 2017 e Cats e Jenelius 2016 (evolução e perda de capacidade), Zanin et al. 2018, Mouronte-López 2021 e Chies 2017 (UTFPR, Curitiba).
- **Zanin et al. 2018:** só o resumo foi lido; as quatro armadilhas (livre de escala, comparar métricas, ranking de nós, resiliência) servem de lista de checagem, mas as soluções não foram verificadas [^zan18].
- **i4 fraco** em pontos críticos medidos por eficiência: nenhuma fonte de ônibus com texto integral.
- **i5 fraco** em evolução topológica entre anos: só Kar e Neal, nenhum com rede de ônibus em L ou P.
- **Concentração de autores:** a robustez vem de um grupo só (Berche, von Ferber, Holovatch).
- **Recência:** nenhum trabalho dos últimos 18 meses lido; um estudo de 2025 sobre São Paulo apareceu na perseguição de citações e não foi lido.
- **Recorte:** Hajdu et al. avisam que um dia útil só não cobre fim de semana nem feriado [^haj19]. O projeto usa dias úteis de outubro (local).
- **Parada:** teto do modo Padrão, sem rodada extra.

## Fontes

[^deb16]: De Bona, A. A.; Fonseca, K. V. O.; Rosa, M. O.; Lüders, R.; Delgado, M. R. B. S. Analysis of Public Bus Transportation of a Brazilian City Based on the Theory of Complex Networks Using the P-Space. Mathematical Problems in Engineering, 2016. DOI 10.1155/2016/3898762. https://doi.org/10.1155/2016/3898762 (cópia lida: https://web.archive.org/web/20210115090901/https://www.hindawi.com/journals/mpe/2016/3898762/). Primária.
[^iza10]: Izawa, M. M. Modelagem do sistema de transporte urbano do Distrito Federal por redes complexas. Dissertação, UnB, 2010. https://repositorio.unb.br/bitstream/10482/7837/3/2010_MirianMitusukoIzawa.pdf. Primária, fonte única.
[^sh05]: Sienkiewicz, J.; Hołyst, J. A. Statistical analysis of 22 public transport networks in Poland. Physical Review E 72, 2005. DOI 10.1103/PhysRevE.72.046127. https://ar5iv.labs.arxiv.org/html/physics/0506074. Primária.
[^vf09]: von Ferber, C.; Holovatch, T.; Holovatch, Yu.; Palchykov, V. Public transport networks: empirical analysis and modeling. The European Physical Journal B, 2009. DOI 10.1140/epjb/e2009-00090-x. https://arxiv.org/abs/0803.3514. Primária.
[^ber09]: Berche, B.; von Ferber, C.; Holovatch, T.; Holovatch, Yu. Resilience of public transport networks against attacks. The European Physical Journal B, 2009. DOI 10.1140/epjb/e2009-00291-3. https://arxiv.org/abs/0905.1638. Primária.
[^vf12]: von Ferber, C.; Berche, B.; Holovatch, T.; Holovatch, Yu. A tale of two cities. Journal of Transportation Security, 2012. DOI 10.1007/s12198-012-0092-9. https://arxiv.org/abs/1206.2599. Primária.
[^bar11]: Barthelemy, M. Spatial Networks. Physics Reports 499, 2011 (arXiv 2010). DOI 10.1016/j.physrep.2010.11.002. https://arxiv.org/abs/1010.0302. Secundária (revisão).
[^sha18]: Shanmukhappa, T.; Ho, I. W.-H.; Tse, C. K. Spatial analysis of bus transport networks using network theory. Physica A, 2018. DOI 10.1016/j.physa.2018.02.111. http://ira.lib.polyu.edu.hk/bitstream/10397/106944/1/Shanmukhappa_Spatial_Analysis_Bus.pdf. Primária (pre-print).
[^sar15]: Sarzynska, M.; Leicht, E. A.; Chowell, G.; Porter, M. A. Null models for community detection in spatially embedded, temporal networks. Journal of Complex Networks, 2015. DOI 10.1093/comnet/cnv027. https://arxiv.org/abs/1407.6297. Primária (método).
[^haj19]: Hajdu, L.; Bota, A.; Krész, M.; Khani, A. Discovering the hidden community structure of public transportation networks. Networks and Spatial Economics, 2019. DOI 10.1007/s11067-019-09476-3. https://arxiv.org/abs/1801.03857. Primária.
[^zan18]: Zanin, M.; Sun, X.; Wandelt, S. Studying the Topology of Transportation Systems through Complex Networks: Handle with Care. Journal of Advanced Transportation, 2018. DOI 10.1155/2018/3156137. https://doi.org/10.1155/2018/3156137. Só o resumo lido; baixa confiança.
[^kar22]: Kar, A.; Carrel, A. L.; Miller, H. J.; Le, H. T. K. Public transit cuts during COVID-19 compound social vulnerability in 22 US cities. Transportation Research Part D, 2022. DOI 10.1016/j.trd.2022.103435. https://pmc.ncbi.nlm.nih.gov/articles/PMC9385776. Primária.
[^nea24]: Neal, Z. P. How strong is strong? The challenge of interpreting network edge weights. PLoS ONE, 2024. DOI 10.1371/journal.pone.0311614. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0311614. Primária, fonte única.

## Apêndice

### Outras ações, fora do top 8

- **Cascata sem bipartida:** remover a parada e as linhas que passam nela, reconstruir P e C e contar quantas paradas partem a rede ao meio. No artigo, foram 34 em Londres e 19 em Paris [^vf12].
- **Harness:** contar linhas em paralelo por trecho de s paradas seguidas, para mostrar canaletas e eixos [^vf09].
- **Assortatividade em P:** com cerca de 4.300 nós, a expectativa é r positivo, porque a troca de sinal ocorre perto de 500 nós (local) [^sh05].
- **s(k) contra pesos embaralhados:** o β de 1,3 a 1,8 só indica estrutura se o nulo der perto de 1 (local) [^bar11].
- **Acesso por bairro:** medir o corte de 2018 a 2022 com isócronas de 30 e 45 min e no máximo uma baldeação [^kar22].
- **Mundo pequeno normalizado:** razões T/T(0) e C/C(0) contra a rede regular, além da aleatória [^iza10].
- **Nulo espacial para L:** triangulação das mesmas paradas como rede de referência de eficiência [^bar11].

### Detalhe da verificação

- De Bona 2016: grau em P de 2 a 2969, média 65,72; rede de 615 linhas e 558.810 arestas [^deb16].
- Shanmukhappa 2018: eficiência de Hong Kong de 0,099 para 0,115 com supernós; Londres e Bengaluru seguem mais perto de Poisson nos dois casos [^sha18].
- Von Ferber 2012, ataque a arestas: A de Paris 56,04 contra 27,45 de Londres no aleatório [^vf12].
- Neal 2024: na rede aérea dos EUA, 35% das arestas caem na faixa ambígua [^nea24].
