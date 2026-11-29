# Rede de ônibus de Curitiba como grafo (2018, 2022 e 2026)

Projeto final de Ciência das Redes (UTFPR). Autores: Renzo Tognella e Leandro Nogarotto.

**Perguntas:**
1. Curitiba depende de poucos pontos de integração?
2. Quando um deles fecha, quem sofre?
3. Para onde foram os cortes de ônibus?
4. Isso mudou entre 2018, 2022 e 2026?

Os dados são a programação da URBS (a tabela de dia útil que valia em 10/10 de cada ano) e a malha de bairros do IBGE de 2022.

## As três redes

Todas saem direto dos itinerários. Não usamos rede bipartida.

| Rede | Nó | Aresta | Para que serve |
| --- | --- | --- | --- |
| L-space | parada (agrupadas a até 50 m) | o ônibus vai de uma parada direto para a seguinte; pesos: partidas/dia, nº de linhas, metros | caminhos pela rua, robustez, laços fracos |
| P-space | parada | uma mesma linha passa pelas duas | baldeações: distância − 1 |
| C-space | linha | as duas linhas param numa mesma parada | rede de linhas |

## Resultados principais

1. **Para trocar de ônibus, a rede depende de poucos pontos.** Em 2026, metade das baldeações passa por 23 paradas (eram 31 em 2018 e 24 em 2022): 18 terminais, as praças Rui Barbosa e Tiradentes, a Estação Central e os tubos Comendador Fontana e Passeio Público. Para atravessar a cidade, não: no trajeto pela rua, a intermediação é menos concentrada que num nulo com a mesma geografia (z de −8 a −9).
2. **Quando um ponto fecha, sofre a periferia e quem depende de um ponto só.** O dano cresce com a distância ao Centro (ρ 0,61 a 0,67). Em 2026, 15 dos 75 bairros concentram metade do dano num único ponto. O custo de fechar um ponto acompanha a intermediação dele (correlação de postos de 0,85 a 0,91); contar as linhas que passam ali não basta. Exemplo: com o Pinheirinho fechado, o Caximba faz uma baldeação a mais.
3. **Laços fracos ao contrário do de Onnela.** Tirar primeiro os trechos com poucos ônibus quase não parte a rede, porque eles ficam nas pontas. Com o peso relativo (backbone), esse efeito some.
4. **O corte de 2018 a 2022 (−20% de oferta) caiu no miolo.** O Centro perdeu 40% das partidas. A recuperação de 2026 devolveu um terço e foi para outros bairros. O desenho da rede quase não mudou (jackknife por linha).
5. **Ao lado de outras cidades:**
   - Curitiba tem 1,8 baldeação em média, contra 1,7 em Paris.
   - O caminho no P-space (2,8) fica no topo da faixa de 22 cidades polonesas (1,80 a 2,90).
   - O grau no P-space segue uma exponencial, não uma lei de potência.

   Os detalhes e as fontes estão em [`docs/trabalhos-parecidos.md`](docs/trabalhos-parecidos.md).

Todo o código está em [`rede_onibus_curitiba.ipynb`](rede_onibus_curitiba.ipynb), com as tabelas e figuras já gravadas. Dá para ler o notebook aqui no GitHub sem rodar nada.

## Como rodar

Precisa do [uv](https://docs.astral.sh/uv/) e de Python 3.13.

```bash
uv venv --python 3.13
uv pip install -r requirements.txt jupyterlab
uv run jupyter lab rede_onibus_curitiba.ipynb
```

Depois, `Run All`. O notebook baixa os dados da URBS e do IBGE, monta as redes e roda as análises. A execução completa leva cerca de 1 hora num computador com 8 GB de RAM. As seções lentas são a 4 (centralidades e nulos), a 9 (fechamentos) e a 10 (jackknife).

Tudo usa `SEED = 42`, com um gerador de números aleatórios por análise e por ano: tirar uma análise não muda os sorteios das outras.

## Seções do notebook

| Seção | O que faz | Saídas principais |
| --- | --- | --- |
| 1. Dados | baixa e trata os arquivos da URBS de 10/10 de 2018, 2022 e 2026 | `data/processed/*.csv` |
| 2. As três redes | agrupa paradas (50 m) e monta L, P e C-space, sem rede bipartida | `nodes.csv`, `edges_L_AAAA.csv` |
| 3. Estrutura | tamanho, caminho médio, clustering e distribuição de grau | `tab_basicas`, `tab_ajuste_grau`, `fig_ccdf_grau` |
| 4. Poucos pontos? | intermediação no L e no P-space (exata, sem amostra), concentração contra dois nulos | `tab_concentracao`, `tab_concentracao_troca`, `tab_top_paradas`, `fig_intermed_grau_2026` |
| 5. Comunidades | Louvain e comparação com os bairros | `tab_comunidades`, `fig_mapa_comunidades_2026` |
| 6. GNN | previsão de ligações com GAE, feedforward e heurísticas; contagem de trechos novos e extintos | `tab_previsao_*`, `tab_trechos_novos`, `fig_previsao_ligacoes` |
| 7. Cortes de oferta | destino de cada linha, partidas por categoria e por bairro | `tab_destino_linhas`, `tab_partidas_categoria`, `tab_partidas_bairro` |
| 8. Laços fracos | teste de Onnela com peso bruto e backbone; onde ficam os trechos fracos | `tab_onnela_AAAA`, `tab_elos_fracos`, `tab_pontes_por_quarto`, `trechos_AAAA.csv` |
| 9. Falhas | fechamento de pontos, dano por bairro, bairros que dependem de um ponto só, falha ao acaso, ataque e desvio | `tab_pontos_integracao`, `tab_dano_bairro`, `tab_pendurados`, `tab_dano_entre_anos`, `tab_molloy_reed`, `tab_desvio_topo` |
| 10. Sensibilidade | raio de agrupamento e jackknife de linhas | `tab_sensibilidade_raio`, `tab_mudanca_anos_jackknife` |
| 11. Figuras da apresentação | refaz as 18 figuras dos slides só a partir das tabelas gravadas (cerca de 1 minuto); compara o custo de fechar um ponto com a intermediação e com o número de linhas | `results/figuras/slides/*.png`, `tab_dano_x_centralidade` |

## Estrutura

| Caminho | Conteúdo |
| --- | --- |
| `rede_onibus_curitiba.ipynb` | todo o código (1.891 linhas), com as saídas gravadas |
| `requirements.txt` | versões fixas das bibliotecas |
| `docs/trabalhos-parecidos.md` | pesquisa de trabalhos parecidos e o que aproveitamos |
| `data/` e `results/` | criadas ao rodar o notebook: dados baixados, tabelas (`tab_*.csv`) e figuras (fora do Git) |

## Limites

- São horários programados, não realizados.
- As distâncias são em linha reta, não pela rua.
- Cada parada pesa igual no bairro, sem dado de população ou de demanda.
- O efeito de fechar a Praça Rui Barbosa depende do raio usado para agrupar as paradas (seção 10).
- Não há validação com a pesquisa Origem-Destino.

## Referências principais

- Barabási, *Network Science* (2016), cap. 8.
- Sienkiewicz e Hołyst (2005), *Phys. Rev. E* 72, 046127.
- von Ferber et al. (2009), *EPJ B*.
- Berche et al. (2009), *EPJ B*.
- von Ferber et al. (2012), *J. Transp. Secur.*
- Barthélemy (2011), *Phys. Rep.* 499.
- De Bona et al. (2016), *Math. Probl. Eng.*
- Onnela et al. (2007), *PNAS*.
- Neal (2024), *PLoS ONE*.
- Latora e Marchiori (2001), *Phys. Rev. Lett.* 87.
