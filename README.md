# Rede de ônibus de Curitiba como grafo (2018, 2022 e 2026)

Projeto final de Ciência das Redes (UTFPR). Autores: Renzo Tognella e Leandro Nogarotto.

**Perguntas:**
1. Curitiba depende de poucos pontos de integração?
2. Quando um deles fecha, quem sofre?
3. Para onde foram os cortes de ônibus?
4. Isso mudou entre 2018, 2022 e 2026?

Os dados são a programação da URBS (dia útil de 10/10 de cada ano) e a malha de bairros do IBGE de 2022.

## As três redes

Todas saem direto dos itinerários. Não usamos rede bipartida.

| Rede | Nó | Aresta | Para que serve |
| --- | --- | --- | --- |
| L-space | parada (agrupadas a até 50 m) | o ônibus vai de uma parada direto para a seguinte; pesos: partidas/dia, nº de linhas, metros | caminhos pela rua, robustez, laços fracos |
| P-space | parada | uma mesma linha passa pelas duas | baldeações: distância − 1 |
| C-space | linha | as duas linhas param numa mesma parada | rede de linhas |

## Resultados principais

1. **Para trocar de ônibus, a rede depende de poucos pontos.** Metade das baldeações passa por 23 paradas: 19 terminais, as praças Rui Barbosa e Tiradentes e os tubos Comendador Fontana e Passeio Público. Para atravessar a cidade, não: no trajeto pela rua, a intermediação é menos concentrada que num nulo com a mesma geografia (z de −7 a −9).
2. **Quando um ponto fecha, sofre a periferia e quem depende de um ponto só.** O dano cresce com a distância ao Centro (ρ 0,61 a 0,67). 15 dos 75 bairros concentram metade do dano num único ponto. Exemplo: com o Pinheirinho fechado, o Caximba faz uma baldeação a mais.
3. **Laços fracos ao contrário do de Onnela.** Tirar primeiro os trechos com poucos ônibus quase não parte a rede, porque eles ficam nas pontas. Com o peso relativo (backbone), esse efeito some.
4. **O corte de 2018 a 2022 (−20% de oferta) caiu no miolo.** O Centro perdeu 40% das partidas. A recuperação de 2026 devolveu um terço e foi para outros bairros. O desenho da rede quase não mudou (jackknife por linha).
5. **Ao lado de outras cidades:**
   - Curitiba tem 1,8 baldeação em média, contra 1,7 em Paris.
   - O caminho no P-space (2,8) fica no topo da faixa de 22 cidades polonesas (1,80 a 2,90).
   - O grau no P-space segue uma exponencial, não uma lei de potência.

   Os detalhes e as fontes estão em [`docs/trabalhos-parecidos.md`](docs/trabalhos-parecidos.md).

As tabelas e figuras não ficam no repositório: rode os scripts abaixo e elas saem em `results/`.

## Como rodar

Precisa do [uv](https://docs.astral.sh/uv/). Cada script declara as próprias dependências (PEP 723). Rode da raiz do repositório, nesta ordem.

```bash
uv run scripts/00_baixar_dados.py      # URBS (3 anos) e malha do IBGE; confere o sha256 em data/manifest.csv
uv run scripts/01_parse_urbs.py
uv run scripts/02_agrupar_paradas.py
uv run scripts/03_frequencia.py
uv run scripts/04_rede_L.py
uv run scripts/05_parada_bairro.py
uv run scripts/checks.py               # falha se alguma contagem esperada mudar
```

Análises. Em 8 GB de RAM, rode um script pesado por vez.

```bash
uv run scripts/10_redes_P_C.py         # GraphML para o Gephi e tamanho de L, P e C
uv run scripts/11_estrutura.py         # básicas, grau em L e P, nulos, mundo pequeno, assortatividade (~15 min)
uv run scripts/12_centralidades.py     # intermediação, concentração vs nulos, intermediação × grau, s(k) (~35 min)
uv run scripts/13_comunidades.py       # Louvain e Leiden, 9 resoluções x 30 sementes (~4 min)
uv run scripts/14_gnn.py               # previsão de ligações com GAE, Feedforward e heurísticas (~2 min)
uv run scripts/16_evolucao_linhas.py   # destino de cada linha e partidas por categoria
uv run scripts/17_elos_fracos.py       # teste de Onnela com peso bruto e backbone (~2 min)
OMP_NUM_THREADS=1 uv run scripts/20_cenarios_falha.py   # fechamento de pontos, falha e ataque (~35 min por ano)
uv run scripts/21_centro_periferia.py  # Molloy-Reed, área sob a curva, dano por bairro, figuras
OMP_NUM_THREADS=1 uv run scripts/22_sensibilidade.py --conjuntos raios exclusoes datas jackknife
uv run scripts/22_sensibilidade.py --so-juntar
```

Tudo usa `SEED = 42`, e duas execuções dão o mesmo resultado. Os parâmetros (anos, raio, exclusões, sistema de coordenadas) ficam em `scripts/config.json`.

## Estrutura

| Caminho | Conteúdo |
| --- | --- |
| `scripts/00` a `05`, `checks.py` | download, limpeza, agrupamento de paradas, frequência e rede L |
| `scripts/10` a `14` | estrutura, centralidades, comunidades e GNN |
| `scripts/16`, `17` | evolução das linhas e laços fracos |
| `scripts/20` a `22` | cenários de falha, centro × periferia e sensibilidades |
| `scripts/redes.py` | montagem das redes L, P e C, distâncias e modelos nulos |
| `scripts/cenarios.py` | baldeações após remover pontos (modos "passa direto" e "via bloqueada") |
| `results/` | criada ao rodar: tabelas (`tab_*.csv`), resumos (`metricas_*.json`) e figuras (fora do Git) |
| `docs/trabalhos-parecidos.md` | pesquisa de trabalhos parecidos e o que aproveitamos |
| `data/` | `manifest.csv` versionado; `raw/` e `processed/` são gerados pelos scripts |

## Limites

- São horários programados, não realizados.
- As distâncias são em linha reta, não pela rua.
- Cada parada pesa igual no bairro, sem dado de população ou de demanda.
- A intermediação no P-space é estimada com 500 paradas de origem.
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
