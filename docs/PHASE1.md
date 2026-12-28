# Fase 1 — gerador "inteligente" (estrutura + economia de camadas)

Objetivo: **boa qualidade usando o mínimo de camadas disponíveis**. A Fase 1
mantém o otimizador guloso (compatível com `C_group`/`.3so`/exporta­ção direta)
e troca a busca "cego por estrutura" por propostas derivadas da imagem, além de
cortar o desperdício de camadas no fim do processo.

## O que mudou

### 1. Propostas estruturadas (`structure.rs`)

A cada camada, além do lote aleatório, entram no mesmo lote GPU/CPU ~96
candidatos derivados da imagem:

1. **Paleta**: bins RGB de 4 bits, até 8 cores dominantes; cada pixel opaco é
   atribuído à cor mais próxima.
2. **Componentes conexos** por cor (4-vizinhança), maiores primeiro.
3. Para cada componente:
   - **retângulos exatos** por extração de maior retângulo sólido (método do
     histograma, até 6 por componente) → barras, hastes de letras, molduras;
   - **elipse** ajustada ao bounding box (círculos/elipses);
   - **triângulos** (isósceles e retângulos) ajustados ao bbox de componentes
     inclinados → diagonais (A/N/V);
   - **furos** internos (ex.: o buraco do "O") geram elipse/retângulo de
     dentro — o anel sai com 2 formas: elipse externa + furo na cor do fundo.
4. Retângulo do canvas inteiro.

Tudo é pontuado pelo **mesmo scorer** (cor ótima média ponderada, ganho com
pesos de borda e custo de spill), então nada é aceito "por decreto": a forma
estruturada só vence se realmente melhorar o canvas. O pool é determinístico
(ordenação por contagem/área; sem ordem de `HashMap` vazando no gerador) e
respeita as primitivas habilitadas.

Resultado: um "H" de 3 barras retangulares é proposto como 3 Squares em vez de
aparecer por sorte entre centenas de círculos aleatórios.

### 2. Parada por ganho marginal (`auto_stop`)

Quando uma camada aceita melhora a energia ponderada em menos de `1e-6` da
energia inicial, a geração para (mínimo de 24 camadas). Evita gastar centenas
de camadas numa cauda imperceptível.

### 3. Compactação pós-geração (`compact`)

Depois de gerar, um passe de poda:

- calcula, por pixel, o **dono** (camada ativa mais acima) e a camada logo
  abaixo;
- custo de remover uma camada = aumento do erro ponderado nos pixels que ela
  é dona, caso voltem para a camada de baixo (ou para o canvas inicial).
  Camadas sobre pixels transparentes com custo negativo (spill) também entram;
- camadas com custo ≤ `0.10 ×` contribuição média por camada entram na fila,
  ordenadas por custo;
- remoções em lote com **busca por metade** no tamanho do lote, verificadas por
  replay real das camadas restantes e guardadas por tolerância de **+1,5% de
  RMSE** (rollback caso passe);
- repete até não haver remoção aceita (máx. 12 rodadas).

`GenerationOutcome::compaction` traz `before_count`, `after_count`, `removed`,
`before_rmse`, `after_rmse`. A GUI mostra "Compactação: X → Y camadas (RMSE …)" e
a CLI imprime a linha de compactação.

## Controles

| Onde | Controle | Padrão |
| --- | --- | --- |
| GUI | "Propor formas estruturadas (mais inteligente)" | ligado |
| GUI | "Compactar camadas ao final (menos formas)" | ligado |
| GUI | "Parar quando o ganho ficar marginal" | ligado |
| CLI | `--no-structure`, `--no-compact`, `--no-auto-stop` | desligam cada um |
| Debug | `FVR_DEBUG_COMPACT=1` | imprime custos/limiares da compactação |

## Benchmark (RTX 3060 Ti, logo Hoonigan 2000×511, preset Alto, seed 42, fundo sólido)

| Execução | Camadas | RMSE | Tempo |
| --- | --- | --- | --- |
| Motor antigo (`--no-structure --no-compact --no-auto-stop`), 400 | 400 | 10,75 | 1,5 s |
| **Fase 1**, 400 | 400 | **6,67** | 2,1 s |
| Motor antigo, 1500 | 1500 | 4,32 | 5,8 s |
| **Fase 1**, 1500 | **1101** | **3,08** (compactação 1284 → 1101) | 6,9 s |
| **Fase 1**, 3000 (orçamento máximo) | **1150** | **2,97** | 7,1 s |
| Foto 512×512, 3000, Fase 1 | 2758 | 17,69 (compactação 3000 → 2758, +1,5%) | 17,1 s |

Leituras:

- **Mesmas 400 camadas: −38% de erro** (10,75 → 6,67) graças às propostas
  estruturadas; o "H" e as letras ficam com retângulos/elipses exatos.
- **Menos camadas e mais qualidade** que o motor antigo: 1101 camadas com RMSE
  3,08 vs 1500 camadas com 4,32.
- Com orçamento 3000, o auto-stop + compactação param em **1150 camadas** com
  RMSE 2,97 — sobra mais da metade do orçamento do grupo/livery.
- Em fotos (sem estrutura chapada) o ganho é menor: a compactação troca ~8% das
  camadas por +1,5% de RMSE; dá para desligar em `--no-compact` / checkbox.
- A compactação custa ~0,5–1 s; todo o resto continua offline e sem injeção.

## Limites conhecidos (para a Fase 2)

A Fase 1 ainda é gulosa e sem planejamento global/`leeway`: formas não podem se
estender escondidas sob camadas de cima, e só temos 4 primitivas. Para logos e
anime cel-shaded, o modo vetorial (paleta → contornos → Compact Fit com leeway
+ formas curvas do catálogo FLS) deve reduzir para dezenas/centenas de camadas
— é o próximo salto (Fase 2).
