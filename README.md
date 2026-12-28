# Forza Vinyl RS

Programa em **Rust** para transformar qualquer imagem (PNG, JPG, WebP, BMP) em um **grupo de vinis do Forza**, geometrizado com formas nativas do jogo (Square, Circle, Triangle, Right triangle) e **exportado direto para o save local** (FH4/FH5/FH6, Steam ou Xbox app) ou no formato **`.3so` do [ForzaLiveryStudio](https://github.com/Arstz/ForzaLiveryStudio)** — sem injetar nada na memória do jogo.

> Inspirado no [forza-painter](https://github.com/forza-painter/forza-painter) (MIT) na parte de geometrização, mas usando o método offline do ForzaLiveryStudio (FLS): o app gera os blobs nativos (`C_group`, `header`, miniatura) e grava um container novo no save com backup automático; o `.3so` + FLS continua disponível como alternativa. Nenhum processo do jogo é aberto, lido ou modificado.

![status](https://img.shields.io/badge/status-MVP%20funcional-orange) ![licença](https://img.shields.io/badge/licen%C3%A7a-AGPL--3.0-blue)

![Interface do Forza Vinyl RS](docs/images/gui.png)

*Interface: imagem importada, controles de geometrização à esquerda e preview no canvas vazio à direita.*

## Recursos

- **Interface gráfica** (`forza-vinyl-gui`, eframe/egui 0.38) em pt-BR, tema escuro.
- **Importar imagem** por diálogo, arrastando e soltando na janela ou passando o caminho na linha de comando.
- **Geometrização** com as 4 primitivas nativas (ids 101-104), orçamento de até 3.000 formas, seed reproduzível e 3 presets (Rascunho 192 px, Equilibrado 384 px, Alta qualidade 512 px de canvas de trabalho).
- **Fase 1 — “inteligente” e econômico em camadas**:
  - **propostas estruturadas** derivadas da própria imagem (paleta → componentes → retângulos exatos, elipses, triângulos e furos) competem com o lote aleatório: um “H” vira 3 Squares em vez de dezenas de círculos;
  - **parada por ganho marginal** e **compactação** pós-geração (poda das camadas de menor contribuição com guarda de RMSE), ambos opcionais na GUI e na CLI;
  - medido no logo Hoonigan: 400 camadas com RMSE 6,67 (motor antigo: 10,75); 1101 camadas com RMSE 3,08 (motor antigo com 1500: 4,32). Detalhes em [`docs/PHASE1.md`](docs/PHASE1.md).
- **Suavidade / menos “cara de geometria”**:
  - **peso por contornos** (Sobel + dilatação): linhas, letras e bordas valem mais que áreas lisas — controle “Ênfase em contornos” (0–5, padrão 2,5);
  - **viés para formas suaves**: mais círculos/quadrados, menos triângulos (opcional);
  - **spill cost por alpha**: no fundo transparente, o custo de pintar perto da silhueta cai com o alpha, permitindo refinar bordas sem vazar para o transparente;
  - **sem parada prematura**: quando o lote aleatório não melhora, uma fase de resgate tenta candidatos cada vez menores nos pixels de maior erro e micro-formas determinísticas — letras pequenas (ex.: “ENERGY”) continuam sendo refinadas até o fim do orçamento.
- **GPU via wgpu** (Vulkan/DX12): o lote de candidatos aleatórios de cada camada é pontuado em paralelo por um compute shader (1 workgroup por candidato); refinamento e resgate no CPU; fallback automático para CPU multi-thread (`rayon`).
- **Preview no próprio app, em espaço vazio**: canvas quadrado, sem modelo de carro:
  - modos **Original**, **Reconstruído** e **Sobreposição** (cortina arrastável);
  - atualização **ao vivo** durante a geração;
  - fundo do preview: xadrez (transparente), branco, preto, cinza ou cor personalizada;
  - zoom com a roda do mouse, arrastar para mover, botão “Ajustar”.
- **Dois modos de fundo do grupo**:
  - `Transparente`: as formas só cobrem as áreas opacas do PNG (alpha ≥ 128); o resto fica transparente no vinil;
  - `Cor sólida`: a imagem é composta sobre a cor escolhida e o quadrado inteiro é pintado.
- **Exportação direta para o jogo** (offline, sem injeção):
  - detecção automática de **FH4, FH5 e FH6** instalados (Steam e Xbox app/MS Store) e dos respectivos saves;
  - seletor de jogo/versão no app + botão **Exportar para o jogo** com confirmação, backup automático e bloqueio se o jogo estiver aberto;
  - escreve o container nativo `C_group` + `header` + miniatura direto no save (veja [`docs/DIRECT_EXPORT.md`](docs/DIRECT_EXPORT.md) para o status de validação de cada alvo).
- **Exportação alternativa**:
  - `.3so` (projeto do ForzaLiveryStudio) — formato validado abrindo no FLS 2.0.1 (mostra “Shapes loaded: N” e as camadas com nomes, cores e formas corretas — veja o screenshot em [`docs/images/fls-2.0.1-validation.png`](docs/images/fls-2.0.1-validation.png));
  - `preview.png` 1024×1024 com fundo transparente;
  - `shapes.json` com todas as camadas e metadados;
  - botão **“Abrir no ForzaLiveryStudio”** (se o executável do FLS estiver configurado).
- **CLI** (`forza-vinyl-cli`) para geração em lote / scripts, incluindo `--export-key fh5-steam` para gerar e exportar direto.

## Compilar

Requisitos: Rust estável (testado com 1.100.1). O repositório fixa `stable-x86_64-pc-windows-gnu` em `rust-toolchain.toml` porque o linker MSVC não estava instalado na máquina de desenvolvimento; se você tem Visual Studio Build Tools, pode apagar esse arquivo ou trocar o canal para `stable` (MSVC).

```powershell
cd D:\forza-vinyl-rs
cargo build --release
```

Binários gerados:

- `target\release\forza-vinyl-gui.exe` — aplicativo com interface;
- `target\release\forza-vinyl-cli.exe` — linha de comando.

## Usar a interface

1. Abra `forza-vinyl-gui.exe` (ou `cargo run --release -p forza-vinyl-gui`).
2. Clique em **Abrir imagem…** (ou arraste um PNG/JPG/WebP/BMP para a janela).
3. Escolha:
   - **Fundo do grupo**: Transparente ou Cor sólida;
   - **Qualidade**: Rascunho / Equilibrado / Alta qualidade;
   - **Formas**: quantidade desejada (50–3000; 1500 é um bom começo, 3000 para máximo detalhe);
   - **Seed** (mesma seed + mesmas opções = mesmas formas) e **Primitivas**;
   - **Ênfase em contornos** (0–5; padrão 2,5) e **Preferir formas suaves**;
   - **Propor formas estruturadas**, **Compactar camadas ao final** e **Parar quando o ganho ficar marginal** — os três ligados por padrão e voltados a usar o mínimo de camadas;
   - **Usar GPU (wgpu)** (se disponível; o topo mostra o adaptador, ex.: `GPU NVIDIA GeForce RTX 3060 Ti (Vulkan)`).
4. Clique em **Geometrizar**. O preview “Reconstruído” atualiza ao vivo; dá para cancelar e exportar o resultado parcial.
5. Compare com **Original** / **Sobreposição** (arraste a linha central), troque o fundo do preview e use zoom/pan à vontade.
6. No painel **Resultado e exportação**, use **Exportar direto para o jogo** (seção “Exportar direto para o jogo”: escolha o jogo detectado e confirme) ou salve o `.3so` para o ForzaLiveryStudio.

### Exportar para o jogo

**Caminho principal — exportação direta (offline):**

1. O app detecta os Forza instalados (FH4, FH5, FH6 — Steam e/ou Xbox app) e o save de cada um. Escolha o jogo no seletor **Jogo** (botão “Detectar jogos novamente” reescaneia).
2. Feche o jogo (e, no Steam, reinicie o Steam antes de abrir o jogo depois de exportar, para o Steam Cloud enxergar os arquivos novos).
3. Clique em **Exportar para o jogo** e confirme. O app:
   - recusa se algum `ForzaHorizon4/5/6.exe` estiver rodando;
   - copia todos os arquivos atuais do save para `%LOCALAPPDATA%\forza-vinyl-rs\backups\...`;
   - grava um container **novo** (`LayerGroup_0000_<timestamp>`) — nunca sobrescreve um vinil existente.
4. Abra o jogo e procure o grupo pelo nome do projeto nos seus grupos de vinil.

Alvos e formatos: FH5 Steam (arquivos soltos `.C_group/.header/.thumb.png`), FH4 Steam (idem, v4), FH6 Steam (`.thumb.webp`), FH6 Xbox app (pasta de container no `ContainersRoot` PGS) e FH4/FH5 Xbox app (append transacional no `containers.index` WGS). Status de validação, detalhes técnicos e riscos: [`docs/DIRECT_EXPORT.md`](docs/DIRECT_EXPORT.md).

**Alternativa — `.3so` + ForzaLiveryStudio:** salve o `.3so` e abra no FLS 2.0.1+; use **Export** (PGS/asset folder no FH6; WGS / add new container no FH5/FH4 apontando para o `containers.index`). O FLS faz lock, backup em `.fls-wgs-backups/` e escrita atômica do índice.

Os dois caminhos evitam totalmente scan/injeção de memória e automação do jogo rodando — o que reduz muito o risco em relação a ferramentas como forza-painter. Ainda assim **não é risco zero**: é uma ferramenta não oficial que mexe em save/arquivos de jogo; use por sua conta e risco, prefira uso pessoal/offline e guarde os backups. Veja também o [aviso do próprio FLS](https://github.com/Arstz/ForzaLiveryStudio).

## CLI

```powershell
# Rascunho rápido com 200 formas, fundo transparente, GPU automática
.\target\release\forza-vinyl-cli.exe generate arte.png --out out\arte --name minha-arte --shapes 200 --preset draft

# Foto com 3000 formas, fundo preto sólido, preset alto
.\target\release\forza-vinyl-cli.exe generate foto.jpg --out out\foto --shapes 3000 --preset high --background "#000000" --seed 7

# Só círculos e triângulos, CPU
.\target\release\forza-vinyl-cli.exe generate logo.png --out out\logo --only circle,triangle --backend cpu

# Gerar e já exportar direto para o FH5 Steam (com backup automático; jogo fechado)
.\target\release\forza-vinyl-cli.exe generate logo.png --out out\logo --shapes 1500 --preset high --export-key fh5-steam

# Informações da GPU
.\target\release\forza-vinyl-cli.exe gpu-info
```

Opções de `generate`: `--out`, `--name`, `--shapes` (1–3000), `--seed`, `--preset draft|balanced|high`, `--background transparent|#rrggbb`, `--only square,circle,triangle,right-triangle`, `--backend auto|cpu|gpu`, `--edge-emphasis` (padrão 2.5), `--no-smooth-bias`, `--no-structure`, `--no-compact`, `--no-auto-stop` (A/B e economia de camadas), `--preview-size` (padrão 1024) e `--export-key` (`fh4-steam`, `fh5-steam`, `fh5-xbox`, `fh4-xbox`, `fh6-steam`, `fh6-xbox`).

Saídas: `<nome>.3so`, `<nome>.3so.json` (cópia legível do JSON do projeto), `<nome>.shapes.json`, `<nome>.preview.png` (transparente), `<nome>.target.png` (original ajustado ao canvas).

Para abrir uma imagem direto no app: `forza-vinyl-gui.exe caminho\para\imagem.png`.

## Validação feita

1. **Core**: 46 testes unitários + 2 de integração (`cargo test -p forza-vinyl-core`), incluindo comparação CPU × GPU do scoring ponderado (cobertura/spill idênticos, ganho dentro de 0,3%, cor ±1), geração completa pelo backend GPU, payload/header nativos (`.C_group`/`header`), export FH5 Steam em pasta temporária (arquivos + backup), round-trip do índice WGS, detecção de retângulos/elipses estruturadas, prova de que candidatos estruturados melhoram o RMSE com o mesmo nº de camadas, e poda/auto-stop reduzindo camadas com qualidade equivalente.
2. **`.3so` no ForzaLiveryStudio 2.0.1 oficial** (release `windows_x64.7z`, 13/12/2026): um projeto de 1500 formas gerado pelo CLI abriu no FLS com “Shapes loaded: 1500”, camadas com os quatro tipos nativos (Square, Circle, Triangle, Right triangle), cores e orientação corretas no canvas. Screenshot: [`docs/images/fls-2.0.1-validation.png`](docs/images/fls-2.0.1-validation.png).
3. **GUI**: execução real no Windows (release) importando a imagem, geometrizando na GPU e exibindo o resultado no preview “Reconstruído”. Teste com logo em fundo transparente (só círculos): 1500 formas em ~5,5 s, texto pequeno legível (sem a parada prematura antiga).
4. **Exportação direta**: a gravação dos arquivos foi executada no save real do **FH5 Steam** de desenvolvimento, com backup completo prévio (a conferência visual dentro do FH5 depende de abrir o jogo com o Steam reiniciado). **FH4, FH5 Xbox (WGS) e FH6 (PGS/Steam) ainda não foram validados em jogo** — use o `.3so` + FLS como fallback nesses casos.
5. **Fase 1 (economia de camadas)**: benchmarks no logo Hoonigan e em foto, com A/B contra o motor antigo (`--no-structure --no-compact --no-auto-stop`); números em [`docs/PHASE1.md`](docs/PHASE1.md).

## Desempenho medido (RTX 3060 Ti, Vulkan, versão atual)

| Execução | Tempo |
| --- | --- |
| Equilibrado, 1500 formas, imagem 512×512 (canvas 384) | ~2,8 s |
| Alto, 3000 formas, logo 640×360 transparente (canvas 512) | ~11,8 s |
| Alto, 3000 formas, foto 512×512 (canvas 512) | ~11,7 s |

No caminho GPU, a GPU pontua um lote grande de candidatos aleatórios **+ ~96 candidatos estruturados** por camada; refinamento local (2 rodadas × 16 mutações no preset alto), resgate, auto-stop e compactação rodam no CPU. Estes números são do motor antigo (sem Fase 1); os comparativos de economia estão em `docs/PHASE1.md`.

## Formato e convenções

- Canvas do grupo: `[-128, 128] × [-128, 128]` em unidades de mundo, origem no centro, **y para cima**, rotação em graus **anti-horária**.
- Geometria nativa (de `assets/vector/shape_geometry.json.gz` do FLS):
  - `101 Square`: quadrado `[-64, 64]²`;
  - `102 Circle`: círculo de raio 64 (vira elipse com `scale_x ≠ scale_y`);
  - `103 Triangle`: vértices `(0, +55.43)`, `(±64.0055, −55.43)`;
  - `104 Right triangle`: vértices `(-64,-64)`, `(-64,64)`, `(64,-64)`.
- Transformação: `T · R · Shear · S` (mesma ordem do FLS).
- `.3so`: gzip de JSON com `format = "fls_editor_project"`, `version = 8`, `root.children` = camadas **de baixo para cima**; cor em **BGRA** `[b,g,r,255]`.
- Um grupo com N camadas é exportado com exatamente N formas — não precisa de template no jogo nem ungroup.

Mais detalhes em [`docs/FORMAT.md`](docs/FORMAT.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/DIRECT_EXPORT.md`](docs/DIRECT_EXPORT.md) e [`docs/PHASE1.md`](docs/PHASE1.md).

## Estrutura

```
crates/
  core/   biblioteca: imagem, primitivas, rasterizador, gerador, GPU (wgpu), .3so,
          encoders nativos (C_group/header), estrutura/compactação, detecção de jogos e exportação direta
  cli/    forza-vinyl-cli
  gui/    forza-vinyl-gui (eframe/egui)
docs/     arquitetura, formato e exportação direta
```

## Limitações conhecidas

- Gera **grupos de vinil** (não monta uma livery completa no carro; no jogo você aplica o grupo onde quiser).
- Formas opacas, sem máscaras/opacidade parcial; transparência do PNG é tratada como recorte (alpha ≥ 128), com custo de spill proporcional a `(1 − alpha)³` para permitir refinar a borda.
- Exportação direta: **FH5 Steam** é o alvo testado (gravação real com backup); **FH4 Steam, FH6 Steam, FH6 Xbox (PGS) e FH4/FH5 Xbox (WGS)** estão implementados conforme a documentação/código do FLS, mas ainda **não validados em jogo** nesta máquina. Nesses casos, o `.3so` + FLS é o fallback recomendado.
- Resultados variam levemente entre CPU e GPU (float); a seed fixa dá resultados reproduzíveis no mesmo backend.
- Imagens muito detalhadas (anime/fotos) ficam com aspecto “geometrizado” — quanto mais formas (até 3000) e maior o preset, melhor.

## Licença e créditos

- Licença: **AGPL-3.0-only** (veja `LICENSE`), compatível com o ForzaLiveryStudio.
- [ForzaLiveryStudio](https://github.com/Arstz/ForzaLiveryStudio) (Arstz, AGPL-3.0): formato `.3so`, documentação de `C_group`/`C_livery`/`WGS`, referência de `shape_geometry.json.gz`, `ProjectJsonVersion = 8`.
- [forza-painter](https://github.com/forza-painter/forza-painter) (AE, MIT): inspiração de fluxo/fluxo de geometrização; [geometrize-lib](https://samcodes.co.uk/) (Sam Twidale, MIT) e [Primitive](https://github.com/fogleman/primitive) (Michael Fogleman, MIT) como referências do algoritmo.
- Este projeto não é afiliado à Microsoft, Playground Games, Turn 10 ou ao ForzaLiveryStudio.
