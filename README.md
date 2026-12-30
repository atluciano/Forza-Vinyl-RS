# Forza Vinyl RS

Programa em **Rust puro** para transformar qualquer imagem (PNG, JPG, WebP, BMP) em um **grupo de vinis do Forza**, usando as 4 formas nativas do jogo (`Square`, `Circle`, `Triangle`, `Right triangle` com suporte a `skew`) e **exportando direto para o save local** (FH4/FH5/FH6, Steam ou Xbox app) ou no formato **`.3so` do [ForzaLiveryStudio](https://github.com/Arstz/ForzaLiveryStudio)** — sem injetar nada na memória do jogo.

> O app gera os blobs nativos (`C_group`, `header`, miniatura) e grava um container novo no save com backup automático; o `.3so` + FLS continua disponível como alternativa. Nenhum processo do jogo é aberto, lido ou modificado.

![status](https://img.shields.io/badge/status-funcional-brightgreen) ![licença](https://img.shields.io/badge/licen%C3%A7a-AGPL--3.0-blue)

![Interface do Forza Vinyl RS](docs/images/gui.png)

*Interface: cartões de imagem, geração e exportação à esquerda e preview interativo em canvas vazio à direita.*

## Recursos

- **Backend único 100% CPU e determinístico**:
  - Motor otimizado em Rust puro com **Rayon** (multi-thread), **AVX2 + FMA** (`simd_score.rs`), scanline analítico (`ShapeScanline`) e layout SoA — sem dependência de GPU (`wgpu`/shaders) nem bibliotecas C++ externas;
  - **Determinismo bit-a-bit** sem necessidade de seed: execuções repetidas produzem exatamente as mesmas camadas e o mesmo RMSE, inclusive entre multi-thread e `RAYON_NUM_THREADS=1`.
- **Três modos de geração (`--mode`)**:
  - **`iterative` (Iterativo, padrão)**: pirâmide de erro 2D multi-escala + PCA local (`proposer.rs`) + propostas estruturadas com cache por AABB (`structure.rs`) + busca local determinística (*Hooke-Jeeves Pattern Search*) + fase de resgate — ideal para fotos, gradientes e ilustrações gerais;
  - **`vectorize` (Vetorizar)**: vetorização geométrica em Rust puro (`vectorizer.rs`) com quantização perceptual **OKLab** consciente de anti-aliasing, árvore de contenção pai→buraco→ilha (*Painter's algorithm*), ajuste exato de primitivas (círculos/elipses, OBB, triângulos, retângulos arredondados/cápsulas, arcos/recortes `C`/`U` e barras maximais) e triangulação de polígonos irregulares via `earcutr` mapeada para `RightTriangle` (#104) e `Square` (#101) com `skew` (`|skew| <= 1.0`) — mínimo de camadas e bordas limpas para logos, brasões e tipografia;
  - **`hybrid` (Híbrido)**: base vetorial geométrica limpa seguida pelo otimizador determinístico CPU apenas sobre o erro residual — ideal para logos com gradientes, sombras ou detalhes orgânicos.
- **Economia e qualidade de camadas**:
  - **4 presets de qualidade**: Rascunho (`192 px`), Equilibrado (`384 px`), Alta qualidade (`512 px`) e Ultra (`1024 px`), com orçamento de até 3.000 formas;
  - **peso por contornos** (Sobel + dilatação, padrão `2,5`), **viés para formas suaves**, **propostas estruturadas**, **parada automática por ganho marginal** e **compactação pós-geração** com guarda de RMSE;
  - **spill cost por alpha**: no fundo transparente, o custo de pintar fora da silhueta escala com `(1 − alpha)³`, mantendo bordas nítidas sem vazamento.
- **Interface gráfica** (`forza-vinyl-gui`, `eframe`/`egui 0.38`) em pt-BR, tema escuro:
  - painel esquerdo organizado em **3 cartões** (`IMAGEM`, `GERAÇÃO`, `RESULTADO E EXPORTAÇÃO`);
  - seletor segmentado de alta visibilidade **Modo: `Iterativo` · `Vetorizar` · `Híbrido`** e seção recolhível **Opções avançadas** (primitivas, contornos, viés suave, propostas estruturadas, parada marginal e compactação);
  - preview em espaço vazio com modos **Original**, **Reconstruído** e **Sobreposição** (cortina arrastável), atualização ao vivo, fundo selecionável (xadrez, branco, preto, cinza ou personalizado), zoom e pan;
  - configurações persistidas em `%APPDATA%\forza-vinyl-rs\settings.json`.
- **Dois modos de fundo do grupo**:
  - `Transparente`: as formas cobrem apenas as áreas opacas do PNG (`alpha ≥ 128`); o restante permanece transparente no vinil;
  - `Cor sólida`: a imagem é composta sobre a cor escolhida e todo o canvas quadrado é pintado.
- **Exportação direta para o jogo** (offline, sem injeção):
  - detecção automática de **FH4, FH5 e FH6** instalados (Steam e Xbox app/MS Store) e seus respectivos saves;
  - confirmação prévia, bloqueio se algum Forza estiver aberto, backup automático completo e criação de container novo (`C_group` + `header` + miniatura) sem sobrescrever vinis existentes (detalhes em [`docs/DIRECT_EXPORT.md`](docs/DIRECT_EXPORT.md)).
- **Exportação alternativa**:
  - `.3so` (projeto do ForzaLiveryStudio, validado no FLS 2.0.1 — veja [`docs/images/fls-2.0.1-validation.png`](docs/images/fls-2.0.1-validation.png));
  - `preview.png` 1024×1024 transparente;
  - `shapes.json` com todas as camadas (incluindo `mode` e `skew`) e metadados;
  - botão **“Abrir no FLS”** quando o executável do ForzaLiveryStudio está configurado.
- **CLI** (`forza-vinyl-cli`) para automação, comparação de modos e exportação direta (`--export-key`).

## Compilar

Requisitos: Rust estável (`stable`). No Windows com Visual Studio Build Tools (MSVC):

```powershell
$env:RUSTUP_TOOLCHAIN = "stable-x86_64-pc-windows-msvc"
cargo build --release --workspace
```

(O arquivo `rust-toolchain.toml` define o alvo padrão do ambiente de desenvolvimento; você pode sobrescrever pela variável de ambiente `RUSTUP_TOOLCHAIN` acima.)

Binários gerados:

- `target\release\forza-vinyl-gui.exe` — aplicativo com interface gráfica;
- `target\release\forza-vinyl-cli.exe` — interface de linha de comando.

## Usar a interface

1. Abra `forza-vinyl-gui.exe` (ou `cargo run --release -p forza-vinyl-gui`, ou arraste uma imagem para o executável).
2. No cartão **IMAGEM**, clique em **Abrir imagem…** (ou arraste um PNG/JPG/WebP/BMP para a janela) e escolha **Fundo** (`Transparente` ou `Cor sólida`).
3. No cartão **GERAÇÃO**, escolha:
   - **Modo**: `Iterativo` (fotos/gradientes), `Vetorizar` (logos/tipografia no mínimo de camadas) ou `Híbrido` (base vetorial + refinamento);
   - **Qualidade**: Rascunho (`192 px`) / Equilibrado (`384 px`) / Alta qualidade (`512 px`) / Ultra (`1024 px`);
   - **Formas / Máx. formas**: orçamento de 50 a 3000 camadas;
   - **Opções avançadas** (recolhível): seleção individual de primitivas (`#101`–`#104`), ênfase em contornos, preferência por formas suaves, propostas estruturadas, parada por ganho marginal e compactação ao final.
4. Clique em **Geometrizar**. O preview **Reconstruído** atualiza ao vivo e pode ser cancelado preservando o resultado parcial.
5. Compare usando **Original**, **Reconstruído** e **Sobreposição** (arraste a cortina), troque o fundo do preview e use zoom/pan.
6. No cartão **RESULTADO E EXPORTAÇÃO**, use **Exportar para o jogo** ou salve `.3so`, `PNG` e `JSON`.

### Exportar para o jogo

**Caminho principal — exportação direta (offline):**

1. O app detecta os Forza instalados (FH4, FH5, FH6 — Steam e/ou Xbox app) e o save de cada um.
2. Feche o jogo (no Steam, reinicie o cliente Steam antes de reabrir o jogo para o Steam Cloud reconhecer os arquivos novos).
3. Clique em **Exportar para o jogo** e confirme. O app recusa exportar se algum `ForzaHorizon4/5/6.exe` estiver em execução, faz backup em `%LOCALAPPDATA%\forza-vinyl-rs\backups\...` e grava um container novo (`LayerGroup_0000_<timestamp>`).
4. Abra o jogo e procure o grupo pelo nome do projeto nos seus grupos de vinil.

Alvos e formatos: FH5 Steam (arquivos soltos `.C_group/.header/.thumb.png`), FH4 Steam (v4), FH6 Steam (`.thumb.webp`), FH6 Xbox app (pasta de container no `ContainersRoot` PGS) e FH4/FH5 Xbox app (append transacional no `containers.index` WGS). Detalhes e status de validação em [`docs/DIRECT_EXPORT.md`](docs/DIRECT_EXPORT.md).

**Alternativa — `.3so` + ForzaLiveryStudio:** salve o `.3so`, abra no FLS 2.0.1+ e use **Export**.

Ambos os caminhos são 100% offline (sem scan/injeção de memória nem automação com o jogo aberto). Ainda assim, trata-se de uma ferramenta não oficial que grava arquivos de save — use por sua conta e risco e preserve os backups.

## CLI

```powershell
# Vetorização geométrica de um logo transparente (mínimo de camadas, bordas limpas)
.\target\release\forza-vinyl-cli.exe generate logo.png --out out\logo --name meu-logo --mode vectorize --shapes 300 --preset balanced --background transparent

# Modo híbrido (base vetorial + refinamento iterativo em sombras/gradientes)
.\target\release\forza-vinyl-cli.exe generate logo.png --out out\logo-hyb --mode hybrid --shapes 300 --preset balanced --background transparent

# Modo iterativo para foto/ilustração em fundo sólido
.\target\release\forza-vinyl-cli.exe generate foto.jpg --out out\foto --mode iterative --shapes 1500 --preset high --background "#000000"

# Restringir primitivas e exportar direto para o FH5 Steam (jogo fechado; backup automático)
.\target\release\forza-vinyl-cli.exe generate logo.png --out out\logo --mode vectorize --only square,circle --export-key fh5-steam
```

Opções de `generate`: `--out`, `--name`, `--mode iterative|vectorize|hybrid` (padrão `iterative`), `--shapes` (1–3000), `--preset draft|balanced|high|ultra`, `--background transparent|#rrggbb`, `--only square,circle,triangle,right-triangle`, `--edge-emphasis` (padrão `2.5`), `--no-smooth-bias`, `--no-structure`, `--no-compact`, `--no-auto-stop`, `--preview-size` (padrão `1024`) e `--export-key` (`fh4-steam`, `fh5-steam`, `fh5-xbox`, `fh4-xbox`, `fh6-steam`, `fh6-xbox`).

Saídas geradas: `<nome>.3so`, `<nome>.3so.json` (JSON legível para inspeção), `<nome>.shapes.json`, `<nome>.preview.png` (transparente) e `<nome>.target.png`.

Para abrir uma imagem direto na GUI: `forza-vinyl-gui.exe caminho\para\imagem.png`.

## Formato e convenções

- Canvas do grupo: `[-128, 128] × [-128, 128]` em unidades de mundo, origem no centro, **y para cima**, rotação em graus **anti-horária**.
- Geometria nativa (de `assets/vector/shape_geometry.json.gz` do FLS):
  - `101 Square`: quadrado `[-64, 64]²`;
  - `102 Circle`: círculo de raio `64` (vira elipse com `scale_x ≠ scale_y`);
  - `103 Triangle`: vértices `(0, +55.43)`, `(±64.0055, −55.43)`;
  - `104 Right triangle`: vértices `(-64, -64)`, `(-64, 64)`, `(64, -64)` (`lx >= -64`, `ly >= -64`, `lx + ly <= 0`).
- Transformação: `T · R · Shear(skew) · S` (mesma ordem do FLS), com suporte completo a `skew` (`|skew| <= 1.0` na vetorização) em `shapes.rs`, `raster.rs`, `.3so`, `shapes.json` e `C_group`.
- `.3so`: gzip de JSON com `format = "fls_editor_project"`, `version = 8`, `root.children` = camadas **de baixo para cima**; cor em **BGRA** `[b, g, r, 255]`.

Mais detalhes em [`docs/FORMAT.md`](docs/FORMAT.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) e [`docs/DIRECT_EXPORT.md`](docs/DIRECT_EXPORT.md).

## Estrutura

```
crates/
  core/   biblioteca 100% Rust puro (CPU determinístico):
          model, shapes (scanline + skew), target, raster, simd_score (AVX2/FMA),
          proposer (pirâmide 2D + PCA), structure, vectorizer (OKLab + earcutr),
          generator (iterative/vectorize/hybrid + compactação), fls (.3so),
          export, native (C_group/header) e direct (detecção + exportação direta)
  cli/    forza-vinyl-cli (clap)
  gui/    forza-vinyl-gui (eframe/egui 0.38)
docs/     arquitetura, formato e exportação direta
```

## Limitações conhecidas

- Gera **grupos de vinil** (não monta uma livery completa no carro; no jogo você aplica o grupo onde quiser).
- Formas opacas, sem máscaras nem opacidade parcial; transparência do PNG é tratada como recorte (`alpha ≥ 128`) com custo de spill proporcional a `(1 − alpha)³`.
- Exportação direta: **FH5 Steam** foi validado em gravação real com backup; **FH4 Steam, FH6 Steam, FH6 Xbox (PGS) e FH4/FH5 Xbox (WGS)** seguem a especificação do FLS e possuem testes unitários, mas ainda sem validação visual dentro do jogo nesta máquina — use `.3so` + FLS como fallback nesses alvos.
- Fotos ou ilustrações muito ricas em textura/gradiente ficam mais bem representadas no modo `iterative` ou `hybrid` com orçamento maior (1500–3000 formas); o modo `vectorize` é otimizado para logos, brasões, ícones e tipografia de cores sólidas.

## Licença e créditos

- Licença: **AGPL-3.0-only** (veja `LICENSE`), compatível com o ForzaLiveryStudio.
- [ForzaLiveryStudio](https://github.com/Arstz/ForzaLiveryStudio) (Arstz, AGPL-3.0): formato `.3so`, documentação de `C_group`/`C_livery`/`WGS`, referência de `shape_geometry.json.gz`, `ProjectJsonVersion = 8`.
- Este projeto não é afiliado à Microsoft, Playground Games, Turn 10 ou ao ForzaLiveryStudio.
