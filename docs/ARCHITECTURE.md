# Arquitetura

O `forza-vinyl-rs` utiliza uma arquitetura de **backend único 100% CPU em Rust puro** (Rayon + AVX2/FMA, sem `wgpu`/GPU nem dependências C++), garantindo determinismo bit-a-bit entre execuções e entre 1 thread (`RAYON_NUM_THREADS=1`) e multi-thread nos três modos de geração (`iterative`, `vectorize` e `hybrid`).

```
crates/
  core/                      forza-vinyl-core (lib)
    src/model.rs             ShapeKind, ShapeLayer (com skew), VinylGroup, BackgroundMode
    src/shapes.rs            geometria nativa 101-104, transformações inversa/direta, AABB,
                             ShapeScanline analítico com suporte completo a skew
    src/target.rs            carregamento/ajuste da imagem, TargetCanvas (pesos Sobel, spill, SoA)
    src/raster.rs            rasterizador tiled paralelo com supersampling (preview PNG)
    src/simd_score.rs        kernels AVX2+FMA (com fallback escalar) sobre spans de scanline
    src/proposer.rs          ErrorPyramid 2D incremental + NMS + PCA 2D local determinístico
    src/structure.rs         propostas estruturadas (retângulos exatos, elipses, triângulos, furos)
    src/vectorizer.rs        vetorização geométrica pura: OKLab + AA cleanup, árvore de contenção,
                             ajuste de primitivas, earcutr e decomposição QR com skew
    src/generator.rs         GenerationMode (Iterative / Vectorize / Hybrid), estado do canvas,
                             scoring paralelo determinístico, Hooke-Jeeves Pattern Search,
                             resgate, parada marginal e compactação strip-paralela
    src/fls.rs               escritor/leitor/validador de .3so (serialização direta sem DOM)
    src/export.rs            shapes.json (com mode e skew), preview PNG
    src/native.rs            encoders nativos: C_group (geração 3), header (v4/v6/v7, WGS), miniaturas
    src/direct.rs            detecção de jogos/saves + exportação direta (Steam, PGS, WGS)
  cli/                       forza-vinyl-cli (clap)
  gui/                       forza-vinyl-gui (eframe/egui 0.38)
```

## Fluxo Geral

1. **Imagem → `TargetCanvas` (`target.rs`)**: a imagem é ajustada via `CatmullRom` ao canvas quadrado `W × W` (`192`, `384`, `512` ou `1024`), preservando a proporção com margens transparentes (ou composição sobre cor sólida). Cada pixel armazena `target_rgb`, `||T||²`, `opaque`, peso de importância (Sobel 3×3 dilatado) ou custo de spill `(1 − alpha)³`, e arrays SoA (`soa_w`, `soa_wr`, `soa_wg`, `soa_wb`, `soa_wt2`, `soa_cov`) para pontuação vetorial.
2. **Despacho por `GenerationMode` (`generator.rs`)**:
   - **`Iterative`**: constrói `CanvasState`, inicializa `ErrorPyramid` (`proposer.rs`) e o pool estruturado (`structure.rs`) com cache de pontuação invalidado por AABB, e executa o loop greedy determinístico camada a camada.
   - **`Vectorize`**: executa `vectorizer::vectorize_target`, aplica as camadas resultantes (incluindo `skew`) via `apply_layer`, opcionalmente compacta camadas redundantes (`compact_layers_with_state`) e retorna.
   - **`Hybrid`**: executa `vectorizer::vectorize_target` com reserva de orçamento para o refinamento residual (compactando camadas redundantes da base vetorial quando `compact` está ativo), aplica a base limpa no `CanvasState`, reconstrói `ErrorPyramid` + pool estruturado e executa o otimizador iterativo apenas pelas camadas restantes.
3. **Fim**: retorna `GenerationOutcome` (camadas back-to-front, RMSE não ponderado, tempo, backend CPU e estatísticas de compactação). A GUI renderiza o preview final em 768 px na thread de trabalho; a CLI grava `.3so`, `.3so.json`, `shapes.json`, `preview.png` e `target.png`.
4. **Exportação**: exportação direta offline para saves FH4/FH5/FH6 (`direct.rs`) ou `.3so` gzip-JSON para o ForzaLiveryStudio (`fls.rs`). Nenhum código toca no processo do jogo.

## Modo Iterativo — Otimizador Determinístico CPU

- **Propostas determinísticas (`proposer.rs`)**: uma pirâmide de erro 2D (`cell = 4, 8, 16, ...`) é atualizada incrementalmente em `O(área_suja)` a cada camada aplicada. Em cada escala, supressão de não-máximos seleciona hotspots em ordem total estrita `(erro desc, y asc, x asc)` com amortecimento de exploração; PCA 2D ponderada (guiada por cor e por erro bruto) gera um leque compacto e orientado de candidatos.
- **Pool estruturado com cache por AABB (`structure.rs`, `generator.rs`)**: extraído uma vez da imagem-alvo (retângulos maximais, elipses, triângulos e furos). Cada entrada guarda sua AABB em pixels e pontuação em cache; apenas candidatos cuja AABB intersecta a última camada pintada são repontuados.
- **Pontuação SIMD (`simd_score.rs`)**: `ShapeScanline` calcula em `O(1)` o intervalo horizontal `[ix0, ix1)` de cada linha para as 4 primitivas convexas. Os spans são acumulados em `f64` com AVX2 + FMA (`__m256d`, com fallback escalar) em paralelo via Rayon sobre o lote, com redução final em ordem determinística de índice.
- **Refinamento local e resgate (`generator.rs`)**: busca *Hooke-Jeeves Pattern Search* sobre posição, escala e rotação (com extrapolação de passo); caso nenhum candidato principal melhore a energia, a fase de resgate posiciona micro-formas determinísticas nos pixels de maior erro residual.
- **Compactação strip-paralela (`compact_layers_with_state`)**: calcula em paralelo por faixas horizontais de 16 linhas o dono visível (`top`) e a camada imediatamente abaixo (`second`) de cada pixel, estimando o custo exato de remoção de cada camada e podando lotes com verificação real de RMSE.

## Modo Vetorizado — Pipeline Geométrico (`vectorizer.rs`)

1. **Segmentação perceptual OKLab consciente de anti-aliasing**:
   - Converte pixels opacos para OKLab `(L, a, b)` e constrói a paleta (`K = 1..16`) exclusivamente a partir de pixels interiores de baixo gradiente (ignorando bordas AA e halos externos semi-transparentes).
   - Histograma 3D quantizado em OKLab + refinamento k-means determinístico + fusão de clusters próximos (`Δ_merge`).
   - Limpeza morfológica de franjas AA de 1–2 px, halos lamacentos e micro-ilhas; a cor final de cada região é a média dos seus pixels interiores erodidos.
2. **Árvore de contenção (Pai → Buraco → Ilha)**:
   - Componentes 4-conectados são organizados por inclusão estrita. Buracos preenchidos por filhos opacos são incorporados à máscara do pai (algoritmo do pintor: um anel com disco interno vira 2 círculos sobrepostos). Buracos transparentes reais são preservados como furos para triangulação.
3. **Contornos sub-pixel e simplificação**:
   - Extração de loops de borda com preservação de cantos retos em segmentos longos e pontos médios (Marching Squares iso-0.5) em curvas/diagonais, seguida por Douglas-Peucker fechado preservando cantos agudos (`< 145°`).
4. **Ajuste de primitivas (*Primitive Fitting*) com guarda de IoU e vazamento zero**:
   - Valida cada ajuste rasterizando contra a máscara da região (`IoU >= 0.965`, ou `>= 0.93` em regiões pequenas) e exigindo `hard_spill == 0` em transparência:
     1. Círculo / elipse (Kåsa + Gauss-Newton e momentos de 2ª ordem + refino sub-pixel);
     2. Retângulo rotacionado / alinhado (*rotating calipers* OBB + AABB + refino sub-pixel);
     3. Triângulo arbitrário exato (`RightTriangle` + `skew`);
     4. Retângulo arredondado / cápsula (3–6 camadas `Square` + `Circle`);
     5. Retângulos maximais inscritos (`<= 5` camadas em frame alinhado ou OBB, para letras como `H`, `E`, `L`, `T`, `F`);
     6. Arco aberto / `C` circular ou `C`/`U` retangular arredondado com recorte na cor do pai (verificado contra sobrescrita de irmãos e transparência).
5. **Fallback poligonal (`earcutr`) e mapeamento afim com `skew`**:
   - Polígonos irregulares ou com buracos transparentes reais são triangulados com `earcutr::earcut`.
   - Pares de triângulos adjacentes que formam paralelogramos são mesclados em 1 `Square + skew`.
   - Cada triângulo restante `(A, B, C)` é convertido via decomposição QR exata para `RightTriangle` (#104) mantendo `|skew| <= 1.0` (triângulos obtusos `> 135°` são divididos pela altura em 2 triângulos retângulos com `skew = 0.0`).
6. **Z-Order e orçamento**:
   - Travessia em pré-ordem da árvore de contenção (pais antes dos filhos; irmãos por área decrescente); relaxamento progressivo de `ε` e `min_island_area` caso exceda `shape_count`.

## `.3so` (ForzaLiveryStudio 2.0.1)

- `ProjectJsonFormat = "fls_editor_project"`, `ProjectJsonVersion = 8`.
- Serialização direta via structs tipadas com `serde_json` + compressão gzip (`flate2`), mantendo saída determinística.
- Camadas como nós `kind = "shape"` em `root.children`; `transform` inclui `skew`; `visual = {kind:"vector", shape_id}`; `color = [B, G, R, 255]`.

## GUI (`eframe`/`egui 0.38`)

- Thread de geração separada com comunicação via `mpsc` (`Progress`, `Done`) e cancelamento por `AtomicBool`.
- Painel lateral em 3 cartões (`IMAGEM`, `GERAÇÃO`, `RESULTADO E EXPORTAÇÃO`), seletor segmentado de modo (`Iterativo` · `Vetorizar` · `Híbrido`) e `Opções avançadas` recolhível.
- Preview desenhado com `egui::Painter`: fundo xadrez/sólido, textura original/reconstruída/ao vivo, cortina de sobreposição e zoom/pan.
- Configurações persistidas em `%APPDATA%\forza-vinyl-rs\settings.json`.

## Testes

- `cargo test --workspace` executa a suíte unitária de `forza-vinyl-core` (geometria 101–104 e `ShapeScanline` com `skew`, kernels AVX2 vs escalar, `ErrorPyramid`, rasterização tiled vs referência, propostas estruturadas, gerador iterativo/vetorizado/híbrido, round-trip afim de triângulos com `|skew| <= 1.0`, logos circulares `C`+`H` com zero vazamento, anel com furo transparente, determinismo, `.3so`, encoders nativos e exportação direta) e testes de integração em `crates/core/tests/generate_3so.rs`.
- Benchmark e verificação golden em `crates/core/examples/cpu_bench.rs`.
