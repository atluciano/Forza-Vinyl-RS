# Arquitetura

```
crates/
  core/                      forza-vinyl-core (lib)
    src/model.rs             ShapeKind, ShapeLayer, VinylGroup, BackgroundMode
    src/shapes.rs            geometria nativa 101-104, transformações inversa/direta, AABB
    src/target.rs            carregamento/ajuste da imagem, TargetCanvas, preview do original
    src/raster.rs            rasterizador com supersampling (preview PNG)
    src/generator.rs         otimizador ponderado, estado do canvas, scoring CPU, refinamento,
                             resgate, parada por ganho marginal, compactação (poda + replay)
    src/structure.rs         propostas estruturadas: paleta, componentes, retângulos exatos,
                             elipses, triângulos e furos derivados da imagem
    src/gpu.rs               backend wgpu (WGSL) para pontuar o lote aleatório + estruturado (buffers de pesos)
    src/fls.rs               escritor/leitor/validador de .3so
    src/export.rs            shapes.json, preview PNG
    src/native.rs            encoders nativos: C_group (geração 3), header (v4/v6/v7, WGS) e miniaturas
    src/direct.rs            detecção de jogos/saves + exportação direta (Steam, PGS, WGS)
  cli/                       forza-vinyl-cli (clap)
  gui/                       forza-vinyl-gui (eframe/egui 0.38)
```

## Fluxo

1. **Imagem → TargetCanvas** (`target.rs`): a imagem é ajustada por `CatmullRom` a um quadrado `W×W` (margens transparentes). Cada pixel é classificado como *pintável* (opaco no modo transparente, todos no modo cor sólida) e guarda `target_rgb`, `||T||²` e a flag `opaque`.
2. **Estado do canvas** (`CanvasState`): `canvas` RGB, `painted`, `err` por pixel, energia total. No modo transparente, pintar um pixel transparente custa `DEFAULT_SPILL_COST`.
3. **Por camada** (`generator.rs`):
   - amostra um lote de candidatos aleatórios: centro escolhido com peso pelo erro (prefixo de somas + busca binária), tamanho log-uniforme com escala que diminui com o progresso, aspecto variável, rotação aleatória (com “snap” a múltiplos de 90° para Squares), tipo ponderado entre as primitivas habilitadas;
   - **pontuação**: GPU (`wgpu`) ou CPU (`rayon`) — ver abaixo;
   - **refinamento local no CPU**: `refine_rounds` rodadas × `refine_trials` mutações gaussianas/log-normais ao redor do melhor candidato;
   - aplica a forma vencedora no canvas, atualiza a energia e o erro;
   - a cada ~60 ms envia `Progress` com um snapshot RGBA do canvas para o preview ao vivo (e `ctx.request_repaint()` na GUI).
4. **Fim**: `GenerationOutcome` (camadas, RMSE, tempo, backend, flags). A GUI renderiza o preview final 768 px no thread de trabalho; o CLI salva `.3so`, `shapes.json`, previews.
5. **Exportação**: `.3so` gzip-JSON → ForzaLiveryStudio → container do jogo (PGS/WGS). Nenhum código toca no processo do jogo.

## Backend GPU (wgpu 30, WGSL)

- O `GpuContext` pode ser criado sozinho (`GpuContext::new_standalone()`, usado no CLI/testes) ou compartilhar `device`/`queue` do `egui-wgpu` (a GUI usa o `RenderState` do eframe; ambos usam wgpu 30).
- Buffers: `params` (uniform), `candidates`, `targets` (`vec4`: rgb + flag opaco), `states` (`vec4`: rgb + flag pintado), `errors` (`f32`, erro ponderado), `weights` (`f32`: importância em pixels pintáveis ou custo de spill em transparentes), `results`.
- `@workgroup_size(64)`, **1 workgroup por candidato**; cada thread varre o bbox do candidato com passo 64, testa a forma via coordenadas locais (rotação+escala inversas) e acumula `Σw`, `Σw·T`, `Σw·||T||²`, `Σerr`, spill (contagem e custo) e contagem. Redução em memória de workgroup (9 arrays × 64), lane 0 calcula a cor média ponderada, o ganho e grava `ScoreResult`.
- A cada camada o lote contém candidatos aleatórios + as 48 maiores propostas estruturadas + uma janela rotativa de 48 sobre o restante do pool (`structure.rs`). O pool é calculado uma vez por geração e é determinístico.
- Depois de aplicar a forma no CPU, só a região tocada (`x0..x1`, `y0..y1`) é reenviada linha a linha para `states`/`errors` (`sync_region`).
- Qualquer erro de GPU (sem adaptador, falha de shader, mapeamento) desliga o backend GPU e o restante da geração continua no CPU; o motivo aparece em `backend_used`/`gpu_error` e na UI.
- O resultado GPU é comparado com o CPU em teste (`gpu_scores_match_cpu_scores`): cobertura/spill idênticos, ganho dentro de 0,2%, cor ±1.

## `.3so` (FLS 2.0.1)

- `ProjectJsonFormat = "fls_editor_project"`, `ProjectJsonVersion = 8`.
- O JSON é serializado com `serde_json` e comprimido em gzip (`flate2`).
- Camadas como nós `kind = "shape"` diretamente em `root.children`; `visual = {kind:"vector", shape_id}`; `color = [B, G, R, 255]`.
- Validado abrindo o arquivo no FLS 2.0.1 oficial: carregou 1500 formas com nomes, cores e geometria corretas e preview coerente.

## GUI (eframe/egui 0.38)

- Thread de geração separada; comunicação por `mpsc` (`Progress`, `Done`, `Failed`), cancelamento por `AtomicBool`.
- O device wgpu do eframe é clonado para dentro do worker (a GPU pontua os candidatos enquanto a UI continua responsiva; o preview ao vivo é atualizado com `TextureHandle::set`).
- Preview desenhado com `egui::Painter`: fundo xadrez/sólido, textura original/reconstruída, cortina de comparação, zoom/pan e rótulos.
- Configurações persistidas em `%APPDATA%\forza-vinyl-rs\settings.json`.

## Testes

- `cargo test -p forza-vinyl-core` — 46 testes: geometria das primitivas, transformações, alvo/preview (pesos de borda, spill por alpha), rasterização, gerador (CPU, determinismo, cancelamento, transparência, resgate sem parada prematura em logo/texto), `.3so` (gzip/JSON/BGRA/ordem), GPU (comparação CPU×GPU com pesos e geração GPU; pulados se não houver adaptador), encoders nativos (`C_group` geração 3 com primeiro registro bare, headers v4/v6/v7/WGS, miniaturas) e exportação direta (FH5 Steam em pasta temporária com backup, append WGS em índice sintético, recusa de save inválido).
- Testes de integração em `crates/core/tests/` gravam `.3so` em pasta temporária e validam o documento.
