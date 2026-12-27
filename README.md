# Forza Vinyl RS

Programa em **Rust** para transformar qualquer imagem (PNG, JPG, WebP, BMP) em um **grupo de vinis do Forza**, geometrizado com formas nativas do jogo (Square, Circle, Triangle, Right triangle) e exportado no formato **`.3so` do [ForzaLiveryStudio](https://github.com/Arstz/ForzaLiveryStudio)** — sem injetar nada na memória do jogo.

> Inspirado no [forza-painter](https://github.com/forza-painter/forza-painter) (MIT) na parte de geometrização, mas usando o método offline do ForzaLiveryStudio (FLS): o programa gera um projeto `.3so`; o FLS codifica e exporta o container para o save (PGS no FH6, WGS no FH5/FH4). Nenhum processo do jogo é aberto, lido ou modificado.

![status](https://img.shields.io/badge/status-MVP%20funcional-orange) ![licença](https://img.shields.io/badge/licen%C3%A7a-AGPL--3.0-blue)

![Interface do Forza Vinyl RS](docs/images/gui.png)

*Interface: imagem importada, controles de geometrização à esquerda e preview no canvas vazio à direita.*

## Recursos

- **Interface gráfica** (`forza-vinyl-gui`, eframe/egui 0.38) em pt-BR, tema escuro.
- **Importar imagem** por diálogo, arrastando e soltando na janela ou passando o caminho na linha de comando.
- **Geometrização** com as 4 primitivas nativas (ids 101-104), orçamento de até 3.000 formas, seed reproduzível e 3 presets (Rascunho, Equilibrado, Alta qualidade).
- **GPU via wgpu** (Vulkan/DX12): o lote de candidatos aleatórios de cada camada é pontuado em paralelo por um compute shader (1 workgroup por candidato); refinamento local no CPU; fallback automático para CPU multi-thread (`rayon`).
- **Preview no próprio app, em espaço vazio**: canvas quadrado, sem modelo de carro:
  - modos **Original**, **Reconstruído** e **Sobreposição** (cortina arrastável);
  - atualização **ao vivo** durante a geração;
  - fundo do preview: xadrez (transparente), branco, preto, cinza ou cor personalizada;
  - zoom com a roda do mouse, arrastar para mover, botão “Ajustar”.
- **Dois modos de fundo do grupo**:
  - `Transparente`: as formas só cobrem as áreas opacas do PNG (alpha ≥ 128); o resto fica transparente no vinil;
  - `Cor sólida`: a imagem é composta sobre a cor escolhida e o quadrado inteiro é pintado.
- **Exportação**:
  - `.3so` (projeto do ForzaLiveryStudio) — formato validado abrindo no FLS 2.0.1 (mostra “Shapes loaded: N” e as camadas com nomes, cores e formas corretas — veja o screenshot em [`docs/images/fls-2.0.1-validation.png`](docs/images/fls-2.0.1-validation.png));
  - `preview.png` 1024×1024 com fundo transparente;
  - `shapes.json` com todas as camadas e metadados;
  - botão **“Abrir no ForzaLiveryStudio”** (se o executável do FLS estiver configurado).
- **CLI** (`forza-vinyl-cli`) para geração em lote / scripts.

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
   - **Usar GPU (wgpu)** (se disponível; o topo mostra o adaptador, ex.: `GPU NVIDIA GeForce RTX 3060 Ti (Vulkan)`).
4. Clique em **Geometrizar**. O preview “Reconstruído” atualiza ao vivo; dá para cancelar e exportar o resultado parcial.
5. Compare com **Original** / **Sobreposição** (arraste a linha central), troque o fundo do preview e use zoom/pan à vontade.
6. Exporte o `.3so` e abra no ForzaLiveryStudio (ou use **Abrir no ForzaLiveryStudio**).

### Exportar para o jogo pelo ForzaLiveryStudio

O app **não escreve no save do jogo** (essa é a parte do FLS). O fluxo é:

1. **Salvar `.3so`** no app (ou “Abrir no ForzaLiveryStudio”).
2. No ForzaLiveryStudio 2.0.1+: abra o `.3so` e use **Export**.
   - **FH6 (Xbox app / Steam)**: container **PGS** (asset folder/container), conforme o manual do FLS.
   - **FH5 / FH4 / FM7 / FH3**: **WGS / add new container** apontando para o `containers.index` do perfil de save (o FLS faz lock, backup em `.fls-wgs-backups/` e escrita atômica).
3. **Jogo fechado** e sincronização com a nuvem concluída antes de exportar. Faça backup da pasta de save.
4. Abra o jogo: o grupo aparece nos seus vinis (ex.: `LayerGroup_0000_<timestamp>` no FH6).

Isso evita totalmente scan/injeção de memória e automação do jogo rodando — o que reduz muito o risco em relação a ferramentas como forza-painter. Ainda assim **não é risco zero**: é uma ferramenta não oficial que mexe em save/arquivos de jogo; use por sua conta e risco, prefira uso pessoal/offline e não compartilhe os assets no jogo se quiser ser conservador. Veja também o [aviso do próprio FLS](https://github.com/Arstz/ForzaLiveryStudio).

## CLI

```powershell
# Rascunho rápido com 200 formas, fundo transparente, GPU automática
.\target\release\forza-vinyl-cli.exe generate arte.png --out out\arte --name minha-arte --shapes 200 --preset draft

# Foto com 3000 formas, fundo preto sólido, preset alto
.\target\release\forza-vinyl-cli.exe generate foto.jpg --out out\foto --shapes 3000 --preset high --background "#000000" --seed 7

# Só círculos e triângulos, CPU
.\target\release\forza-vinyl-cli.exe generate logo.png --out out\logo --only circle,triangle --backend cpu

# Informações da GPU
.\target\release\forza-vinyl-cli.exe gpu-info
```

Opções de `generate`: `--out`, `--name`, `--shapes` (1–3000), `--seed`, `--preset draft|balanced|high`, `--background transparent|#rrggbb`, `--only square,circle,triangle,right-triangle`, `--backend auto|cpu|gpu`, `--preview-size` (padrão 1024).

Saídas: `<nome>.3so`, `<nome>.3so.json` (cópia legível do JSON do projeto), `<nome>.shapes.json`, `<nome>.preview.png` (transparente), `<nome>.target.png` (original ajustado ao canvas).

Para abrir uma imagem direto no app: `forza-vinyl-gui.exe caminho\para\imagem.png`.

## Validação feita

1. **Core**: 27 testes unitários + 2 de integração (`cargo test -p forza-vinyl-core --release`), incluindo comparação CPU × GPU do scoring (cobertura/spill idênticos, ganho dentro de 0,2%, cor ±1) e geração completa pelo backend GPU.
2. **`.3so` no ForzaLiveryStudio 2.0.1 oficial** (release `windows_x64.7z`, 13/12/2026): um projeto de 1500 formas gerado pelo CLI abriu no FLS com “Shapes loaded: 1500”, camadas com os quatro tipos nativos (Square, Circle, Triangle, Right triangle), cores e orientação corretas no canvas. Screenshot: [`docs/images/fls-2.0.1-validation.png`](docs/images/fls-2.0.1-validation.png).
3. **GUI**: execução real no Windows (release) importando a imagem, geometrizando 1500 formas na GPU em 2,2 s (RMSE 3,27) e exibindo o resultado no preview “Reconstruído”.

## Desempenho medido (RTX 3060 Ti, Vulkan)

| Execução | Tempo |
| --- | --- |
| Rascunho, 200 formas, imagem 512×512 (canvas 160) | ~0,2 s |
| Equilibrado, 1500 formas, imagem 512×512 (canvas 256) | ~2,2 s |
| Alto, 3000 formas, foto 512×512 (canvas 352) | ~6,2 s |

No caminho GPU, o refinamento local roda no CPU (3 rodadas × 22 mutações no preset alto); a GPU pontua um lote grande de candidatos aleatórios por camada.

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

Mais detalhes em [`docs/FORMAT.md`](docs/FORMAT.md) e [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Estrutura

```
crates/
  core/   biblioteca: imagem, primitivas, rasterizador, gerador, GPU (wgpu), .3so, export
  cli/    forza-vinyl-cli
  gui/    forza-vinyl-gui (eframe/egui)
docs/     arquitetura e formato
```

## Limitações conhecidas

- Gera **grupos de vinil** (não monta uma livery completa no carro; no jogo você aplica o grupo onde quiser).
- Formas opacas, sem máscaras/opacidade parcial; transparência do PNG é tratada como recorte (alpha ≥ 128) com penalidade para formas que invadem a área transparente.
- Exportação direta para o save (PGS/WGS) não está implementada nesta versão — quem grava no save é o ForzaLiveryStudio a partir do `.3so`.
- Resultados variam levemente entre CPU e GPU (float); a seed fixa dá resultados reproduzíveis no mesmo backend.
- Imagens muito detalhadas (anime/fotos) ficam com aspecto “geometrizado” — quanto mais formas (até 3000) e maior o preset, melhor.

## Licença e créditos

- Licença: **AGPL-3.0-only** (veja `LICENSE`), compatível com o ForzaLiveryStudio.
- [ForzaLiveryStudio](https://github.com/Arstz/ForzaLiveryStudio) (Arstz, AGPL-3.0): formato `.3so`, documentação de `C_group`/`C_livery`/`WGS`, referência de `shape_geometry.json.gz`, `ProjectJsonVersion = 8`.
- [forza-painter](https://github.com/forza-painter/forza-painter) (AE, MIT): inspiração de fluxo/fluxo de geometrização; [geometrize-lib](https://samcodes.co.uk/) (Sam Twidale, MIT) e [Primitive](https://github.com/fogleman/primitive) (Michael Fogleman, MIT) como referências do algoritmo.
- Este projeto não é afiliado à Microsoft, Playground Games, Turn 10 ou ao ForzaLiveryStudio.
