# Formato dos arquivos gerados

## Coordenadas

| Conceito | Valor |
| --- | --- |
| Canvas do grupo | `[-128, 128] × [-128, 128]` unidades de mundo |
| Origem | centro do canvas |
| Eixo Y | para cima |
| Rotação | graus, anti-horária |
| Ordem da transformação | `T · R · Shear · S` (igual ao FLS) |
| Tamanho nativo das formas | 128 × 128 (coordenadas locais em `[-64, 64]`) |
| Escala | `scale = tamanho_desejado_em_mundo / 128` |
| Ordem das camadas | de baixo (primeira) para cima (última) |

### Primitivas (ids nativos do Forza)

| id | Nome | Região local canônica |
| --- | --- | --- |
| 101 | Square | `-64 ≤ x ≤ 64`, `-64 ≤ y ≤ 64` |
| 102 | Circle | `x² + y² ≤ 64²` |
| 103 | Triangle | `y ≥ -55.430412`, `y ≤ 55.43039`, `|x| ≤ (55.43039 − y) × 0.5773503` |
| 104 | Right triangle | `x ≥ -64`, `y ≤ 64`, `x + y ≤ 0` |

Valores extraídos de `assets/vector/shape_geometry.json.gz` do ForzaLiveryStudio 2.0.1 (`A_01`..`A_04`).

## `.3so` (projeto ForzaLiveryStudio)

Arquivo **gzip** contendo JSON (schema `projectToJson` do FLS 2.0.1):

```json
{
  "format": "fls_editor_project",
  "version": 8,
  "name": "minha-arte",
  "source_folder": "",
  "is_livery": false,
  "horizontal_guidelines": [],
  "vertical_guidelines": [],
  "source_dec_prefix": "",
  "source_header": "",
  "root": {
    "children": [
      {
        "kind": "shape",
        "id": "fvr_shape_00000",
        "name": "Square",
        "transform": {
          "x": 0.0, "y": 0.0,
          "scale_x": 2.0, "scale_y": 2.0,
          "rotation": 0.0, "skew": 0.0
        },
        "opacity": 1.0,
        "visible": true,
        "locked": false,
        "mask": false,
        "color": [30, 20, 10, 255],
        "visual": { "kind": "vector", "shape_id": 101 }
      }
    ]
  },
  "color_swatches": []
}
```

- `color` é **BGRA**: `[azul, verde, vermelho, 255]` (é assim que o FLS lê `shape.color` em `shapePreviewColor`).
- `root.children` é pintado na ordem do array (primeiro = fundo).
- Campos opcionais no carregamento (`debug`, metadados de header etc.) foram omitidos; o FLS preenche os padrões. O arquivo gerado foi aberto no ForzaLiveryStudio 2.0.1 (release oficial) e carregado como “Shapes loaded: N”.

## `shapes.json`

Documento auxiliar para ferramentas/inspeção:

```json
{
  "generator": "forza-vinyl-rs 0.1.0",
  "name": "minha-arte",
  "layer_count": 2,
  "source": "arte.png",
  "preset": "balanced",
  "seed": 42,
  "shape_count_requested": 1500,
  "elapsed_ms": 2200,
  "rmse": 3.27,
  "backend": "GPU (wgpu): NVIDIA GeForce RTX 3060 Ti",
  "canvas": {
    "world": 256.0,
    "half_extent": 128.0,
    "origin": "center",
    "y_axis": "up",
    "native_shape_size": 128.0,
    "rotation": "degrees_ccw",
    "transform_order": "translate * rotate * shear * scale",
    "layer_order": "back_to_front"
  },
  "layers": [
    {
      "index": 0,
      "shape": "Circle",
      "shape_id": 102,
      "x": -12.5, "y": 33.25,
      "scale_x": 0.5, "scale_y": 0.75,
      "rotation_deg": 45.0, "skew": 0.0,
      "color_rgb": [255, 128, 0],
      "color_hex": "#ff8000"
    }
  ]
}
```

## Preview e `target`

- `preview.png`: RGBA 1024×1024, fundo transparente, anti-aliasing por supersampling (2×).
- `target.png`: imagem original ajustada ao canvas quadrado (mantendo proporção), com alpha preservado no modo transparente ou composta na cor sólida escolhida.
- `.3so.json`: cópia descompactada do JSON do `.3so` (debug).

## Modelo de erro do otimizador (ponderado)

- Canvas de trabalho `W × W` (192 / 384 / 512 conforme o preset), `px_size = 256 / W`.
- Cada pixel tem cor-alvo `T`, peso `w` e erro ponderado atual `err[i]`:
  - pixel pintável: `w[i] = 1 + edge_emphasis × edge[i]`, onde `edge[i]` é a magnitude de Sobel da luminância normalizada (0–1, saturada em ~90 unidades de luma, dilatada 1 px);
  - pixel transparente (fundo transparente): `w[i] = spill_cost × (1 − alpha)³`, com `spill_cost = 3 × 255² × 3`.
- Para uma forma candidata com máscara `M` sobre os pixels pintáveis `P` e os transparentes ainda não pintados `S`:
  - cor ótima `c = Σ w·T / Σ w` (em `P`);
  - `after = Σ w·||T||² − ||Σ w·T||² / Σ w`;
  - ganho = `Σ err[i]` (em `P`) − `after` − `Σ w[i]` (em `S`).
- `err[i]` (pintável) = `w[i]·||T[i] − canvas[i]||²`; ao pintar um pixel transparente, `err[i] = w[i]`.
- RMSE exibido = `sqrt(Σ ||T − canvas||² / (3 × nº de pixels pintáveis))` (não ponderado, só nos pintáveis).
- O lote aleatório de cada camada é pontuado pela GPU (mesmas fórmulas em `f32`, buffers `targets`, `states`, `errors`, `weights`); refinamento local e resgate usam a versão CPU em `f64`.
- Se nenhum candidato do lote principal melhora, o **resgate** tenta lotes de candidatos cada vez menores (`r_cap` 22 → 1,8 unidades de mundo) nos pixels de maior erro e, por fim, micro-formas determinísticas; só para quando nada melhora de fato.

## Arquivos nativos (`C_group`, `header`, miniatura)

Usados na exportação direta; detalhes em [`DIRECT_EXPORT.md`](DIRECT_EXPORT.md).

- `C_group`: `[u32 comp_len][u32 uncomp_len][zlib]`; payload geração 3 (`gyvl` v1, marcador 0x03 + 0,0,1,0; cabeçalho raiz `0x20 count blocks 00 00 bitmap`; primeira forma “bare” `02 + payload` (31 bytes), demais `00 02 + payload` (32 bytes); fechamento `00 01`). Formas relativas ao centro do bounding box da arte.
- `header`: FH4 v4 / FH5 v6 / FH6 v7; strings UTF-16LE; `fieldBlock[12] = 2` (grupo) e, nos headers nativos (Steam) e WGS, SYSTEMTIME de criação em `fieldBlock[0..12]`; creatorTag/creatorName do perfil local (Steam) ou do perfil WGS; marcador `01 02`; padding 3 (v4/v6) ou 7 (v7); `typeValue` = nº de formas; GUID 16 bytes; trailing `00 00 + count + 16 zeros` (FH4/FH5 nativo), vazio (FH5 WGS e FH6 v7).
- Miniaturas: `thumb.png` 256×256 (FH4/FH5) ou `thumb.webp` 256×256 (FH6).

## Exportação direta (resumo)

| Alvo | Onde grava | Formato |
| --- | --- | --- |
| FH4 Steam | `Steam/userdata/<acc>/1293830/remote/<xuid>/` | `<LayerGroup>.C_group`, `.header`, `.thumb.png` |
| FH5 Steam | `Steam/userdata/<acc>/1551360/remote/<xuid>/` | `<LayerGroup>.C_group`, `.header`, `.thumb.png` |
| FH6 Steam | `Steam/userdata/<acc>/2483190/remote/<xuid>/` | `<LayerGroup>.C_group`, `.header`, `.thumb.webp` |
| FH6 Xbox (PGS) | `.../GameSave/pgs/u_*_16D460/current/ContainersRoot/<LayerGroup>/` | `C_group`, `header`, `thumb.webp` |
| FH4/FH5 Xbox (WGS) | perfil `containers.index` + pasta `<GUID>/` | blobs `C_group`, `header`, `thumb.png` + `container.1` |
