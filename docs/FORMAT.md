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

## Modelo de erro do otimizador

- Canvas de trabalho `W × W` (160 / 256 / 352 conforme o preset), `px_size = 256 / W`.
- Cada pixel tem cor-alvo `T`, erro atual `err[i]`.
- Para uma forma candidata com máscara `M`:
  - cor ótima `c = média(T[i], i ∈ M ∩ opacos)`;
  - ganho = `Σ err[i]` (em `M ∩ opacos`) − `(Σ||T||² − n·||c||²)` − `spill × spill_cost`;
  - `spill` = pixels transparentes ainda não pintados dentro de `M`; `spill_cost = 3 × 255² × 3`.
- A forma escolhida é aplicada (define `err[i] = ||T[i] − c||²` nos pixels opacos; marca pintado nos transparentes) e o RMSE exibido é `sqrt(energia / (3 × nº de pixels opacos))`.
