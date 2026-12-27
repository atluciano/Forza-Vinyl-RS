# Exportação direta para o jogo

O app consegue gravar o grupo de vinil **direto no save local** (offline, sem
tocar no processo do jogo), além de continuar exportando `.3so` para o
ForzaLiveryStudio como alternativa.

## Detecção automática

`forza_vinyl_core::direct::detect_installed_games()` varre (somente leitura):

- **Steam**: pasta do Steam (registro `HKCU\Software\Valve\Steam\SteamPath` ou
  caminhos padrão), `steamapps/libraryfolders.vdf`, `appmanifest_<appid>.acf`
  (FH4 `1293830`, FH5 `1551360`, FH6 `2483190`) e `userdata/<conta>/<appid>/remote`
  para achar a pasta de save com arquivos (`User_*.ProfileData`, `*.header`, etc.).
- **Xbox app / Microsoft Store**: pastas `X:\XboxGames\Forza Horizon 4/5/6`;
  salva em WGS (`%LOCALAPPDATA%\Packages\Microsoft.*\SystemAppData\wgs` e
  `X:\XboxGames\GameSave\wgs`) procurando `containers.index` em pastas
  `<xuid>_<titleid>` (FH4 `...765B6743`, FH5 `...7900C3C7`);
  FH6 em PGS (`X:\XboxGames\GameSave\pgs\*_16D460\current\ContainersRoot`).

O resultado aparece no seletor **Jogo** da seção “Exportar direto para o jogo”
(com botão “Detectar jogos novamente”). Na máquina de desenvolvimento só o
**FH5 Steam** estava instalado; os demais caminhos são melhor esforço.

## O que é gravado em cada alvo

Todos usam o mesmo codificador nativo (`native.rs`):

- **`C_group`**: `[u32 comprimento_comprimido][u32 comprimento_original][zlib]`.
  Payload geração 3: `gyvl`, u32 1, u32 0, marcador 0x03 + (0,0,1,0),
  cabeçalho de grupo raiz `0x20 count blocks 00 00 bitmap[]`, registros das
  formas (a primeira “bare” de 31 bytes `02 + payload`; as seguintes de 32
  bytes `00 02 + payload`; payload = shape id u16, rotação, x, y, scale_x,
  scale_y, skew, B, G, R, A) e fechamento `00 01`. As formas são centradas no
  centro do bounding box da arte (igual ao `centerArtwork` do FLS).
- **`header`**:
  - FH4/FH5 (Steam): versão 4/6, nome UTF-16LE, descrição vazia, data,
    `fieldBlock` com SYSTEMTIME da criação (12 bytes) + tipo 2 (grupo) no
    offset 12, creatorTag = XUID do jogador em little-endian, creatorName =
    gamertag (extraídos do próprio save: nome da pasta/`User_<hex>` e um
    `.header` local com o mesmo creatorTag), prefixo de seção 28 zeros,
    marcador `01 02`, padding de 3 zeros, `typeValue` = nº de formas, GUID de
    16 bytes aleatório, trailing `00 00 + count + 16 zeros`.
  - FH6 (`buildGroupHeader` do FLS): versão 7, marcador `01 02`, padding de 7
    zeros, `typeValue` = nº de formas, carId 0, GUID, sem trailing.
  - WGS (FH5): como acima, porém `sectionPrefix[0] = 1` e trailing vazio
    (`prepareWgsHeader`); FH4 WGS mantém o trailing nativo.
- **Miniatura**: `thumb.png` 256×256 (FH4/FH5/FH6? FH6 usa `thumb.webp`).

### FH4/FH5 Steam — arquivos soltos

`export_steam_loose` cria três arquivos novos na pasta remote do save:

```
LayerGroup_0000_<AAAAMMDDHHMMSS>.C_group
LayerGroup_0000_<AAAAMMDDHHMMSS>.header
LayerGroup_0000_<AAAAMMDDHHMMSS>.thumb.png   (FH6: .thumb.webp)
```

- Antes de gravar, **todos os arquivos atuais da pasta remote são copiados**
  para `%LOCALAPPDATA%\forza-vinyl-rs\backups\<chave-do-jogo>-<data-hora>\`
  (o backup é verificado; se falhar, a exportação é abortada).
- A escrita é atômica por arquivo (temporário + rename) e usa nome de container
  novo (nunca sobrescreve um vinil existente).
- **Validação**: o FH5 Steam foi o único alvo testado nesta máquina. A
  gravação dos arquivos foi feita no save real de FH5 Steam (com backup); a
  confirmação dentro do jogo depende de abrir o FH5 com o Steam reiniciado.
  Primeira versão exportada teve dois problemas encontrados na investigação:
  (1) header com creatorTag/creatorName zerados e sem horário de criação no
  `fieldBlock`; (2) primeiro registro do `C_group` com byte de estado extra
  (`00 02` em vez do primeiro registro “bare” `02`). Ambos foram corrigidos.
- Se o Steam estava aberto, feche-o e abra novamente antes de iniciar o jogo
  (para o Steam Cloud enxergar os arquivos novos).

### FH6 Xbox app (PGS) — pasta de container

`export_pgs_fh6` cria `LayerGroup_0000_<timestamp>/` dentro do
`ContainersRoot` do snapshot ativo (`current`), com `C_group`, `header` (v7) e
`thumb.webp`. Nenhum arquivo existente é alterado. **Não testado em jogo**
(FH6 não instalado na máquina de desenvolvimento); fallback: `.3so` + FLS.

### FH4/FH5 Microsoft Store — WGS (containers.index)

`export_wgs` porta a lógica do `wgs_save_writer.cpp` do FLS:

1. valida a pasta `<xuid>_<titleid>` e a versão 14 do `containers.index`;
2. recusa se houver conflito de nuvem não resolvido; usa lock
   `.fvr-wgs-export.lock`;
3. monta o container `<GUID-32hex>/` com blobs nomeados por GUID e o
   descritor `container.1` (8 bytes + 160 bytes por blob);
4. faz backup do índice em `%LOCALAPPDATA%\forza-vinyl-rs\backups\...` e
   insere a nova entrada mantendo a ordem por nome, com timestamp e flags
   atualizados (`FullyUploaded` limpo);
5. substitui o índice atomicamente (`MoveFileExW` com
   `REPLACE_EXISTING|WRITE_THROUGH`), com rollback da pasta em caso de erro.

**Não testado em jogo** (nenhum FH4/FH5 da MS Store nesta máquina); o formato
segue o código do FLS. Use com backup.

## Segurança

- A exportação **recusa** se qualquer `ForzaHorizon4/5/6.exe` estiver rodando
  (`tasklist`).
- Backup automático antes de qualquer escrita; nenhum container existente é
  sobrescrito (sempre um nome novo com timestamp; em caso de colisão, +1s).
- Nada de leitura/escrita de memória, injeção de DLL ou automação do jogo.
- Ainda é edição offline de save (ferramenta não oficial): use por conta e
  risco, mantenha os backups e prefira uso pessoal.

## API principal (`forza-vinyl-core::direct`)

```rust
let games = direct::detect_installed_games();
let game = games.iter().find(|g| g.key() == "fh5-steam").unwrap();
let report = direct::export_group_to_game(game, &group, "nome-do-grupo")?;
// report.container_name, report.backup_dir, report.save_dir, report.files, report.note
```

CLI: `forza-vinyl-cli generate imagem.png --export-key fh5-steam ...` gera e
exporta na mesma execução.
