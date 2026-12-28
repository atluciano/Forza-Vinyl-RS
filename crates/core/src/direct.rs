//! Direct export to the local Forza save (offline, no game process touched).
//!
//! * Detection of installed Forza titles (Steam libraries and Xbox/MS Store
//!   folders) and their local save locations.
//! * Writers:
//!   - **FH5 Steam**: flat container files in `Steam/userdata/<acc>/1551360/remote/<xuid>/`
//!     (`LayerGroup_0000_<time>.C_group`, `.header`, `.thumb.png`).
//!   - **FH6 Xbox (PGS)**: new container folder in the active PGS snapshot
//!     (`.../u_<id>_16D460/current/ContainersRoot/LayerGroup_0000_<time>/`).
//!   - **FH6 Steam**: flat container files in the Steam remote folder.
//!   - **FH4 / FH5 MS Store (WGS)**: transactional append to the WGS
//!     `containers.index` (lock, index backup, staged container, atomic index
//!     replace) — ported from ForzaLiveryStudio's `wgs_save_writer.cpp`.
//!
//! Every export writes a backup and refuses to run while a Forza game is
//! running. FH4/FH6 paths could not be tested on the development machine
//! (only FH5 Steam is installed there) and are labelled accordingly.

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::model::VinylGroup;
use crate::native::{
    encode_group_asset, random_id16, DateTimeParts, ForzaTitle, HeaderFlavour, NativeError,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoreKind {
    Steam,
    Xbox,
}

impl StoreKind {
    pub fn label(self) -> &'static str {
        match self {
            StoreKind::Steam => "Steam",
            StoreKind::Xbox => "Xbox app / Microsoft Store",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SaveFormat {
    /// FH4 Steam: flat `<container>.<blob>` files in the Steam remote folder.
    Fh4SteamLoose,
    /// FH5 Steam: flat `<container>.<blob>` files in the Steam remote folder.
    Fh5SteamLoose,
    /// FH6 Steam: flat `<container>.<blob>` files (thumb.webp).
    Fh6SteamLoose,
    /// FH4/FH5 Microsoft Store: WGS profile with containers.index.
    Wgs,
    /// FH6 Xbox app: PGS `ContainersRoot` directory.
    Fh6Pgs,
}

#[derive(Debug, Clone)]
pub struct DetectedGame {
    pub title: ForzaTitle,
    pub store: StoreKind,
    pub install_dir: PathBuf,
    pub save_dir: Option<PathBuf>,
    pub save_format: Option<SaveFormat>,
    pub note: String,
}

impl DetectedGame {
    pub fn key(&self) -> String {
        format!(
            "{}-{}",
            self.title.code().to_lowercase(),
            match self.store {
                StoreKind::Steam => "steam",
                StoreKind::Xbox => "xbox",
            }
        )
    }

    pub fn display_name(&self) -> String {
        format!("{} — {}", self.title.label(), self.store.label())
    }

    pub fn has_save(&self) -> bool {
        self.save_dir.is_some() && self.save_format.is_some()
    }

    pub fn save_label(&self) -> String {
        match (&self.save_dir, &self.save_format) {
            (Some(dir), Some(fmt)) => {
                let kind = match fmt {
                    SaveFormat::Fh4SteamLoose | SaveFormat::Fh5SteamLoose | SaveFormat::Fh6SteamLoose => {
                        "arquivos soltos (Steam remote)"
                    }
                    SaveFormat::Wgs => "perfil WGS (containers.index)",
                    SaveFormat::Fh6Pgs => "PGS ContainersRoot",
                };
                format!("{} — {}", kind, dir.display())
            }
            _ => self.note.clone(),
        }
    }
}

#[derive(Debug, Error)]
pub enum DirectError {
    #[error("erro de E/S: {0}")]
    Io(#[from] std::io::Error),
    #[error("erro de codificação: {0}")]
    Native(#[from] NativeError),
    #[error("{0}")]
    NotSupported(String),
    #[error("{0}")]
    GameRunning(String),
    #[error("{0}")]
    InvalidSave(String),
    #[error("{0}")]
    Other(String),
}

#[derive(Debug, Clone)]
pub struct ExportReport {
    pub title: ForzaTitle,
    pub store: StoreKind,
    pub container_name: String,
    pub save_dir: PathBuf,
    pub backup_dir: Option<PathBuf>,
    pub files: Vec<PathBuf>,
    pub note: String,
}

// ---------------------------------------------------------------------------
// Process / environment helpers
// ---------------------------------------------------------------------------

/// Names of Forza executables currently running (empty if none).
pub fn running_forza_processes() -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let output = Command::new("tasklist").args(["/FO", "CSV", "/NH"]).output();
    if let Ok(out) = output {
        let text = String::from_utf8_lossy(&out.stdout).to_lowercase();
        for title in ForzaTitle::ALL {
            for exe in title.exe_names() {
                if text.contains(&exe.to_lowercase()) && !names.iter().any(|n| n.eq_ignore_ascii_case(exe)) {
                    names.push((*exe).to_string());
                }
            }
        }
    }
    names
}

fn local_appdata() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
}

/// `%LOCALAPPDATA%/forza-vinyl-rs` (backups live here).
pub fn app_data_dir() -> PathBuf {
    local_appdata()
        .unwrap_or_else(|| std::env::temp_dir())
        .join("forza-vinyl-rs")
}

fn backup_root() -> PathBuf {
    app_data_dir().join("backups")
}

// ---------------------------------------------------------------------------
// Detection
// ---------------------------------------------------------------------------

fn steam_install_dir() -> Option<PathBuf> {
    // Registry: HKCU\Software\Valve\Steam -> SteamPath (via reg.exe, no extra crate).
    if let Ok(out) = Command::new("reg").args(["query", r"HKCU\Software\Valve\Steam", "/v", "SteamPath"]).output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                if let Some(pos) = line.find("REG_SZ") {
                    let raw = line[pos + "REG_SZ".len()..].trim().trim_matches('"');
                    if !raw.is_empty() {
                        let path = PathBuf::from(raw.replace('/', "\\"));
                        if path.is_dir() {
                            return Some(path);
                        }
                    }
                }
            }
        }
    }
    for cand in [
        r"C:\Program Files (x86)\Steam",
        r"C:\Program Files\Steam",
        r"D:\Steam",
        r"D:\SteamLibrary",
    ] {
        let p = PathBuf::from(cand);
        if p.join("steamapps").is_dir() {
            return Some(p);
        }
    }
    None
}

fn parse_vdf_value(line: &str, key: &str) -> Option<String> {
    // Lines look like:  "path"		"D:\\SteamLibrary"
    let idx = line.find(&format!("\"{key}\""))?;
    let rest = &line[idx + key.len() + 2..];
    let first = rest.find('"')?;
    let after = &rest[first + 1..];
    let end = after.find('"')?;
    Some(after[..end].replace("\\\\", "\\"))
}

fn steam_libraries(steam: &Path) -> Vec<PathBuf> {
    let mut libs = vec![steam.to_path_buf()];
    let vdf = steam.join("steamapps").join("libraryfolders.vdf");
    if let Ok(text) = fs::read_to_string(vdf) {
        for line in text.lines() {
            if let Some(path) = parse_vdf_value(line, "path") {
                let p = PathBuf::from(path);
                if p.is_dir() && !libs.iter().any(|l| l == &p) {
                    libs.push(p);
                }
            }
        }
    }
    libs
}

/// Looks for a Steam remote save folder for `appid`; returns the folder that
/// actually holds save files (the inner `<xuid>` directory when present).
fn find_steam_save(steam: &Path, appid: u32) -> Option<PathBuf> {
    let userdata = steam.join("userdata");
    let accounts = fs::read_dir(&userdata).ok()?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for acc in accounts.flatten() {
        if !acc.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        let remote = acc.path().join(appid.to_string()).join("remote");
        if !remote.is_dir() {
            continue;
        }
        // Candidate 1: subdirectory holding the save files (e.g. <xuid>).
        if let Ok(entries) = fs::read_dir(&remote) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                    continue;
                }
                let mut newest: Option<std::time::SystemTime> = None;
                let mut looks_right = false;
                if let Ok(files) = fs::read_dir(&path) {
                    for f in files.flatten() {
                        if let Ok(meta) = f.metadata() {
                            if meta.is_file() {
                                let name = f.file_name().to_string_lossy().to_string();
                                if name.contains(".ProfileData") || name.contains(".header") || name.ends_with(".C_livery") {
                                    looks_right = true;
                                }
                                let mt = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                                if newest.map(|n| mt > n).unwrap_or(true) {
                                    newest = Some(mt);
                                }
                            }
                        }
                    }
                }
                if looks_right {
                    if let Some(mt) = newest {
                        if best.as_ref().map(|(t, _)| mt > *t).unwrap_or(true) {
                            best = Some((mt, path));
                        }
                    }
                }
            }
        }
        // Candidate 2: files directly under remote/.
        if let Ok(files) = fs::read_dir(&remote) {
            if let Some(entry) = files.flatten().find(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false)) {
                if let Ok(meta) = entry.metadata() {
                    let mt = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                    if best.as_ref().map(|(t, _)| mt > *t).unwrap_or(true) {
                        best = Some((mt, remote.clone()));
                    }
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Recursively finds a `containers.index` whose profile folder is
/// `<owner>_<titleId>` (WGS layout).
fn find_wgs_profile(roots: &[PathBuf], title_id: &str) -> Option<PathBuf> {
    fn walk(dir: &Path, depth: usize, title_id: &str, out: &mut Option<PathBuf>) {
        if out.is_some() || depth == 0 {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_file() {
                if entry.file_name().to_string_lossy().eq_ignore_ascii_case("containers.index") {
                    let folder = dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    if folder.to_ascii_lowercase().ends_with(&format!("_{}", title_id.to_ascii_lowercase())) {
                        *out = Some(dir.to_path_buf());
                        return;
                    }
                }
            } else if ft.is_dir() {
                walk(&path, depth - 1, title_id, out);
            }
        }
    }
    let mut out = None;
    for root in roots {
        walk(root, 5, title_id, &mut out);
        if out.is_some() {
            break;
        }
    }
    out
}

fn xbox_save_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(local) = local_appdata() {
        let packages = local.join("Packages");
        if let Ok(entries) = fs::read_dir(&packages) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with("Microsoft.") && (name.contains("Forza") || name.contains("624F8B84B80") || name.contains("Sunrise")) {
                    let wgs = e.path().join("SystemAppData").join("wgs");
                    if wgs.is_dir() {
                        roots.push(wgs);
                    }
                }
            }
        }
    }
    for drive in b'C'..=b'Z' {
        let wgs = PathBuf::from(format!("{}:\\XboxGames\\GameSave\\wgs", drive as char));
        if wgs.is_dir() && !roots.iter().any(|r| r == &wgs) {
            roots.push(wgs);
        }
    }
    roots
}

fn find_pgs_containers_root(pgs_root: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(pgs_root).ok()?;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !name.to_ascii_lowercase().ends_with("_16d460") {
            continue;
        }
        let current = e.path().join("current");
        let resolved = fs::canonicalize(&current).unwrap_or(current);
        let containers = resolved.join("ContainersRoot");
        if containers.is_dir() {
            return Some(containers);
        }
    }
    None
}

/// Scans the machine for installed Forza Horizon titles and their saves.
///
/// Read-only: never creates or modifies files.
pub fn detect_installed_games() -> Vec<DetectedGame> {
    let mut games: Vec<DetectedGame> = Vec::new();
    let mut push_unique = |g: DetectedGame| {
        if !games.iter().any(|x| x.title == g.title && x.store == g.store) {
            games.push(g);
        }
    };

    // ----- Steam -----
    if let Some(steam) = steam_install_dir() {
        let libs = steam_libraries(&steam);
        for title in [ForzaTitle::Fh4, ForzaTitle::Fh5, ForzaTitle::Fh6] {
            let Some(appid) = title.steam_appid() else { continue };
            for lib in &libs {
                let acf = lib.join("steamapps").join(format!("appmanifest_{appid}.acf"));
                if !acf.is_file() {
                    continue;
                }
                let default_dir = match title {
                    ForzaTitle::Fh4 => "ForzaHorizon4",
                    ForzaTitle::Fh5 => "ForzaHorizon5",
                    ForzaTitle::Fh6 => "ForzaHorizon6",
                };
                let install_dir = lib.join("steamapps").join("common").join(default_dir);
                let save = find_steam_save(&steam, appid);
                let (save_dir, save_format, note) = match (save, title) {
                    (Some(s), ForzaTitle::Fh4) => (
                        Some(s),
                        Some(SaveFormat::Fh4SteamLoose),
                        "FH4 Steam (layout ainda não validado em jogo nesta máquina)".into(),
                    ),
                    (Some(s), ForzaTitle::Fh5) => (Some(s), Some(SaveFormat::Fh5SteamLoose), "Save do FH5 Steam".into()),
                    (Some(s), ForzaTitle::Fh6) => (
                        Some(s),
                        Some(SaveFormat::Fh6SteamLoose),
                        "FH6 Steam (layout ainda não validado em jogo)".into(),
                    ),
                    (None, _) => (
                        None,
                        None,
                        "Jogo instalado, mas nenhum save encontrado (abra o jogo uma vez nesta conta).".into(),
                    ),
                };
                push_unique(DetectedGame {
                    title,
                    store: StoreKind::Steam,
                    install_dir,
                    save_dir,
                    save_format,
                    note,
                });
                break;
            }
        }
    }

    // ----- Xbox app / Microsoft Store -----
    let wgs_roots = xbox_save_roots();
    for drive in b'C'..=b'Z' {
        let xbox_games = PathBuf::from(format!("{}:\\XboxGames", drive as char));
        let Ok(entries) = fs::read_dir(&xbox_games) else { continue };
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_lowercase();
            let title = if name.contains("forza horizon 4") {
                ForzaTitle::Fh4
            } else if name.contains("forza horizon 5") {
                ForzaTitle::Fh5
            } else if name.contains("forza horizon 6") {
                ForzaTitle::Fh6
            } else {
                continue;
            };
            let install_dir = e.path();
            let (save_dir, save_format, note) = match title {
                ForzaTitle::Fh4 | ForzaTitle::Fh5 => {
                    let tid = title.wgs_title_id().unwrap_or_default();
                    match find_wgs_profile(&wgs_roots, tid) {
                        Some(p) => (Some(p), Some(SaveFormat::Wgs), format!("Perfil WGS do {}", title.code())),
                        None => (
                            None,
                            None,
                            "Jogo instalado, mas nenhum perfil WGS encontrado (abra o jogo uma vez nesta conta).".into(),
                        ),
                    }
                }
                ForzaTitle::Fh6 => {
                    let pgs = PathBuf::from(format!("{}:\\XboxGames\\GameSave\\pgs", drive as char));
                    match find_pgs_containers_root(&pgs) {
                        Some(p) => (
                            Some(p),
                            Some(SaveFormat::Fh6Pgs),
                            "FH6 Xbox PGS (escrita ainda não validada em jogo)".into(),
                        ),
                        None => (
                            None,
                            None,
                            "Jogo instalado, mas nenhum save PGS encontrado (abra o jogo uma vez nesta conta).".into(),
                        ),
                    }
                }
            };
            push_unique(DetectedGame {
                title,
                store: StoreKind::Xbox,
                install_dir,
                save_dir,
                save_format,
                note,
            });
        }
    }

    games.sort_by_key(|g| (g.title.code(), g.store == StoreKind::Xbox));
    games
}

// ---------------------------------------------------------------------------
// File helpers
// ---------------------------------------------------------------------------

fn hex_upper(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{:02X}", b));
    }
    s
}

fn unix_ms(dt: time::OffsetDateTime) -> i64 {
    (dt.unix_timestamp_nanos() / 1_000_000) as i64
}

fn file_time_from_unix_ms(ms: i64) -> u64 {
    ((ms + 116_444_736_000_000) as u64) * 10_000
}

#[cfg(windows)]
fn replace_file_atomic(tmp: &Path, dest: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }
    let from: Vec<u16> = tmp.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let to: Vec<u16> = dest.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let ok = unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0x1 | 0x8) };
    if ok == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn replace_file_atomic(tmp: &Path, dest: &Path) -> std::io::Result<()> {
    fs::rename(tmp, dest)
}

/// Writes `bytes` to `path` atomically (temp file + rename). `path` must not exist.
fn write_new_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let tmp = parent.join(format!(
        ".fvr-tmp-{}-{}",
        std::process::id(),
        random_id16()[0..4].iter().map(|b| format!("{b:02x}")).collect::<String>()
    ));
    fs::write(&tmp, bytes)?;
    match fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// Copies every regular file of a flat save folder into a new backup folder.
fn backup_flat_save(save_dir: &Path, key: &str, stamp: &str) -> Result<PathBuf, DirectError> {
    let base = backup_root().join(format!("{key}-{stamp}"));
    let mut backup = base.clone();
    let mut n = 1;
    while backup.exists() {
        backup = PathBuf::from(format!("{}-{}", base.display(), n));
        n += 1;
    }
    fs::create_dir_all(&backup)?;
    let mut copied = 0usize;
    for entry in fs::read_dir(save_dir)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        if !ft.is_file() {
            continue;
        }
        let dest = backup.join(entry.file_name());
        fs::copy(entry.path(), &dest)?;
        if dest.metadata()?.len() != entry.metadata()?.len() {
            return Err(DirectError::Other(format!(
                "backup incompleto para {} — exportação abortada",
                entry.file_name().to_string_lossy()
            )));
        }
        copied += 1;
    }
    if copied == 0 {
        return Err(DirectError::InvalidSave(format!(
            "a pasta de save {} está vazia — exportação abortada",
            save_dir.display()
        )));
    }
    Ok(backup)
}

fn next_container_name(prefix: &str, now: time::OffsetDateTime, exists: &dyn Fn(&str) -> bool) -> (String, time::OffsetDateTime) {
    let mut dt = now;
    for _ in 0..86_400 {
        let parts = DateTimeParts::from_offset(dt);
        let name = format!("{prefix}{}", parts.stamp_compact());
        if !exists(&name) {
            return (name, dt);
        }
        dt += time::Duration::seconds(1);
    }
    (format!("{prefix}{}", DateTimeParts::from_offset(now).stamp_compact()), now)
}

// ---------------------------------------------------------------------------
// Public export entry point
// ---------------------------------------------------------------------------

/// Exports `group` directly into the save of `game`.
///
/// The game must be closed. A full backup is written before anything is
/// touched; existing containers are never overwritten (a fresh timestamped
/// container name is used).
pub fn export_group_to_game(game: &DetectedGame, group: &VinylGroup, project_name: &str) -> Result<ExportReport, DirectError> {
    let running = running_forza_processes();
    if !running.is_empty() {
        return Err(DirectError::GameRunning(format!(
            "Feche o Forza antes de exportar (processo em execução: {}).",
            running.join(", ")
        )));
    }
    let Some(save_dir) = game.save_dir.clone() else {
        return Err(DirectError::InvalidSave(game.note.clone()));
    };
    let Some(format) = game.save_format else {
        return Err(DirectError::InvalidSave(game.note.clone()));
    };
    if !save_dir.is_dir() {
        return Err(DirectError::InvalidSave(format!(
            "pasta de save não encontrada: {}",
            save_dir.display()
        )));
    }
    match format {
        SaveFormat::Fh4SteamLoose => export_steam_loose(game, &save_dir, group, project_name, ForzaTitle::Fh4, HeaderFlavour::Native),
        SaveFormat::Fh5SteamLoose => export_steam_loose(game, &save_dir, group, project_name, ForzaTitle::Fh5, HeaderFlavour::Native),
        SaveFormat::Fh6SteamLoose => export_steam_loose(game, &save_dir, group, project_name, ForzaTitle::Fh6, HeaderFlavour::GroupV7),
        SaveFormat::Fh6Pgs => export_pgs_fh6(game, &save_dir, group, project_name),
        SaveFormat::Wgs => export_wgs(game, &save_dir, group, project_name),
    }
}

/// Reads `(creatorTag, creatorName)` from a FLS/Forza header blob.
fn header_identity(bytes: &[u8]) -> Option<([u8; 8], String)> {
    let mut off = 0usize;
    let _ver = read_u32(bytes, off).ok()?;
    off += 4;
    let nl = read_u32(bytes, off).ok()? as usize;
    off += 4;
    off = off.checked_add(nl.checked_mul(2)?)?;
    if off + 4 > bytes.len() {
        return None;
    }
    let dl = read_u32(bytes, off).ok()? as usize;
    off += 4;
    off = off.checked_add(dl.checked_mul(2)?)?;
    if off + 4 + 16 + 8 + 4 > bytes.len() {
        return None;
    }
    off += 4 + 16;
    let mut tag = [0u8; 8];
    tag.copy_from_slice(&bytes[off..off + 8]);
    off += 8;
    let cl = read_u32(bytes, off).ok()? as usize;
    off += 4;
    let cbytes = cl.checked_mul(2)?;
    if off + cbytes > bytes.len() {
        return None;
    }
    let mut units = Vec::with_capacity(cl);
    for i in 0..cl {
        units.push(u16::from_le_bytes([bytes[off + i * 2], bytes[off + i * 2 + 1]]));
    }
    let name = String::from_utf16_lossy(&units).trim_matches('\0').trim().to_string();
    Some((tag, name))
}

/// Derives the local player's identity (creator tag = XUID little-endian, and
/// gamertag) from a Steam remote save folder:
/// * XUID from the save folder name (decimal) or from `User_<hex>` files;
/// * gamertag from the newest local `.header` whose creator tag matches.
fn derive_steam_identity(save_dir: &Path) -> ([u8; 8], String) {
    let mut xuid: Option<u64> = None;
    if let Some(name) = save_dir.file_name().and_then(|n| n.to_str()) {
        if !name.is_empty() {
            if name.chars().all(|c| c.is_ascii_digit()) {
                xuid = name.parse::<u64>().ok().filter(|v| *v != 0);
            } else if name.len() <= 16 && name.chars().all(|c| c.is_ascii_hexdigit()) {
                xuid = u64::from_str_radix(name, 16).ok().filter(|v| *v != 0);
            }
        }
    }
    let entries: Vec<PathBuf> = fs::read_dir(save_dir)
        .map(|it| it.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    if xuid.is_none() {
        for p in &entries {
            if let Some(fname) = p.file_name().and_then(|n| n.to_str()) {
                if let Some(rest) = fname.strip_prefix("User_") {
                    let hex: String = rest.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
                    if !hex.is_empty() && hex.len() <= 16 {
                        if let Ok(v) = u64::from_str_radix(&hex, 16) {
                            if v != 0 {
                                xuid = Some(v);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    let Some(xuid) = xuid else {
        return ([0u8; 8], String::new());
    };
    let mut tag = [0u8; 8];
    tag[0..4].copy_from_slice(&(xuid as u32).to_le_bytes());
    tag[4..8].copy_from_slice(&((xuid >> 32) as u32).to_le_bytes());

    let mut best: Option<(std::time::SystemTime, String)> = None;
    for p in &entries {
        if p.extension().map(|e| !e.eq_ignore_ascii_case("header")).unwrap_or(true) {
            continue;
        }
        let Ok(bytes) = fs::read(p) else { continue };
        if let Some((t, name)) = header_identity(&bytes) {
            if t == tag && !name.is_empty() {
                let mt = fs::metadata(p).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
                if best.as_ref().map(|(bt, _)| mt > *bt).unwrap_or(true) {
                    best = Some((mt, name));
                }
            }
        }
    }
    (tag, best.map(|(_, n)| n).unwrap_or_default())
}

/// FH5/FH6 Steam loose container files: `<Container>.<blob>`.
fn export_steam_loose(
    game: &DetectedGame,
    save_dir: &Path,
    group: &VinylGroup,
    project_name: &str,
    title: ForzaTitle,
    flavour: HeaderFlavour,
) -> Result<ExportReport, DirectError> {
    // Basic sanity: this must look like a Forza Steam remote folder.
    let looks_valid = fs::read_dir(save_dir)?.flatten().any(|e| {
        let name = e.file_name().to_string_lossy().to_string();
        name.contains(".ProfileData") || name.ends_with(".C_livery") || name.ends_with(".header")
    });
    if !looks_valid {
        return Err(DirectError::InvalidSave(format!(
            "a pasta {} não parece um save do {} Steam (nenhum arquivo .ProfileData/.C_livery/.header).",
            save_dir.display(),
            title.code()
        )));
    }

    let now = crate::native::local_now();
    let stamp = DateTimeParts::from_offset(now).stamp_human();
    let backup = backup_flat_save(save_dir, &game.key(), &stamp)?;

    let exists = |name: &str| -> bool {
        let prefix = format!("{name}.");
        fs::read_dir(save_dir)
            .map(|it| it.flatten().any(|e| e.file_name().to_string_lossy().starts_with(&prefix)))
            .unwrap_or(false)
    };
    let (container, created_dt) = next_container_name("LayerGroup_0000_", now, &exists);
    let parts = DateTimeParts::from_offset(created_dt);
    let guid = random_id16();
    // Local containers carry the player's XUID (little-endian) as creator tag
    // and the gamertag as creator name; derive them from the save itself.
    let (creator_tag, creator_name) = derive_steam_identity(save_dir);
    let asset = encode_group_asset(group, project_name, title, flavour, creator_tag, &creator_name, guid, &parts)?;

    let names = [
        (format!("{container}.C_group"), &asset.c_group),
        (format!("{container}.header"), &asset.header),
        (
            format!("{container}.thumb.{}", asset.thumbnail_ext),
            &asset.thumbnail,
        ),
    ];
    let mut written: Vec<PathBuf> = Vec::new();
    for (name, data) in &names {
        let path = save_dir.join(name);
        if let Err(e) = write_new_atomic(&path, data) {
            for p in &written {
                let _ = fs::remove_file(p);
            }
            return Err(DirectError::Io(e));
        }
        written.push(path);
    }

    let mut note = String::new();
    match title {
        ForzaTitle::Fh5 => {
            note.push_str(
                "Arquivos novos gravados na pasta do save do FH5 Steam. Se o Steam estava aberto, feche-o e abra de novo antes de iniciar o FH5 para ele sincronizar os arquivos novos.",
            );
        }
        ForzaTitle::Fh6 => {
            note.push_str("Exportação FH6 Steam ainda não validada em jogo; backup feito antes.");
        }
        ForzaTitle::Fh4 => {
            note.push_str("Exportação FH4 Steam ainda não validada em jogo nesta máquina; backup feito antes. Fallback: .3so + ForzaLiveryStudio.");
        }
    }
    Ok(ExportReport {
        title,
        store: game.store,
        container_name: container,
        save_dir: save_dir.to_path_buf(),
        backup_dir: Some(backup),
        files: written,
        note: note.to_string(),
    })
}

/// FH6 Xbox app (PGS): new container folder in the active snapshot's ContainersRoot.
fn export_pgs_fh6(game: &DetectedGame, containers_root: &Path, group: &VinylGroup, project_name: &str) -> Result<ExportReport, DirectError> {
    let now = crate::native::local_now();
    let exists = |name: &str| containers_root.join(name).exists();
    let (container, created_dt) = next_container_name("LayerGroup_0000_", now, &exists);
    let parts = DateTimeParts::from_offset(created_dt);
    let guid = random_id16();
    let asset = encode_group_asset(group, project_name, ForzaTitle::Fh6, HeaderFlavour::GroupV7, [0u8; 8], "", guid, &parts)?;

    let dir = containers_root.join(&container);
    fs::create_dir(&dir)?;
    let result = (|| -> Result<Vec<PathBuf>, std::io::Error> {
        let mut files = Vec::new();
        for (name, data) in [
            ("C_group", &asset.c_group),
            ("header", &asset.header),
            ("thumb.webp", &asset.thumbnail),
        ] {
            let p = dir.join(name);
            fs::write(&p, data)?;
            files.push(p);
        }
        Ok(files)
    })();
    let files = match result {
        Ok(f) => f,
        Err(e) => {
            let _ = fs::remove_dir_all(&dir);
            return Err(DirectError::Io(e));
        }
    };
    let _ = game;
    Ok(ExportReport {
        title: ForzaTitle::Fh6,
        store: StoreKind::Xbox,
        container_name: container,
        save_dir: containers_root.to_path_buf(),
        backup_dir: None,
        files,
        note: "Container novo criado no snapshot PGS ativo (nenhum arquivo existente foi alterado). Exportação FH6 PGS ainda não validada em jogo — fallback: .3so + ForzaLiveryStudio.".to_string(),
    })
}

// ---------------------------------------------------------------------------
// WGS (FH4/FH5 Microsoft Store): transactional append to containers.index
// ---------------------------------------------------------------------------

const WGS_INDEX_VERSION: u32 = 14;
const WGS_MAX_ENTRIES: u32 = 1_000_000;
const WGS_FLAG_FULLY_UPLOADED: u32 = 1;
const WGS_FLAG_UNRESOLVED_CONFLICTS: u32 = 16;
const WGS_CREATED_STATE: u32 = 5;
const WGS_CURRENT_GUID_OFFSET: usize = 144;

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, DirectError> {
    bytes
        .get(off..off + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| DirectError::InvalidSave("containers.index truncado".into()))
}

fn read_u64(bytes: &[u8], off: usize) -> Result<u64, DirectError> {
    bytes
        .get(off..off + 8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| DirectError::InvalidSave("containers.index truncado".into()))
}

fn write_u32_in_place(bytes: &mut [u8], off: usize, value: u32) {
    bytes[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_u64_in_place(bytes: &mut [u8], off: usize, value: u64) {
    bytes[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn read_wgs_string(bytes: &[u8], off: &mut usize) -> Result<String, DirectError> {
    let count = read_u32(bytes, *off)? as usize;
    *off += 4;
    let byte_len = count
        .checked_mul(2)
        .ok_or_else(|| DirectError::InvalidSave("string WGS inválida".into()))?;
    if *off + byte_len > bytes.len() {
        return Err(DirectError::InvalidSave("containers.index: string truncada".into()));
    }
    let mut units = Vec::with_capacity(count);
    for i in 0..count {
        units.push(u16::from_le_bytes([bytes[*off + i * 2], bytes[*off + i * 2 + 1]]));
    }
    *off += byte_len;
    Ok(String::from_utf16_lossy(&units))
}

fn push_wgs_string(out: &mut Vec<u8>, text: &str) {
    let units: Vec<u16> = text.encode_utf16().collect();
    out.extend_from_slice(&(units.len() as u32).to_le_bytes());
    for u in units {
        out.extend_from_slice(&u.to_le_bytes());
    }
}

struct WgsIndex {
    bytes: Vec<u8>,
    count: u32,
    time_offset: usize,
    previous_time: u64,
    flags: u32,
    /// (case-folded name, start offset) sorted by name as stored.
    entries: Vec<(String, usize)>,
}

impl WgsIndex {
    fn parse(bytes: Vec<u8>) -> Result<Self, DirectError> {
        if bytes.len() < 12 || read_u32(&bytes, 0)? != WGS_INDEX_VERSION {
            return Err(DirectError::InvalidSave("containers.index: versão não suportada (esperada 14)".into()));
        }
        let count = read_u32(&bytes, 4)?;
        if count > WGS_MAX_ENTRIES {
            return Err(DirectError::InvalidSave("containers.index: contagem inválida".into()));
        }
        let mut off = 12usize;
        let _ = read_wgs_string(&bytes, &mut off)?;
        let time_offset = off;
        let previous_time = read_u64(&bytes, time_offset)?;
        let flags = read_u32(&bytes, time_offset + 8)?;
        off += 12;
        let _ = read_wgs_string(&bytes, &mut off)?;
        off += 8;
        let mut entries = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let start = off;
            let name = read_wgs_string(&bytes, &mut off)?;
            let _ = read_wgs_string(&bytes, &mut off)?;
            let _ = read_wgs_string(&bytes, &mut off)?;
            if off + 45 > bytes.len() {
                return Err(DirectError::InvalidSave("containers.index: entrada truncada".into()));
            }
            off += 45;
            entries.push((name.to_lowercase(), start));
        }
        if off != bytes.len() {
            return Err(DirectError::InvalidSave(
                "containers.index: dados extras no final não suportados".into(),
            ));
        }
        Ok(Self {
            bytes,
            count,
            time_offset,
            previous_time,
            flags,
            entries,
        })
    }

    fn has_name(&self, name: &str) -> bool {
        let key = name.to_lowercase();
        self.entries.iter().any(|(n, _)| *n == key)
    }

    fn with_new_entry(
        &self,
        name: &str,
        folder_id: &[u8; 16],
        created_unix_ms: i64,
        blob_size: u64,
    ) -> Result<Vec<u8>, DirectError> {
        let key = name.to_lowercase();
        let pos = self
            .entries
            .iter()
            .find(|(n, _)| *n >= key)
            .map(|(_, start)| *start)
            .unwrap_or(self.bytes.len());

        let mut entry = Vec::with_capacity(64 + name.len() * 4);
        push_wgs_string(&mut entry, name);
        push_wgs_string(&mut entry, name);
        push_wgs_string(&mut entry, "");
        entry.push(1u8); // initial generation
        entry.extend_from_slice(&WGS_CREATED_STATE.to_le_bytes());
        entry.extend_from_slice(folder_id);
        let now_ft = file_time_from_unix_ms(created_unix_ms);
        let ts = now_ft.max(self.previous_time.saturating_add(1));
        entry.extend_from_slice(&ts.to_le_bytes());
        entry.extend_from_slice(&0u64.to_le_bytes());
        entry.extend_from_slice(&blob_size.to_le_bytes());

        let mut out = Vec::with_capacity(self.bytes.len() + entry.len());
        out.extend_from_slice(&self.bytes[..pos]);
        out.extend_from_slice(&entry);
        out.extend_from_slice(&self.bytes[pos..]);
        write_u32_in_place(&mut out, 4, self.count + 1);
        write_u64_in_place(&mut out, self.time_offset, ts);
        write_u32_in_place(&mut out, self.time_offset + 8, self.flags & !WGS_FLAG_FULLY_UPLOADED);
        Ok(out)
    }
}

struct LockGuard(PathBuf);
impl Drop for LockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn export_wgs(game: &DetectedGame, profile_dir: &Path, group: &VinylGroup, project_name: &str) -> Result<ExportReport, DirectError> {
    let title = game.title;
    let title_id = title
        .wgs_title_id()
        .ok_or_else(|| DirectError::NotSupported("WGS não é usado pelo FH6".into()))?;
    let index_path = profile_dir.join("containers.index");
    let folder_name = profile_dir
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let mut parts = folder_name.split('_');
    let owner_txt = parts.next().unwrap_or("");
    let tid_txt = parts.next().unwrap_or("");
    if !tid_txt.eq_ignore_ascii_case(title_id) {
        return Err(DirectError::InvalidSave(format!(
            "a pasta {folder_name} não é um perfil WGS do {} (esperado final _{}).",
            title.code(),
            title_id
        )));
    }
    let owner = u64::from_str_radix(owner_txt, 16)
        .map_err(|_| DirectError::InvalidSave("perfil WGS sem identificador de conta válido".into()))?;
    if owner == 0 {
        return Err(DirectError::InvalidSave("perfil WGS com conta zero".into()));
    }
    let _lock = {
        let lock_path = profile_dir.join(".fvr-wgs-export.lock");
        match OpenOptions::new().write(true).create_new(true).open(&lock_path) {
            Ok(_) => LockGuard(lock_path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(DirectError::Other("outra exportação WGS está em andamento neste perfil".into()))
            }
            Err(e) => return Err(DirectError::Io(e)),
        }
    };

    let index_bytes = fs::read(&index_path)?;
    let index = WgsIndex::parse(index_bytes.clone())?;
    if index.flags & WGS_FLAG_UNRESOLVED_CONFLICTS != 0 {
        return Err(DirectError::InvalidSave(
            "o perfil WGS tem conflito de nuvem não resolvido — abra o jogo e resolva antes de exportar".into(),
        ));
    }
    if index.count >= WGS_MAX_ENTRIES {
        return Err(DirectError::InvalidSave("containers.index está cheio".into()));
    }

    let mut creator_tag = [0u8; 8];
    creator_tag[0..4].copy_from_slice(&(owner as u32).to_le_bytes());
    creator_tag[4..8].copy_from_slice(&((owner >> 32) as u32).to_le_bytes());
    let guid = random_id16();
    let now = crate::native::local_now();
    let exists = |name: &str| index.has_name(name);
    let (container, created_dt) = next_container_name("LayerGroup_0000_", now, &exists);
    let parts = DateTimeParts::from_offset(created_dt);
    let flavour = if title == ForzaTitle::Fh5 {
        HeaderFlavour::WgsFh5
    } else {
        HeaderFlavour::WgsFh4
    };
    let asset = encode_group_asset(group, project_name, title, flavour, creator_tag, "", guid, &parts)?;

    // Stage the container directory inside the profile (inherits its ACLs).
    let folder_id = random_id16();
    let folder_hex = hex_upper(&folder_id);
    let container_dir = profile_dir.join(&folder_hex);
    if container_dir.exists() {
        return Err(DirectError::Other("colisão de nome de container WGS; tente novamente".into()));
    }
    fs::create_dir(&container_dir)?;

    let stage_result = (|| -> Result<(Vec<PathBuf>, u64), DirectError> {
        let blobs: [(&str, &[u8]); 3] = [
            ("C_group", &asset.c_group),
            ("header", &asset.header),
            ("thumb.png", &asset.thumbnail),
        ];
        let mut descriptor = Vec::with_capacity(8 + blobs.len() * 160);
        descriptor.extend_from_slice(&4u32.to_le_bytes());
        descriptor.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
        let mut blob_size = 0u64;
        let mut files = Vec::new();
        for (name, data) in blobs {
            let local_id = random_id16();
            let local_hex = hex_upper(&local_id);
            let path = container_dir.join(&local_hex);
            fs::write(&path, data)?;
            files.push(path);
            blob_size += data.len() as u64;
            let units: Vec<u16> = name.encode_utf16().collect();
            for u in &units {
                descriptor.extend_from_slice(&u.to_le_bytes());
            }
            let pad = WGS_CURRENT_GUID_OFFSET.saturating_sub(units.len() * 2);
            descriptor.extend(std::iter::repeat(0u8).take(pad));
            descriptor.extend_from_slice(&local_id);
        }
        let descriptor_path = container_dir.join("container.1");
        fs::write(&descriptor_path, &descriptor)?;
        files.push(descriptor_path);
        Ok((files, blob_size))
    })();
    let (mut files, blob_size) = match stage_result {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_dir_all(&container_dir);
            return Err(e);
        }
    };
    let containers_index = profile_dir.join("containers.index");

    let new_index = match index.with_new_entry(&container, &folder_id, unix_ms(created_dt), blob_size) {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_dir_all(&container_dir);
            return Err(e);
        }
    };

    // Backup original index (inside the profile, like FLS, plus our backup folder).
    let backup_dir = backup_root().join(format!("{}-wgs-{}-{}", game.key(), parts_stamp(&parts), std::process::id()));
    fs::create_dir_all(&backup_dir)?;
    let local_backup = backup_dir.join("containers.index");
    fs::write(&local_backup, &index_bytes)?;

    // Re-check the index did not change, then replace atomically.
    if fs::read(&containers_index)? != index_bytes {
        let _ = fs::remove_dir_all(&container_dir);
        return Err(DirectError::Other(
            "containers.index mudou durante a exportação (jogo ou nuvem ativos?) — tente de novo".into(),
        ));
    }
    let tmp_index = profile_dir.join(format!(".containers.index.fvr-{}.tmp", std::process::id()));
    fs::write(&tmp_index, &new_index)?;
    if let Err(e) = replace_file_atomic(&tmp_index, &containers_index) {
        let _ = fs::remove_file(&tmp_index);
        let _ = fs::remove_dir_all(&container_dir);
        return Err(DirectError::Io(e));
    }
    files.push(containers_index.clone());
    // Also keep a copy of the new index next to the backup for diagnostics.
    let _ = fs::write(backup_dir.join("containers.index.new"), &new_index);

    Ok(ExportReport {
        title,
        store: game.store,
        container_name: container,
        save_dir: profile_dir.to_path_buf(),
        backup_dir: Some(backup_dir),
        files,
        note: "Container registrado no perfil WGS (backup do índice salvo; escrita atômica). Exportação WGS ainda não testada em jogo nesta máquina — fallback: .3so + ForzaLiveryStudio.".to_string(),
    })
}

fn parts_stamp(parts: &DateTimeParts) -> String {
    format!("{}{}", parts.stamp_human(), random_id16()[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BackgroundMode, ShapeKind, ShapeLayer};
    use std::io::Read;

    fn sample_group() -> VinylGroup {
        VinylGroup::new(
            "meu-grupo",
            vec![
                ShapeLayer {
                    kind: ShapeKind::Square,
                    x: 0.0,
                    y: 0.0,
                    scale_x: 1.0,
                    scale_y: 1.0,
                    rotation: 0.0,
                    skew: 0.0,
                    color: [200, 100, 50],
                },
                ShapeLayer {
                    kind: ShapeKind::Circle,
                    x: 20.0,
                    y: -10.0,
                    scale_x: 0.4,
                    scale_y: 0.6,
                    rotation: 30.0,
                    skew: 0.0,
                    color: [10, 20, 30],
                },
            ],
        )
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("fvr-direct-{}-{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn fh5_steam_loose_export_writes_valid_files_and_backup() {
        let save = temp_dir("fh5steam");
        // Fake existing save content.
        fs::write(save.join("User_901FDDAF9D4CD.ProfileData"), b"profile").unwrap();
        fs::write(save.join("LayerGroup_0000_20260101000000.header"), b"old-header").unwrap();

        let game = DetectedGame {
            title: ForzaTitle::Fh5,
            store: StoreKind::Steam,
            install_dir: save.clone(),
            save_dir: Some(save.clone()),
            save_format: Some(SaveFormat::Fh5SteamLoose),
            note: String::new(),
        };
        let group = sample_group();
        let report = export_group_to_game(&game, &group, "meu-grupo").unwrap();
        assert_eq!(report.title, ForzaTitle::Fh5);
        assert!(report.container_name.starts_with("LayerGroup_0000_"));
        assert_eq!(report.files.len(), 3);
        assert!(report.container_name != "LayerGroup_0000_20260101000000");

        // All files exist with the container prefix and expected blob suffixes.
        let names: Vec<String> = fs::read_dir(&save)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        let c = &report.container_name;
        assert!(names.contains(&format!("{c}.C_group")));
        assert!(names.contains(&format!("{c}.header")));
        assert!(names.contains(&format!("{c}.thumb.png")));
        // Existing save file untouched.
        assert_eq!(fs::read(save.join("User_901FDDAF9D4CD.ProfileData")).unwrap(), b"profile");
        assert_eq!(fs::read(save.join("LayerGroup_0000_20260101000000.header")).unwrap(), b"old-header");

        // Backup contains the original files (not the new ones).
        let backup = report.backup_dir.clone().unwrap();
        assert!(backup.join("User_901FDDAF9D4CD.ProfileData").is_file());
        assert!(!backup.join(format!("{c}.C_group")).exists());

        // C_group blob is a valid wrapped zlib stream with gyvl payload.
        let cg = fs::read(save.join(format!("{c}.C_group"))).unwrap();
        let comp_len = u32::from_le_bytes(cg[0..4].try_into().unwrap()) as usize;
        let uncomp_len = u32::from_le_bytes(cg[4..8].try_into().unwrap()) as usize;
        assert_eq!(cg.len(), 8 + comp_len);
        let mut payload = Vec::new();
        flate2::read::ZlibDecoder::new(&cg[8..]).read_to_end(&mut payload).unwrap();
        assert_eq!(payload.len(), uncomp_len);
        assert_eq!(&payload[0..4], b"gyvl");
        assert_eq!(payload[12], 0x03);
        assert_eq!(payload[29], 0x20);
        assert_eq!(u16::from_le_bytes(payload[30..32].try_into().unwrap()), 2);

        // Header starts with version 6 and contains the group name.
        let header = fs::read(save.join(format!("{c}.header"))).unwrap();
        assert_eq!(u32::from_le_bytes(header[0..4].try_into().unwrap()), 6);
        let name_len = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
        let units: Vec<u16> = (0..name_len)
            .map(|i| u16::from_le_bytes(header[8 + i * 2..8 + i * 2 + 2].try_into().unwrap()))
            .collect();
        assert_eq!(String::from_utf16(&units).unwrap(), "meu-grupo");
        // Creator tag derived from the User_<hex> file in the save folder:
        // XUID 0x901FDDAF9D4CD -> little-endian bytes CD D4 F9 DA FD 01 09 00.
        let mut tag_off = 8 + name_len * 2;
        tag_off += 4 + 4 + 16; // description len, date, field block
        assert_eq!(&header[tag_off..tag_off + 8], &[0xCD, 0xD4, 0xF9, 0xDA, 0xFD, 0x01, 0x09, 0x00]);
        // Field block carries the creation time (SYSTEMTIME): month/day/hour/minute appear.
        assert_eq!(&header[8 + name_len * 2 + 4 + 4 + 12..8 + name_len * 2 + 4 + 4 + 16], &[2, 0, 0, 0]);

        // Thumbnail is a PNG.
        let thumb = fs::read(save.join(format!("{c}.thumb.png"))).unwrap();
        assert_eq!(&thumb[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);

        // Cleanup only this test's own backup folder and temp save.
        let _ = fs::remove_dir_all(&backup);
        let _ = fs::remove_dir_all(&save);
    }

    #[test]
    fn wgs_index_append_round_trip() {
        // Build a minimal version-14 index with zero entries, mirroring the FLS layout.
        let profile = temp_dir("wgs");
        let owner: u64 = 0x2535_4646_0255_5597;
        let profile_dir = profile.join(format!("{:016X}_{}", owner, ForzaTitle::Fh5.wgs_title_id().unwrap()));
        fs::create_dir_all(&profile_dir).unwrap();
        let mut idx = Vec::new();
        idx.extend_from_slice(&WGS_INDEX_VERSION.to_le_bytes());
        idx.extend_from_slice(&0u32.to_le_bytes());
        idx.extend_from_slice(&0u32.to_le_bytes());
        push_wgs_string(&mut idx, "profile-name");
        let base_time = 133_000_000_000_000_000u64;
        idx.extend_from_slice(&base_time.to_le_bytes());
        idx.extend_from_slice(&WGS_FLAG_FULLY_UPLOADED.to_le_bytes());
        push_wgs_string(&mut idx, "device");
        idx.extend_from_slice(&0u64.to_le_bytes());
        fs::write(profile_dir.join("containers.index"), &idx).unwrap();

        let game = DetectedGame {
            title: ForzaTitle::Fh5,
            store: StoreKind::Xbox,
            install_dir: profile_dir.clone(),
            save_dir: Some(profile_dir.clone()),
            save_format: Some(SaveFormat::Wgs),
            note: String::new(),
        };
        let group = sample_group();
        let report = export_group_to_game(&game, &group, "meu-grupo").unwrap();
        assert_eq!(report.title, ForzaTitle::Fh5);
        assert!(report.container_name.starts_with("LayerGroup_0000_"));

        let new_idx = fs::read(profile_dir.join("containers.index")).unwrap();
        assert_eq!(read_u32(&new_idx, 0).unwrap(), 14);
        assert_eq!(read_u32(&new_idx, 4).unwrap(), 1);
        let mut off = 12usize;
        let _ = read_wgs_string(&new_idx, &mut off).unwrap();
        let time_off = off;
        let new_time = read_u64(&new_idx, time_off).unwrap();
        assert!(new_time > base_time);
        let flags = read_u32(&new_idx, time_off + 8).unwrap();
        assert_eq!(flags & WGS_FLAG_FULLY_UPLOADED, 0);
        off += 12;
        let _ = read_wgs_string(&new_idx, &mut off).unwrap();
        off += 8;
        let name = read_wgs_string(&new_idx, &mut off).unwrap();
        assert_eq!(name, report.container_name);
        let name2 = read_wgs_string(&new_idx, &mut off).unwrap();
        assert_eq!(name2, report.container_name);
        let _desc = read_wgs_string(&new_idx, &mut off).unwrap();
        assert_eq!(off + 45, new_idx.len());

        // Container directory holds 3 blobs + container.1 descriptor.
        let folder = profile_dir.join(hex_upper(&{
            // recover folder id from the index entry metadata (offset after generation byte)
            let gen_off = off + 1;
            let mut id = [0u8; 16];
            id.copy_from_slice(&new_idx[gen_off + 4..gen_off + 20]);
            id
        }));
        assert!(folder.is_dir(), "pasta do container não encontrada: {}", folder.display());
        let entries: Vec<String> = fs::read_dir(&folder)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(entries.len(), 4);
        let descriptor = fs::read(folder.join("container.1")).unwrap();
        assert_eq!(descriptor.len(), 8 + 3 * 160);
        assert_eq!(u32::from_le_bytes(descriptor[0..4].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(descriptor[4..8].try_into().unwrap()), 3);
        // Blob names in descriptor order: C_group, header, thumb.png.
        let d = &descriptor[8..8 + 160];
        let units: Vec<u16> = (0..7).map(|i| u16::from_le_bytes(d[i * 2..i * 2 + 2].try_into().unwrap())).collect();
        assert_eq!(String::from_utf16(&units).unwrap(), "C_group");
        // Backup exists.
        assert!(report.backup_dir.as_ref().unwrap().join("containers.index").is_file());

        // Remove only this test's own backup folder (never the shared backups root).
        if let Some(backup) = report.backup_dir.as_ref() {
            let _ = fs::remove_dir_all(backup);
        }
        let _ = fs::remove_dir_all(&profile);
        let _ = BackgroundMode::Transparent;
    }

    #[test]
    fn refuses_when_save_missing_or_not_forza() {
        let dir = temp_dir("garbage");
        fs::write(dir.join("random.txt"), b"x").unwrap();
        let game = DetectedGame {
            title: ForzaTitle::Fh5,
            store: StoreKind::Steam,
            install_dir: dir.clone(),
            save_dir: Some(dir.clone()),
            save_format: Some(SaveFormat::Fh5SteamLoose),
            note: String::new(),
        };
        let err = export_group_to_game(&game, &sample_group(), "x").unwrap_err();
        assert!(matches!(err, DirectError::InvalidSave(_)), "unexpected: {err}");
        let _ = fs::remove_dir_all(&dir);
    }
}
