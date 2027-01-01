//! Authentic `8086` -> `Pentium III` x86 CPU Engine, MS-DOS 4.10+ Interrupt Kernel
//! (`INT 21h / 10h / 16h / 1Ah / 2Fh / 33h / 67h / 7Fh`), `.COM`/MZ `.EXE` Loaders,
//! `BalTrit64` 4 KB SMC Tracker, and Multi-Drive Virtual Filesystem (`HostDir` + `.zpt`).

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use stackc::altbt_swar::BalTrit64;
use crate::dos_cfg::{DosConfig, DosResourcePlan};
use crate::dos_video_3dfx::{DosVideoMode, DosVideoState};
use stackc::dos_zpt::{validate_zpt_rel_path, ZptVirtualDrive};
use stackc::ecstatica_core::ParallelPool;

#[derive(Clone, Debug)]
pub enum DosMount {
    HostDir(PathBuf),
    ZptArchive(Box<ZptVirtualDrive>),
    InternalRom(BTreeMap<String, Vec<u8>>),
    DiskImage { path: PathBuf, drive_type: String },
}

pub fn normalize_host_path(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy().replace('/', "\\");
    let trimmed = if raw.len() > 3 && raw.ends_with('\\') {
        raw.trim_end_matches('\\').to_string()
    } else if raw.len() == 2 && raw.as_bytes()[1] == b':' {
        format!("{}\\", raw)
    } else {
        raw
    };
    PathBuf::from(trimmed)
}

pub fn wildcard_match(pattern: &str, name: &str) -> bool {
    let p_up = pattern.trim().to_ascii_uppercase();
    let n_up = name.trim().to_ascii_uppercase();
    if p_up == "*.*" || p_up == "*" {
        return true;
    }
    let pb: Vec<u8> = p_up.bytes().collect();
    let nb: Vec<u8> = n_up.bytes().collect();
    let (mut pi, mut ni) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ni = 0usize;
    while ni < nb.len() {
        if pi < pb.len() && (pb[pi] == b'?' || pb[pi] == nb[ni]) {
            pi += 1;
            ni += 1;
        } else if pi < pb.len() && pb[pi] == b'*' {
            star_pi = Some(pi);
            star_ni = ni;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ni += 1;
            ni = star_ni;
        } else {
            return false;
        }
    }
    while pi < pb.len() && pb[pi] == b'*' {
        pi += 1;
    }
    pi == pb.len()
}

#[derive(Clone, Debug)]
struct OpenFileHandle {
    drive: char,
    rel: String,
    data: Vec<u8>,
    pos: usize,
    dirty: bool,
    writable: bool,
}

#[derive(Clone, Debug)]
pub struct DosDirItem {
    pub name: String,
    pub size: usize,
    pub is_dir: bool,
}

pub struct DosVfs {
    pub mounts: BTreeMap<char, DosMount>,
    pub cur_drive: char,
    pub cur_dirs: BTreeMap<char, String>,
    pub volume_labels: BTreeMap<char, String>,
    pub setver_map: BTreeMap<String, (u8, u8)>,
    pub loadfix_kb: u32,
    pub dos_break: bool,
    pub alloc_strategy: u8,
    pub last_child_exit: u16,
    handles: BTreeMap<u16, OpenFileHandle>,
    next_handle: u16,
    find_results: Vec<DosDirItem>,
    find_cursor: usize,
}

impl Default for DosVfs {
    fn default() -> Self {
        let mut rom = BTreeMap::new();
        rom.insert("HELLO.COM".into(), build_hello_com());
        rom.insert("CPUID.COM".into(), build_cpuid_com());
        rom.insert("VGADEMO.COM".into(), build_vgademo_com());
        rom.insert("P3SSE.COM".into(), build_p3sse_com());
        rom.insert("ARCADE.COM".into(), build_arcade_com());
        rom.insert("README.TXT".into(), b"HyperDOS 4.10+ System Drive (Z:)\r\nBuilt-in programs: HELLO.COM, CPUID.COM, VGADEMO.COM, P3SSE.COM, ARCADE.COM\r\n".to_vec());

        let mut mounts = BTreeMap::new();
        mounts.insert('Z', DosMount::InternalRom(rom));
        let mut cur_dirs = BTreeMap::new();
        cur_dirs.insert('Z', String::new());
        let mut volume_labels = BTreeMap::new();
        volume_labels.insert('Z', "HYPERDOS4".to_string());
        Self {
            mounts,
            cur_drive: 'Z',
            cur_dirs,
            volume_labels,
            setver_map: BTreeMap::new(),
            loadfix_kb: 0,
            dos_break: false,
            alloc_strategy: 0,
            last_child_exit: 0,
            handles: BTreeMap::new(),
            next_handle: 5,
            find_results: Vec::new(),
            find_cursor: 0,
        }
    }
}

impl DosVfs {
    pub fn mount_host_dir(&mut self, letter: char, path: PathBuf) -> Result<(), String> {
        let ch = letter.to_ascii_uppercase();
        let norm = normalize_host_path(&path);
        if !norm.is_dir() {
            return Err(format!("directory does not exist: {}", norm.display()));
        }
        self.mounts.insert(ch, DosMount::HostDir(norm));
        self.cur_dirs.entry(ch).or_default();
        self.volume_labels.entry(ch).or_insert_with(|| format!("DRIVE_{}", ch));
        Ok(())
    }

    pub fn mount_disk_image(&mut self, letter: char, path: PathBuf, drive_type: String) -> Result<(), String> {
        let ch = letter.to_ascii_uppercase();
        let norm = normalize_host_path(&path);
        if !norm.is_file() {
            return Err(format!("disk image not found: {}", norm.display()));
        }
        self.mounts.insert(ch, DosMount::DiskImage { path: norm, drive_type });
        self.cur_dirs.entry(ch).or_default();
        self.volume_labels.insert(ch, "DISC_IMG".to_string());
        Ok(())
    }

    pub fn unmount(&mut self, letter: char) -> Result<(), String> {
        let ch = letter.to_ascii_uppercase();
        if ch == 'Z' {
            return Err("Cannot unmount Z:\\ system ROM drive".into());
        }
        if self.mounts.remove(&ch).is_none() {
            return Err(format!("Drive {}: is not mounted", ch));
        }
        self.cur_dirs.remove(&ch);
        if self.cur_drive == ch {
            self.cur_drive = 'Z';
        }
        Ok(())
    }

    pub fn mount_zpt(&mut self, letter: char, archive: &Path, cow_dir: Option<PathBuf>, verify_sha: bool) -> Result<(), String> {
        let ch = letter.to_ascii_uppercase();
        let zpt = ZptVirtualDrive::open(archive, cow_dir, verify_sha)?;
        self.mounts.insert(ch, DosMount::ZptArchive(Box::new(zpt)));
        self.cur_dirs.entry(ch).or_default();
        Ok(())
    }

    pub fn resolve_dos_path(&self, spec: &str) -> Result<(char, String), String> {
        let s = spec.trim();
        let bytes = s.as_bytes();
        let (drive, rest) = if bytes.len() >= 2 && bytes[1] == b':' {
            ((bytes[0] as char).to_ascii_uppercase(), &s[2..])
        } else {
            (self.cur_drive, s)
        };
        if !self.mounts.contains_key(&drive) {
            return Err(format!("drive {}: is not mounted", drive));
        }
        let norm = rest.replace('\\', "/");
        let base_dir = self.cur_dirs.get(&drive).cloned().unwrap_or_default();
        let combined = if norm.starts_with('/') {
            norm.trim_start_matches('/').to_string()
        } else if base_dir.is_empty() {
            norm
        } else if norm.is_empty() {
            base_dir
        } else {
            format!("{}/{}", base_dir, norm)
        };
        let mut stack: Vec<String> = Vec::new();
        for seg in combined.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." {
                stack.pop();
            } else {
                stack.push(seg.to_string());
            }
        }
        Ok((drive, stack.join("/")))
    }

    fn resolve_host_case_insensitive(root: &Path, rel: &str) -> Result<PathBuf, String> {
        if rel.is_empty() {
            return Ok(root.to_path_buf());
        }
        let clean = validate_zpt_rel_path(rel)?;
        let exact = root.join(&clean);
        if exact.exists() {
            return Ok(exact);
        }
        let mut cur = root.to_path_buf();
        for seg in clean.split('/') {
            let candidate = cur.join(seg);
            if candidate.exists() {
                cur = candidate;
                continue;
            }
            if let Ok(rd) = fs::read_dir(&cur) {
                let found = rd.flatten().find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case(seg));
                if let Some(hit) = found {
                    cur = hit.path();
                    continue;
                }
            }
            cur = candidate;
        }
        Ok(cur)
    }

    pub fn read_file(&self, dos_path: &str) -> Result<Vec<u8>, String> {
        let (drive, rel) = self.resolve_dos_path(dos_path)?;
        match self.mounts.get(&drive) {
            Some(DosMount::HostDir(root)) => {
                let p = Self::resolve_host_case_insensitive(root, &rel)?;
                fs::read(&p).map_err(|e| format!("read {}: {}", p.display(), e))
            }
            Some(DosMount::ZptArchive(z)) => {
                z.zpt_read_bytes(&rel).ok_or_else(|| format!("file not found in {}: {}:{}", z.archive_path.display(), drive, rel))
            }
            Some(DosMount::InternalRom(rom)) => rom
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(&rel))
                .map(|(_, v)| v.clone())
                .ok_or_else(|| format!("file not found on Z:\\{}", rel)),
            Some(DosMount::DiskImage { path, .. }) => Err(format!(
                "direct VFS read not supported for raw image {} (launches via Beast IMGMOUNT)",
                path.display()
            )),
            None => Err(format!("unmounted drive {}:", drive)),
        }
    }

    pub fn resolve_host_path(&self, dos_path: &str) -> Option<PathBuf> {
        let (drive, rel) = self.resolve_dos_path(dos_path).ok()?;
        match self.mounts.get(&drive)? {
            DosMount::HostDir(root) => Self::resolve_host_case_insensitive(root, &rel).ok(),
            _ => None,
        }
    }

    pub fn exists(&self, dos_path: &str) -> bool {
        let Ok((drive, rel)) = self.resolve_dos_path(dos_path) else { return false; };
        match self.mounts.get(&drive) {
            Some(DosMount::HostDir(root)) => {
                Self::resolve_host_case_insensitive(root, &rel).map(|p| p.exists()).unwrap_or(false)
            }
            Some(DosMount::ZptArchive(z)) => {
                rel.is_empty() || z.zpt_read_bytes(&rel).is_some() || !z.zpt_list_entries(&rel).is_empty()
            }
            Some(DosMount::InternalRom(rom)) => {
                rel.is_empty() || rom.keys().any(|k| k.eq_ignore_ascii_case(&rel))
            }
            Some(DosMount::DiskImage { .. }) => rel.is_empty(),
            None => false,
        }
    }

    pub fn is_dir(&self, dos_path: &str) -> bool {
        let Ok((drive, rel)) = self.resolve_dos_path(dos_path) else { return false; };
        if rel.is_empty() {
            return self.mounts.contains_key(&drive);
        }
        match self.mounts.get(&drive) {
            Some(DosMount::HostDir(root)) => {
                Self::resolve_host_case_insensitive(root, &rel).map(|p| p.is_dir()).unwrap_or(false)
            }
            Some(DosMount::ZptArchive(z)) => !z.zpt_list_entries(&rel).is_empty(),
            _ => false,
        }
    }

    pub fn file_size(&self, dos_path: &str) -> Option<usize> {
        let (drive, rel) = self.resolve_dos_path(dos_path).ok()?;
        match self.mounts.get(&drive)? {
            DosMount::HostDir(root) => {
                let p = Self::resolve_host_case_insensitive(root, &rel).ok()?;
                fs::metadata(p).ok().map(|m| m.len() as usize)
            }
            DosMount::ZptArchive(z) => z.zpt_read_bytes(&rel).map(|v| v.len()),
            DosMount::InternalRom(rom) => rom.iter().find(|(k, _)| k.eq_ignore_ascii_case(&rel)).map(|(_, v)| v.len()),
            DosMount::DiskImage { path, .. } => fs::metadata(path).ok().map(|m| m.len() as usize),
        }
    }

    pub fn mkdir(&mut self, dos_path: &str) -> Result<(), String> {
        let (drive, rel) = self.resolve_dos_path(dos_path)?;
        if rel.is_empty() {
            return Err("cannot create root directory".into());
        }
        let clean = validate_zpt_rel_path(&rel)?;
        match self.mounts.get(&drive) {
            Some(DosMount::HostDir(root)) => {
                let target = root.join(clean);
                fs::create_dir_all(&target).map_err(|e| format!("mkdir {}: {}", target.display(), e))
            }
            _ => Err(format!("MKDIR requires writable HostDir mount ({}:)", drive)),
        }
    }

    pub fn rmdir(&mut self, dos_path: &str, recursive: bool) -> Result<(), String> {
        let (drive, rel) = self.resolve_dos_path(dos_path)?;
        if rel.is_empty() {
            return Err("cannot remove root directory".into());
        }
        match self.mounts.get(&drive) {
            Some(DosMount::HostDir(root)) => {
                let target = Self::resolve_host_case_insensitive(root, &rel)?;
                if !target.is_dir() {
                    return Err(format!("directory not found: {}", dos_path));
                }
                if recursive {
                    fs::remove_dir_all(&target).map_err(|e| format!("rmdir {}: {}", target.display(), e))
                } else {
                    fs::remove_dir(&target).map_err(|e| format!("rmdir {}: {}", target.display(), e))
                }
            }
            _ => Err(format!("RMDIR requires writable HostDir mount ({}:)", drive)),
        }
    }

    pub fn delete_file(&mut self, dos_path: &str) -> Result<(), String> {
        let (drive, rel) = self.resolve_dos_path(dos_path)?;
        match self.mounts.get(&drive) {
            Some(DosMount::HostDir(root)) => {
                let target = Self::resolve_host_case_insensitive(root, &rel)?;
                if !target.is_file() {
                    return Err(format!("file not found: {}", dos_path));
                }
                fs::remove_file(&target).map_err(|e| format!("del {}: {}", target.display(), e))
            }
            _ => Err(format!("DEL requires writable HostDir mount ({}:)", drive)),
        }
    }

    pub fn rename_file(&mut self, src: &str, dst: &str) -> Result<(), String> {
        let (d1, r1) = self.resolve_dos_path(src)?;
        let (d2, r2) = self.resolve_dos_path(dst)?;
        if d1 != d2 {
            return Err("REN cannot move across drives (use MOVE)".into());
        }
        match self.mounts.get(&d1) {
            Some(DosMount::HostDir(root)) => {
                let p1 = Self::resolve_host_case_insensitive(root, &r1)?;
                let clean2 = validate_zpt_rel_path(&r2)?;
                let p2 = root.join(clean2);
                fs::rename(&p1, &p2).map_err(|e| format!("rename {}: {}", p1.display(), e))
            }
            _ => Err("REN requires writable HostDir mount".into()),
        }
    }

    pub fn copy_file(&mut self, src: &str, dst: &str) -> Result<usize, String> {
        let data = self.read_file(src)?;
        let final_dst = if self.is_dir(dst) {
            let src_norm = src.replace('\\', "/");
            let fname = Path::new(&src_norm)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("OUT.DAT");
            format!("{}\\{}", dst.trim_end_matches(['\\', '/']), fname)
        } else {
            dst.to_string()
        };
        self.write_file(&final_dst, &data)?;
        Ok(data.len())
    }

    pub fn free_space_bytes(&self, _drive: char) -> u64 {
        268_435_456
    }

    pub fn list_tree_recursive(&self, drive_spec: &str, max_depth: usize) -> Result<Vec<(usize, DosDirItem, String)>, String> {
        let (drive, rel) = self.resolve_dos_path(drive_spec)?;
        let mut out = Vec::new();
        self.collect_tree_inner(drive, &rel, 0, max_depth, &mut out);
        Ok(out)
    }

    fn collect_tree_inner(
        &self,
        drive: char,
        rel: &str,
        depth: usize,
        max_depth: usize,
        out: &mut Vec<(usize, DosDirItem, String)>,
    ) {
        if depth > max_depth || out.len() > 500 {
            return;
        }
        let spec = if rel.is_empty() { format!("{}:\\", drive) } else { format!("{}:\\{}", drive, rel.replace('/', "\\")) };
        if let Ok(items) = self.list_dir(&spec) {
            for it in items {
                let child_rel = if rel.is_empty() { it.name.clone() } else { format!("{}/{}", rel, it.name) };
                let full_dos = format!("{}:\\{}", drive, child_rel.replace('/', "\\"));
                let is_d = it.is_dir;
                out.push((depth, it, full_dos));
                if is_d && depth < max_depth {
                    self.collect_tree_inner(drive, &child_rel, depth + 1, max_depth, out);
                }
            }
        }
    }

    pub fn write_file(&mut self, dos_path: &str, data: &[u8]) -> Result<(), String> {
        let (drive, rel) = self.resolve_dos_path(dos_path)?;
        match self.mounts.get_mut(&drive) {
            Some(DosMount::HostDir(root)) => {
                let clean = validate_zpt_rel_path(&rel)?;
                let p = root.join(clean);
                if let Some(par) = p.parent() {
                    let _ = fs::create_dir_all(par);
                }
                fs::write(&p, data).map_err(|e| format!("write {}: {}", p.display(), e))
            }
            Some(DosMount::ZptArchive(z)) => z.zpt_write_bytes(&rel, data),
            Some(DosMount::InternalRom(_)) => Err("Z:\\ ROM drive is read-only".into()),
            Some(DosMount::DiskImage { .. }) => Err("Disk image mount is read-only".into()),
            None => Err(format!("unmounted drive {}:", drive)),
        }
    }

    pub fn list_dir(&self, drive_spec: &str) -> Result<Vec<DosDirItem>, String> {
        let (drive, rel) = self.resolve_dos_path(drive_spec)?;
        match self.mounts.get(&drive) {
            Some(DosMount::HostDir(root)) => {
                let dir_p = Self::resolve_host_case_insensitive(root, &rel)?;
                let rd = fs::read_dir(&dir_p).map_err(|e| format!("dir {}: {}", dir_p.display(), e))?;
                let mut out = Vec::new();
                for ent in rd.flatten() {
                    let name = ent.file_name().to_string_lossy().to_string();
                    let is_dir = ent.path().is_dir();
                    let size = ent.metadata().map(|m| m.len() as usize).unwrap_or(0);
                    out.push(DosDirItem { name, size, is_dir });
                }
                out.sort_by(|a, b| a.name.cmp(&b.name));
                Ok(out)
            }
            Some(DosMount::ZptArchive(z)) => Ok(z
                .zpt_list_entries(&rel)
                .into_iter()
                .map(|(name, size, is_dir)| DosDirItem { name, size, is_dir })
                .collect()),
            Some(DosMount::InternalRom(rom)) => {
                if !rel.is_empty() {
                    return Err("directory not found on Z:".into());
                }
                Ok(rom
                    .iter()
                    .map(|(name, v)| DosDirItem {
                        name: name.clone(),
                        size: v.len(),
                        is_dir: false,
                    })
                    .collect())
            }
            Some(DosMount::DiskImage { path, drive_type }) => Ok(vec![DosDirItem {
                name: path.file_name().and_then(|s| s.to_str()).unwrap_or("IMAGE.ISO").to_string(),
                size: fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0),
                is_dir: drive_type.is_empty(),
            }]),
            None => Err(format!("unmounted drive {}:", drive)),
        }
    }

    pub fn open_handle(&mut self, dos_path: &str, create_trunc: bool, writable: bool) -> Result<u16, String> {
        let (drive, rel) = self.resolve_dos_path(dos_path)?;
        let data = if create_trunc {
            Vec::new()
        } else {
            self.read_file(dos_path)?
        };
        let id = self.next_handle;
        self.next_handle = self.next_handle.saturating_add(1).max(5);
        self.handles.insert(
            id,
            OpenFileHandle {
                drive,
                rel,
                data,
                pos: 0,
                dirty: create_trunc,
                writable,
            },
        );
        Ok(id)
    }

    pub fn close_handle(&mut self, id: u16) -> Result<(), String> {
        let Some(h) = self.handles.remove(&id) else {
            return Err("invalid handle".into());
        };
        if h.writable && h.dirty {
            let full = format!("{}:\\{}", h.drive, h.rel.replace('/', "\\"));
            self.write_file(&full, &h.data)?;
        }
        Ok(())
    }
}

pub fn build_hello_com() -> Vec<u8> {
    // ORG 0x100: MOV AH,09; MOV DX,0x109; INT 21h; MOV AX,4C00; INT 21h; db "HyperDOS 4.10 INT 21h OK!\r\n$"
    let mut b = vec![0xB4, 0x09, 0xBA, 0x09, 0x01, 0xCD, 0x21, 0xB8, 0x00, 0x4C, 0xCD, 0x21];
    // Fix DX offset to 0x10C
    b[3] = 0x0C;
    b.extend_from_slice(b"HyperDOS 4.10 INT 21h OK!\r\n$");
    b
}

pub fn build_cpuid_com() -> Vec<u8> {
    // 32-bit operand overrides inside 16-bit CS: EAX=0; CPUID; verify EBX!=0 & exit
    let mut b = vec![
        0x66, 0x31, 0xC0, // xor eax, eax
        0x0F, 0xA2,       // cpuid
        0x89, 0x1E, 0x40, 0x01, // mov [0x140], bx (write scratch marker)
        0xB8, 0x00, 0x4C, // mov ax, 4c00h
        0xCD, 0x21,       // int 21h
    ];
    b.resize(0x48, 0);
    b
}

pub fn build_vgademo_com() -> Vec<u8> {
    // Set Mode 13h, paint rainbow gradient across row 0..40 in 0xA000:0000, wait/exit
    vec![
        0xB8, 0x13, 0x00, // mov ax, 0x0013
        0xCD, 0x10,       // int 10h
        0xB8, 0x00, 0xA0, // mov ax, 0xA000
        0x8E, 0xC0,       // mov es, ax
        0x31, 0xFF,       // xor di, di
        0xB9, 0x00, 0x14, // mov cx, 5120 (16 rows)
        0x88, 0xF8,       // mov al, bh
        0x89, 0xF8,       // mov ax, di
        0x04, 0x20,       // add al, 32
        0x26, 0x88, 0x05, // mov es:[di], al
        0x47,             // inc di
        0xE2, 0xF7,       // loop -9
        0xB8, 0x00, 0x4C, // mov ax, 4c00h
        0xCD, 0x21,
    ]
}

pub fn build_p3sse_com() -> Vec<u8> {
    // Exercises RDTSC (Pentium+) and SSE1 ADDPS xmm0, xmm1 (Pentium III+) then exit
    vec![
        0x0F, 0x31,       // rdtsc
        0x0F, 0x58, 0xC1, // addps xmm0, xmm1
        0xB8, 0x00, 0x4C, // mov ax, 4c00h
        0xCD, 0x21,
    ]
}

fn emit_draw8x8(out: &mut Vec<u8>, color_al_from_bl: bool) {
    // Expects ES=0xA000, SI=base offset; clobbers AX, CX, DX, DI
    out.extend_from_slice(&[0x89, 0xF7]); // mov di, si
    if color_al_from_bl {
        out.extend_from_slice(&[0x88, 0xD8]); // mov al, bl
    } else {
        out.extend_from_slice(&[0xB0, 0x00]); // mov al, 0
    }
    out.extend_from_slice(&[0xBA, 0x08, 0x00]); // mov dx, 8
    // row_loop (9 bytes): mov cx, 8; rep stosb; add di, 312; dec dx; jnz -11
    out.extend_from_slice(&[0xB9, 0x08, 0x00]); // mov cx, 8
    out.extend_from_slice(&[0xF3, 0xAA]);       // rep stosb
    out.extend_from_slice(&[0x81, 0xC7, 0x38, 0x01]); // add di, 312
    out.extend_from_slice(&[0x4A]);             // dec dx
    out.extend_from_slice(&[0x75, 0xF4]);       // jnz -12
}

/// Interactive VGA Mode 13h arcade test game: move an 8x8 sprite with Arrows/WASD/Joypad,
/// SPACE to cycle palette color, ESC to exit back to HyperDOS prompt.
pub fn build_arcade_com() -> Vec<u8> {
    let mut b = Vec::with_capacity(256);
    // mov ax, 0013h; int 10h
    b.extend_from_slice(&[0xB8, 0x13, 0x00, 0xCD, 0x10]);
    // mov ax, 0xA000; mov es, ax
    b.extend_from_slice(&[0xB8, 0x00, 0xA0, 0x8E, 0xC0]);
    // Paint top & bottom blue border strips (16 rows * 320 = 5120 = 0x1400)
    b.extend_from_slice(&[0x31, 0xFF, 0xB9, 0x00, 0x0A, 0xB0, 0x09, 0xF3, 0xAA]);
    b.extend_from_slice(&[0xBF, 0x00, 0xF0, 0xB9, 0x00, 0x0A, 0xB0, 0x09, 0xF3, 0xAA]);
    // mov si, 0x7DA0 (100*320+160); mov bl, 14 (bright yellow)
    b.extend_from_slice(&[0xBE, 0xA0, 0x7D, 0xB3, 0x0E]);

    let loop_start = b.len();
    emit_draw8x8(&mut b, true);
    // xor ah, ah; int 16h (wait for keyboard or auto-mapped joypad)
    b.extend_from_slice(&[0x30, 0xE4, 0xCD, 0x16]);
    // Save key AX on stack, erase sprite at SI, restore key AX
    b.push(0x50); // push ax
    emit_draw8x8(&mut b, false);
    b.push(0x58); // pop ax

    // cmp al, 0x1B (ESC); je exit_done
    b.extend_from_slice(&[0x3C, 0x1B]);
    let je_exit_patch = b.len() + 1;
    b.extend_from_slice(&[0x74, 0x00]);

    // Check left: ah == 0x4B or al == 'a'
    b.extend_from_slice(&[0x80, 0xFC, 0x4B, 0x74, 0x04, 0x3C, b'a', 0x75, 0x03]);
    b.extend_from_slice(&[0x83, 0xEE, 0x04]); // sub si, 4

    // Check right: ah == 0x4D or al == 'd'
    b.extend_from_slice(&[0x80, 0xFC, 0x4D, 0x74, 0x04, 0x3C, b'd', 0x75, 0x03]);
    b.extend_from_slice(&[0x83, 0xC6, 0x04]); // add si, 4

    // Check up: ah == 0x48 or al == 'w'
    b.extend_from_slice(&[0x80, 0xFC, 0x48, 0x74, 0x04, 0x3C, b'w', 0x75, 0x04]);
    b.extend_from_slice(&[0x81, 0xEE, 0x00, 0x05]); // sub si, 1280

    // Check down: ah == 0x50 or al == 's'
    b.extend_from_slice(&[0x80, 0xFC, 0x50, 0x74, 0x04, 0x3C, b's', 0x75, 0x04]);
    b.extend_from_slice(&[0x81, 0xC6, 0x00, 0x05]); // add si, 1280

    // Spacebar cycles color: cmp al, ' '; jne +2; inc bl
    b.extend_from_slice(&[0x3C, b' ', 0x75, 0x02, 0xFE, 0xC3]);

    // Clamp SI between 0x0C00 (row ~10) and 0xE600 (row ~184)
    b.extend_from_slice(&[0x81, 0xFE, 0x00, 0x0C, 0x73, 0x03, 0xBE, 0x00, 0x0C]);
    b.extend_from_slice(&[0x81, 0xFE, 0x00, 0xE6, 0x76, 0x03, 0xBE, 0x00, 0xE6]);

    // jmp loop_start
    let jmp_rel = (loop_start as isize) - ((b.len() as isize) + 3);
    b.push(0xE9);
    b.extend_from_slice(&(jmp_rel as i16).to_le_bytes());

    let exit_off = b.len();
    b[je_exit_patch] = (exit_off - (je_exit_patch + 1)) as u8;
    // mov ax, 4C00h; int 21h
    b.extend_from_slice(&[0xB8, 0x00, 0x4C, 0xCD, 0x21]);
    b
}

// Bitmask constants for x86 flags
pub(crate) const CF: u32 = 1 << 0;
pub(crate) const PF: u32 = 1 << 2;
pub(crate) const AF: u32 = 1 << 4;
pub(crate) const ZF: u32 = 1 << 6;
pub(crate) const SF: u32 = 1 << 7;
pub(crate) const DF: u32 = 1 << 10;
pub(crate) const OF: u32 = 1 << 11;

#[derive(Clone, Debug)]
pub struct X87FpuState {
    pub st: [f64; 8],
    pub top: u8,
    pub status: u16,
    pub control: u16,
    pub tag: u16,
}

impl Default for X87FpuState {
    fn default() -> Self {
        Self {
            st: [0.0; 8],
            top: 0,
            status: 0,
            control: 0x037F,
            tag: 0xFFFF,
        }
    }
}

impl X87FpuState {
    #[inline]
    pub fn phys_idx(&self, i: usize) -> usize {
        ((self.top as usize).wrapping_add(i)) & 7
    }

    #[inline]
    pub fn fpu_get(&self, i: usize) -> f64 {
        self.st[self.phys_idx(i)]
    }

    #[inline]
    pub fn fpu_set(&mut self, i: usize, val: f64) {
        let p = self.phys_idx(i);
        self.st[p] = val;
        self.tag &= !(3u16 << (p * 2));
    }

    #[inline]
    pub fn fpu_push(&mut self, val: f64) {
        self.top = self.top.wrapping_sub(1) & 7;
        let p = self.top as usize;
        self.st[p] = val;
        self.tag &= !(3u16 << (p * 2));
        self.update_top_bits();
    }

    #[inline]
    pub fn fpu_pop(&mut self) -> f64 {
        let p = self.top as usize;
        let val = self.st[p];
        self.tag |= 3u16 << (p * 2);
        self.top = self.top.wrapping_add(1) & 7;
        self.update_top_bits();
        val
    }

    pub fn fpu_cmp(&mut self, a: f64, b: f64) {
        self.status &= !(0x4500);
        if a.is_nan() || b.is_nan() {
            self.status |= 0x4500;
        } else if a < b {
            self.status |= 0x0100;
        } else if (a - b).abs() == 0.0 {
            self.status |= 0x4000;
        }
    }

    #[inline]
    fn update_top_bits(&mut self) {
        self.status = (self.status & !0x3800) | (((self.top as u16) & 7) << 11);
    }
}

pub struct DosCpu {
    pub regs: [u32; 8], // 0:AX 1:CX 2:DX 3:BX 4:SP 5:BP 6:SI 7:DI
    pub eip: u32,
    pub eflags: u32,
    pub segs: [u16; 6], // 0:ES 1:CS 2:SS 3:DS 4:FS 5:GS
    pub mem: Vec<u8>,   // 1 MiB + 64 KiB HMA
    pub fpu: X87FpuState,
    pub mmx: [u64; 8],
    pub xmm: [[f32; 4]; 8],
    pub tsc: u64,
    pub cycles_exec: u64,
    pub smc_pages: [BalTrit64; 4], // 256 x 4KB pages = 1MB real mode
    pub smc_invalidations: u64,
    pub halted: bool,
    pub pmode_requested: bool,
    pub exit_code: Option<u8>,
    pub fault_msg: Option<String>,
    pub dta_seg: u16,
    pub dta_off: u16,
    pub key_queue: VecDeque<u16>,
    pub key_shift_flags: u8,
    pub last_scancode: u8,
    pub joy_buttons: u8,
    pub interactive_mode: bool,
    pub waiting_for_key: bool,
    pub stdout_capture: String,
    pub mouse_x: i16,
    pub mouse_y: i16,
    pub mouse_buttons: u16,
    pub vga_retrace: u8,
    pub vga_seq_idx: u8,
    pub vga_crtc_idx: u8,
    pub pit_latch: u16,
    pub dac_idx: usize,
    pub dac_comp: usize,
    pub next_free_para: u16,
}

impl Default for DosCpu {
    fn default() -> Self {
        Self::new()
    }
}

impl DosCpu {
    pub fn new() -> Self {
        Self {
            regs: [0; 8],
            eip: 0x0100,
            eflags: 0x0202,
            segs: [0x1000; 6],
            mem: vec![0u8; 1088 * 1024],
            fpu: X87FpuState::default(),
            mmx: [0; 8],
            xmm: [[1.0, 2.0, 3.0, 4.0]; 8],
            tsc: 0,
            cycles_exec: 0,
            smc_pages: [BalTrit64::ZERO; 4],
            smc_invalidations: 0,
            halted: false,
            pmode_requested: false,
            exit_code: None,
            fault_msg: None,
            dta_seg: 0x1000,
            dta_off: 0x0080,
            key_queue: VecDeque::new(),
            key_shift_flags: 0,
            last_scancode: 0,
            joy_buttons: 0,
            interactive_mode: false,
            waiting_for_key: false,
            stdout_capture: String::new(),
            mouse_x: 320,
            mouse_y: 200,
            mouse_buttons: 0,
            vga_retrace: 0,
            vga_seq_idx: 0,
            vga_crtc_idx: 0,
            pit_latch: 0xFFFF,
            dac_idx: 0,
            dac_comp: 0,
            next_free_para: 0x2000,
        }
    }

    #[inline]
    pub fn inject_dos_key(&mut self, bios_word: u16, scancode: u8, shift_bit: u8, pressed: bool) {
        if shift_bit != 0 {
            if pressed {
                self.key_shift_flags |= shift_bit;
            } else {
                self.key_shift_flags &= !shift_bit;
            }
            if self.mem.len() > 0x0417 {
                self.mem[0x0417] = self.key_shift_flags;
            }
        }
        self.last_scancode = if pressed { scancode } else { scancode | 0x80 };
        if pressed && bios_word != 0 {
            if self.key_queue.len() >= 32 {
                let _ = self.key_queue.pop_front();
            }
            self.key_queue.push_back(bios_word);
            self.waiting_for_key = false;
        } else if pressed && shift_bit != 0 {
            self.waiting_for_key = false;
        }
    }

    #[inline]
    pub fn phys(&self, seg: u16, off: u32) -> usize {
        ((((seg as usize) << 4) + (off as usize)) & 0xFFFFF).min(self.mem.len() - 1)
    }

    #[inline]
    pub fn r8(&self, r: usize) -> u8 {
        if r < 4 {
            (self.regs[r] & 0xFF) as u8
        } else {
            ((self.regs[r - 4] >> 8) & 0xFF) as u8
        }
    }

    #[inline]
    pub fn w8(&mut self, r: usize, v: u8) {
        if r < 4 {
            self.regs[r] = (self.regs[r] & !0xFF) | (v as u32);
        } else {
            let idx = r - 4;
            self.regs[idx] = (self.regs[idx] & !0xFF00) | ((v as u32) << 8);
        }
    }

    #[inline]
    pub fn r16(&self, r: usize) -> u16 {
        (self.regs[r & 7] & 0xFFFF) as u16
    }

    #[inline]
    pub fn w16(&mut self, r: usize, v: u16) {
        self.regs[r & 7] = (self.regs[r & 7] & !0xFFFF) | (v as u32);
    }

    #[inline]
    pub fn read_u8_phys(&self, addr: usize) -> u8 {
        self.mem.get(addr).copied().unwrap_or(0)
    }

    #[inline]
    pub fn read_u16_phys(&self, addr: usize) -> u16 {
        let lo = self.read_u8_phys(addr) as u16;
        let hi = self.read_u8_phys(addr + 1) as u16;
        lo | (hi << 8)
    }

    #[inline]
    pub fn read_u32_phys(&self, addr: usize) -> u32 {
        let b0 = self.read_u8_phys(addr) as u32;
        let b1 = self.read_u8_phys(addr + 1) as u32;
        let b2 = self.read_u8_phys(addr + 2) as u32;
        let b3 = self.read_u8_phys(addr + 3) as u32;
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }

    #[inline]
    pub fn write_u8_phys(&mut self, addr: usize, v: u8, vid: &mut DosVideoState, track_smc: bool) {
        if addr < self.mem.len() {
            self.mem[addr] = v;
        }
        if (0xA0000..0xB0000).contains(&addr) {
            let off = addr - 0xA0000;
            if off < vid.vram_8bit.len() {
                vid.vram_8bit[off] = v;
            }
        }
        if track_smc {
            let page = (addr >> 12) & 0xFF;
            let bank = page >> 6;
            let bit = 1u64 << (page & 63);
            if (self.smc_pages[bank].pos & bit) != 0 {
                self.smc_pages[bank].neg |= bit;
                self.smc_invalidations += 1;
            }
        }
    }

    #[inline]
    pub fn write_u16_phys(&mut self, addr: usize, v: u16, vid: &mut DosVideoState, track_smc: bool) {
        self.write_u8_phys(addr, (v & 0xFF) as u8, vid, track_smc);
        self.write_u8_phys(addr + 1, (v >> 8) as u8, vid, track_smc);
    }

    #[inline]
    pub fn write_u32_phys(&mut self, addr: usize, v: u32, vid: &mut DosVideoState, track_smc: bool) {
        for i in 0..4usize {
            self.write_u8_phys(addr + i, ((v >> (i * 8)) & 0xFF) as u8, vid, track_smc);
        }
    }

    fn setup_psp(&mut self, psp_seg: u16, cmd_tail: &str) {
        let base = (psp_seg as usize) << 4;
        self.mem[base] = 0xCD;
        self.mem[base + 1] = 0x20; // INT 20h
        let tb = cmd_tail.as_bytes();
        let len = tb.len().min(125);
        self.mem[base + 0x80] = len as u8;
        if len > 0 {
            self.mem[base + 0x81..base + 0x81 + len].copy_from_slice(&tb[..len]);
        }
        self.mem[base + 0x81 + len] = b'\r';
        self.dta_seg = psp_seg;
        self.dta_off = 0x0080;
    }

    pub fn load_com(&mut self, bytes: &[u8], cmd_tail: &str) -> Result<(), String> {
        if bytes.is_empty() || bytes.len() > 0xFEFF {
            return Err("invalid .COM image size".into());
        }
        let psp_seg = 0x1000u16;
        self.setup_psp(psp_seg, cmd_tail);
        let load_addr = self.phys(psp_seg, 0x0100);
        self.mem[load_addr..load_addr + bytes.len()].copy_from_slice(bytes);
        self.segs = [psp_seg; 6];
        self.eip = 0x0100;
        self.regs = [0; 8];
        self.regs[4] = 0xFFFE;
        self.write_u16_phys(self.phys(psp_seg, 0xFFFE), 0, &mut DosVideoState::default(), false);
        self.halted = false;
        self.pmode_requested = false;
        self.waiting_for_key = false;
        self.exit_code = None;
        self.fault_msg = None;
        self.stdout_capture.clear();
        self.next_free_para = 0x2200;
        Ok(())
    }

    pub fn load_mz_exe(&mut self, bytes: &[u8], cmd_tail: &str) -> Result<(), String> {
        if bytes.len() < 28 || (&bytes[..2] != b"MZ" && &bytes[..2] != b"ZM") {
            return Err("invalid MZ .EXE header".into());
        }
        let rd16 = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]);
        let cblp = rd16(2) as usize;
        let cp = rd16(4) as usize;
        let crlc = rd16(6) as usize;
        let cparhdr = rd16(8) as usize;
        let init_ss = rd16(14);
        let init_sp = rd16(16);
        let init_ip = rd16(20);
        let init_cs = rd16(22);
        let lfarlc = rd16(24) as usize;

        let hdr_bytes = cparhdr * 16;
        let total_img = if cp == 0 {
            bytes.len()
        } else {
            ((cp - 1) * 512 + if cblp == 0 { 512 } else { cblp }).min(bytes.len())
        };
        if hdr_bytes >= total_img {
            return Err("corrupt MZ .EXE header offsets".into());
        }
        let payload = &bytes[hdr_bytes..total_img];
        let psp_seg = 0x1000u16;
        let load_seg = psp_seg + 0x10;
        self.setup_psp(psp_seg, cmd_tail);
        let base = (load_seg as usize) << 4;
        if base + payload.len() >= self.mem.len() {
            return Err("MZ .EXE exceeds real-mode arena".into());
        }
        self.mem[base..base + payload.len()].copy_from_slice(payload);

        for ri in 0..crlc {
            let off = lfarlc + ri * 4;
            if off + 4 > bytes.len() {
                break;
            }
            let r_ip = rd16(off) as u32;
            let r_cs = rd16(off + 2);
            let paddr = self.phys(load_seg.wrapping_add(r_cs), r_ip);
            let old = self.read_u16_phys(paddr);
            let patched = old.wrapping_add(load_seg);
            self.mem[paddr] = (patched & 0xFF) as u8;
            self.mem[paddr + 1] = (patched >> 8) as u8;
        }

        self.segs[0] = psp_seg;
        self.segs[3] = psp_seg;
        self.segs[1] = load_seg.wrapping_add(init_cs);
        self.segs[2] = load_seg.wrapping_add(init_ss);
        self.eip = init_ip as u32;
        self.regs = [0; 8];
        self.regs[4] = init_sp as u32;
        self.halted = false;
        self.pmode_requested = false;
        self.waiting_for_key = false;
        self.exit_code = None;
        self.fault_msg = None;
        self.stdout_capture.clear();
        let paras = payload.len().div_ceil(16).min(u16::MAX as usize) as u16;
        self.next_free_para = load_seg.saturating_add(paras).saturating_add(0x200);
        Ok(())
    }

    pub fn load_program(&mut self, bytes: &[u8], cmd_tail: &str) -> Result<(), String> {
        if bytes.len() >= 2 && (&bytes[..2] == b"MZ" || &bytes[..2] == b"ZM") {
            self.load_mz_exe(bytes, cmd_tail)
        } else {
            self.load_com(bytes, cmd_tail)
        }
    }

    #[inline]
    pub(crate) fn fetch_u8(&mut self) -> u8 {
        let p = self.phys(self.segs[1], self.eip);
        self.eip = self.eip.wrapping_add(1) & 0xFFFF;
        self.read_u8_phys(p)
    }

    #[inline]
    pub(crate) fn fetch_u16(&mut self) -> u16 {
        let lo = self.fetch_u8() as u16;
        let hi = self.fetch_u8() as u16;
        lo | (hi << 8)
    }

    #[inline]
    pub(crate) fn fetch_u32(&mut self) -> u32 {
        let lo = self.fetch_u16() as u32;
        let hi = self.fetch_u16() as u32;
        lo | (hi << 16)
    }

    pub(crate) fn push16(&mut self, v: u16, vid: &mut DosVideoState) {
        let sp = self.r16(4).wrapping_sub(2);
        self.w16(4, sp);
        let addr = self.phys(self.segs[2], sp as u32);
        self.write_u16_phys(addr, v, vid, false);
    }

    pub(crate) fn pop16(&mut self) -> u16 {
        let sp = self.r16(4);
        let addr = self.phys(self.segs[2], sp as u32);
        self.w16(4, sp.wrapping_add(2));
        self.read_u16_phys(addr)
    }

    pub(crate) fn set_szp8(&mut self, res: u8) {
        let mut f = self.eflags & !(ZF | SF | PF);
        if res == 0 { f |= ZF; }
        if (res & 0x80) != 0 { f |= SF; }
        if res.count_ones() % 2 == 0 { f |= PF; }
        self.eflags = f;
    }

    pub(crate) fn set_szp16(&mut self, res: u16) {
        let mut f = self.eflags & !(ZF | SF | PF);
        if res == 0 { f |= ZF; }
        if (res & 0x8000) != 0 { f |= SF; }
        if (res as u8).count_ones() % 2 == 0 { f |= PF; }
        self.eflags = f;
    }

    pub(crate) fn alu16(&mut self, op: u8, a: u16, b: u16) -> (u16, bool) {
        let cin = ((self.eflags & CF) != 0) as u32;
        let (res, cf, of, wb) = match op {
            0 => {
                let s = (a as u32) + (b as u32);
                let r = s as u16;
                (r, s > 0xFFFF, ((!(a ^ b) & (a ^ r)) & 0x8000) != 0, true)
            }
            1 => (a | b, false, false, true),
            2 => {
                let s = (a as u32) + (b as u32) + cin;
                let r = s as u16;
                (r, s > 0xFFFF, ((!(a ^ b) & (a ^ r)) & 0x8000) != 0, true)
            }
            3 => {
                let b_tot = (b as u32) + cin;
                let r = a.wrapping_sub(b_tot as u16);
                (r, (a as u32) < b_tot, (((a ^ b) & (a ^ r)) & 0x8000) != 0, true)
            }
            4 => (a & b, false, false, true),
            5 | 7 => {
                let r = a.wrapping_sub(b);
                (r, a < b, (((a ^ b) & (a ^ r)) & 0x8000) != 0, op == 5)
            }
            _ => (a ^ b, false, false, true),
        };
        self.set_szp16(res);
        self.eflags = (self.eflags & !(CF | OF)) | if cf { CF } else { 0 } | if of { OF } else { 0 };
        (res, wb)
    }

    pub(crate) fn alu8(&mut self, op: u8, a: u8, b: u8) -> (u8, bool) {
        let cin = ((self.eflags & CF) != 0) as u16;
        let (res, cf, of, wb) = match op {
            0 => {
                let s = (a as u16) + (b as u16);
                let r = s as u8;
                (r, s > 0xFF, ((!(a ^ b) & (a ^ r)) & 0x80) != 0, true)
            }
            1 => (a | b, false, false, true),
            2 => {
                let s = (a as u16) + (b as u16) + cin;
                let r = s as u8;
                (r, s > 0xFF, ((!(a ^ b) & (a ^ r)) & 0x80) != 0, true)
            }
            3 => {
                let b_tot = (b as u16) + cin;
                let r = a.wrapping_sub(b_tot as u8);
                (r, (a as u16) < b_tot, (((a ^ b) & (a ^ r)) & 0x80) != 0, true)
            }
            4 => (a & b, false, false, true),
            5 | 7 => {
                let r = a.wrapping_sub(b);
                (r, a < b, (((a ^ b) & (a ^ r)) & 0x80) != 0, op == 5)
            }
            _ => (a ^ b, false, false, true),
        };
        self.set_szp8(res);
        self.eflags = (self.eflags & !(CF | OF)) | if cf { CF } else { 0 } | if of { OF } else { 0 };
        (res, wb)
    }

    pub(crate) fn eval_cc(&self, cc: u8) -> bool {
        let cf = (self.eflags & CF) != 0;
        let pf = (self.eflags & PF) != 0;
        let zf = (self.eflags & ZF) != 0;
        let sf = (self.eflags & SF) != 0;
        let of = (self.eflags & OF) != 0;
        match cc & 15 {
            0 => of,
            1 => !of,
            2 => cf,
            3 => !cf,
            4 => zf,
            5 => !zf,
            6 => cf || zf,
            7 => !cf && !zf,
            8 => sf,
            9 => !sf,
            10 => pf,
            11 => !pf,
            12 => sf != of,
            13 => sf == of,
            14 => zf || (sf != of),
            _ => !zf && (sf == of),
        }
    }

    pub(crate) fn decode_rm_offset(&mut self, modrm: u8, seg_override: Option<usize>) -> (Option<usize>, u16, usize) {
        let md = (modrm >> 6) & 3;
        let rm = (modrm & 7) as usize;
        if md == 3 {
            return (Some(rm), 0, 3);
        }
        let mut def_seg = 3usize;
        let base_off: u16 = if md == 0 && rm == 6 {
            self.fetch_u16()
        } else {
            let b = match rm {
                0 => self.r16(3).wrapping_add(self.r16(6)),
                1 => self.r16(3).wrapping_add(self.r16(7)),
                2 => { def_seg = 2; self.r16(5).wrapping_add(self.r16(6)) }
                3 => { def_seg = 2; self.r16(5).wrapping_add(self.r16(7)) }
                4 => self.r16(6),
                5 => self.r16(7),
                6 => { def_seg = 2; self.r16(5) }
                _ => self.r16(3),
            };
            let disp: u16 = match md {
                1 => (self.fetch_u8() as i8 as i16) as u16,
                2 => self.fetch_u16(),
                _ => 0,
            };
            b.wrapping_add(disp)
        };
        let seg_i = seg_override.unwrap_or(def_seg);
        (None, base_off, seg_i)
    }

    pub(crate) fn decode_rm_addr(&mut self, modrm: u8, seg_override: Option<usize>) -> (Option<usize>, Option<usize>) {
        let (reg, off, seg_i) = self.decode_rm_offset(modrm, seg_override);
        if reg.is_some() {
            (reg, None)
        } else {
            (None, Some(self.phys(self.segs[seg_i], off as u32)))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_interrupt(
        &mut self,
        vec: u8,
        vfs: &mut DosVfs,
        vid: &mut DosVideoState,
        cfg: &DosConfig,
        plan: &DosResourcePlan,
        pool: &ParallelPool,
    ) {
        match vec {
            0x20 => {
                self.exit_code = Some(0);
                self.halted = true;
            }
            0x21 => self.int21_dos(vfs, vid, cfg),
            0x10 => self.int10_video(vid, cfg, pool),
            0x11 => {
                // BIOS Equipment Word: FPU + VGA + mouse + gameport + floppy
                self.w16(0, 0x4427);
            }
            0x12 => {
                // Conventional memory size in KB
                self.w16(0, 640);
            }
            0x14 => {
                // Serial I/O status: ready
                self.w16(0, 0x6000);
            }
            0x15 => {
                let ah = self.r8(4);
                let ax = self.r16(0);
                if ah == 0x88 {
                    let ext_kb = (cfg.xms_mb * 1024).min(65535) as u16;
                    self.w16(0, ext_kb);
                    self.eflags &= !CF;
                } else if ax == 0xE801 {
                    let mb = cfg.xms_mb.saturating_sub(16);
                    self.w16(0, 15 * 1024);
                    self.w16(3, (mb * 16) as u16);
                    self.w16(1, 15 * 1024);
                    self.w16(2, (mb * 16) as u16);
                    self.eflags &= !CF;
                } else if ah == 0xC0 {
                    self.w8(4, 0x86);
                    self.eflags |= CF;
                } else if ah == 0x86 {
                    self.eflags &= !CF;
                }
            }
            0x17 => {
                // Printer status: ready
                self.w8(4, 0x90);
            }
            0x16 => {
                let ah = self.r8(4);
                if ah == 0x00 || ah == 0x10 {
                    if let Some(k) = self.key_queue.pop_front() {
                        self.w16(0, k);
                    } else if self.interactive_mode {
                        self.eip = self.eip.wrapping_sub(2) & 0xFFFF;
                        self.waiting_for_key = true;
                    } else {
                        self.w16(0, 0x1C0D);
                    }
                } else if ah == 0x01 || ah == 0x11 {
                    if let Some(&k) = self.key_queue.front() {
                        self.w16(0, k);
                        self.eflags &= !ZF;
                    } else {
                        self.eflags |= ZF;
                    }
                } else if ah == 0x02 || ah == 0x12 {
                    self.w8(0, self.key_shift_flags);
                }
            }
            0x1A => {
                let ticks = (self.cycles_exec / 18) as u32;
                self.w16(1, (ticks >> 16) as u16);
                self.w16(2, (ticks & 0xFFFF) as u16);
                self.w8(0, 0);
            }
            0x2F => {
                // XMS 3.0, MSCDEX CD-ROM, DPMI detection, idle release
                let ax = self.r16(0);
                if ax == 0x4300 {
                    self.w8(0, 0x80);
                } else if ax == 0x1687 && cfg.dpmi {
                    self.pmode_requested = true;
                    self.w16(0, 0);
                    self.w16(3, 0x0109);
                } else if ax == 0x1500 {
                    let cd_idx = vfs.mounts.iter().find_map(|(&d, m)| match m {
                        DosMount::DiskImage { .. } => Some((d as u8).saturating_sub(b'A') as u16),
                        _ => None,
                    });
                    if let Some(c) = cd_idx {
                        self.w16(3, 1);
                        self.w16(1, c);
                    } else {
                        self.w16(3, 0);
                    }
                } else if ax == 0x150B {
                    let has_cd = vfs.mounts.values().any(|m| matches!(m, DosMount::DiskImage { .. }));
                    self.w16(0, if has_cd { 0xADAD } else { 0 });
                    self.w16(3, 0xADAD);
                } else if ax == 0x1680 {
                    self.w8(0, 0);
                }
            }
            0x33 => {
                let ax = self.r16(0);
                match ax {
                    0x0000 | 0x0021 => {
                        self.w16(0, 0xFFFF);
                        self.w16(3, 3);
                    }
                    0x0001 | 0x0002 | 0x0007 | 0x0008 | 0x000C => {}
                    0x0003 => {
                        self.w16(3, self.mouse_buttons);
                        self.w16(1, self.mouse_x as u16);
                        self.w16(2, self.mouse_y as u16);
                    }
                    0x0004 => {
                        self.mouse_x = self.r16(1) as i16;
                        self.mouse_y = self.r16(2) as i16;
                    }
                    0x000B => {
                        self.w16(1, 0);
                        self.w16(2, 0);
                    }
                    _ => {}
                }
            }
            0x67 => {
                self.w8(4, if cfg.ems_mb > 0 { 0 } else { 0x84 });
                if self.r8(4) == 0 {
                    self.w16(3, 0xE000);
                }
            }
            0x7F => {
                // HyperDOS 4+ 3dfx / HyperSAT status bridge
                if cfg.tdfx_enabled {
                    self.w16(0, if plan.sat_ok { 0x3DF2 } else { 0x3DF0 });
                    self.w16(3, cfg.tdfx_vram_mb as u16);
                } else {
                    self.w16(0, 0);
                }
            }
            _ => {}
        }
    }

    fn int10_video(&mut self, vid: &mut DosVideoState, cfg: &DosConfig, pool: &ParallelPool) {
        let ah = self.r8(4);
        let ax = self.r16(0);
        match ah {
            0x00 => {
                let al = ax & 0x7F;
                match al {
                    0x13 => vid.set_mode(DosVideoMode::Mode13h),
                    0x03 | 0x02 => vid.set_mode(DosVideoMode::Text80x25),
                    _ => vid.set_mode(DosVideoMode::ModeX),
                }
            }
            0x01 => {} // Set cursor shape
            0x02 => {
                let dl = self.r8(2) as usize;
                let dh = self.r8(6) as usize;
                vid.cursor_x = dl.min(79);
                vid.cursor_y = dh.min(24);
            }
            0x03 => {
                self.w8(2, vid.cursor_x as u8);
                self.w8(6, vid.cursor_y as u8);
                self.w16(1, 0x0607);
            }
            0x05 => {} // Active display page
            0x06 | 0x07 => {
                let lines = self.r8(0) as usize;
                let attr = (self.r8(7) as u16) << 8;
                let top = (self.r8(5) as usize).min(24);
                let left = (self.r8(1) as usize).min(79);
                let bot = (self.r8(6) as usize).min(24);
                let right = (self.r8(2) as usize).min(79);
                let blank = attr | (b' ' as u16);
                if lines == 0 {
                    for r in top..=bot {
                        for c in left..=right {
                            vid.text_buf[r * 80 + c] = blank;
                        }
                    }
                } else if ah == 0x06 {
                    for r in top..=bot {
                        for c in left..=right {
                            vid.text_buf[r * 80 + c] = if r + lines <= bot { vid.text_buf[(r + lines) * 80 + c] } else { blank };
                        }
                    }
                } else {
                    for r in (top..=bot).rev() {
                        for c in left..=right {
                            vid.text_buf[r * 80 + c] = if r >= top + lines { vid.text_buf[(r - lines) * 80 + c] } else { blank };
                        }
                    }
                }
            }
            0x08 => {
                let cell = vid.text_buf[vid.cursor_y.min(24) * 80 + vid.cursor_x.min(79)];
                self.w8(0, (cell & 0xFF) as u8);
                self.w8(4, (cell >> 8) as u8);
            }
            0x09 | 0x0A => {
                let ch = self.r8(0);
                let attr = if ah == 0x09 { self.r8(3) } else { vid.cur_attr };
                let cnt = (self.r16(1) as usize).min(2000);
                let base = vid.cursor_y.min(24) * 80 + vid.cursor_x.min(79);
                for i in 0..cnt {
                    if base + i < vid.text_buf.len() {
                        vid.text_buf[base + i] = ((attr as u16) << 8) | (ch as u16);
                    }
                }
            }
            0x0C => {
                let x = self.r16(1) as usize;
                let y = self.r16(2) as usize;
                let c = self.r8(0);
                if x < 320 && y < 200 {
                    vid.vram_8bit[y * 320 + x] = c;
                }
            }
            0x0D => {
                let x = self.r16(1) as usize;
                let y = self.r16(2) as usize;
                let c = if x < 320 && y < 200 { vid.vram_8bit[y * 320 + x] } else { 0 };
                self.w8(0, c);
            }
            0x0E => {
                let ch = self.r8(0);
                vid.put_char_tty(ch);
                self.stdout_capture.push(ch as char);
            }
            0x0F => {
                self.w8(0, if matches!(vid.mode, DosVideoMode::Mode13h) { 0x13 } else { 0x03 });
                self.w8(4, 80);
                self.w8(7, 0);
            }
            0x10 => {
                let al = self.r8(0);
                if al == 0x10 {
                    let idx = (self.r16(3) as usize) & 0xFF;
                    vid.palette[idx] = [self.r8(6).wrapping_mul(4), self.r8(5).wrapping_mul(4), self.r8(1).wrapping_mul(4)];
                } else if al == 0x12 {
                    let start = self.r16(3) as usize;
                    let cnt = (self.r16(1) as usize).min(256);
                    let es = self.segs[0];
                    let dx = self.r16(2) as u32;
                    for i in 0..cnt {
                        let idx = (start + i) & 0xFF;
                        let p = self.phys(es, dx + (i * 3) as u32);
                        vid.palette[idx] = [
                            self.read_u8_phys(p).wrapping_mul(4),
                            self.read_u8_phys(p + 1).wrapping_mul(4),
                            self.read_u8_phys(p + 2).wrapping_mul(4),
                        ];
                    }
                }
            }
            0x12 => {
                if self.r8(3) == 0x10 {
                    self.w8(7, 0); // Color mode
                    self.w8(3, 3); // 256 KB VGA
                    self.w16(1, 0x0009);
                }
            }
            0x1A => {
                if self.r8(0) == 0x00 {
                    self.w8(0, 0x1A);
                    self.w16(3, 0x0008); // VGA w/ color analog display
                }
            }
            0x1B => self.w8(0, 0x1B),
            0x4F => {
                // VESA VBE 2.0/3.0
                self.w16(0, 0x004F);
                if ax == 0x4F02 {
                    let w = cfg.vbe_width.max(640) as usize;
                    let h = cfg.vbe_height.max(400) as usize;
                    vid.render_vbe_showcase(0.1, w, h);
                } else if ax == 0x4FFF && cfg.tdfx_enabled {
                    let w = (320 * cfg.tdfx_resolution_scale.max(1)) as usize;
                    let h = (240 * cfg.tdfx_resolution_scale.max(1)) as usize;
                    vid.render_3dfx_voodoo_scene(pool, 0.25, cfg, w, h);
                }
            }
            _ => {}
        }
    }

    fn int21_dos(&mut self, vfs: &mut DosVfs, vid: &mut DosVideoState, cfg: &DosConfig) {
        let ah = self.r8(4);
        match ah {
            0x01 | 0x07 | 0x08 => {
                if let Some(k) = self.key_queue.pop_front() {
                    let ch = (k & 0xFF) as u8;
                    if ah == 0x01 {
                        vid.put_char_tty(ch);
                        self.stdout_capture.push(ch as char);
                    }
                    self.w8(0, ch);
                } else if self.interactive_mode {
                    self.eip = self.eip.wrapping_sub(2) & 0xFFFF;
                    self.waiting_for_key = true;
                } else {
                    self.w8(0, 0x0D);
                }
            }
            0x02 => {
                let ch = self.r8(2);
                vid.put_char_tty(ch);
                self.stdout_capture.push(ch as char);
                self.w8(0, ch);
            }
            0x06 => {
                let dl = self.r8(2);
                if dl == 0xFF {
                    if let Some(k) = self.key_queue.pop_front() {
                        self.w8(0, (k & 0xFF) as u8);
                        self.eflags &= !ZF;
                    } else {
                        self.w8(0, 0);
                        self.eflags |= ZF;
                    }
                } else {
                    vid.put_char_tty(dl);
                    self.stdout_capture.push(dl as char);
                    self.w8(0, dl);
                }
            }
            0x0B => {
                self.w8(0, if self.key_queue.is_empty() { 0x00 } else { 0xFF });
            }
            0x0E => {
                let drv = ((b'A') + self.r8(2).min(25)) as char;
                if vfs.mounts.contains_key(&drv) {
                    vfs.cur_drive = drv;
                }
                self.w8(0, 26);
            }
            0x09 => {
                let mut off = self.r16(2) as u32;
                let ds = self.segs[3];
                for _ in 0..4096 {
                    let b = self.read_u8_phys(self.phys(ds, off));
                    if b == b'$' {
                        break;
                    }
                    vid.put_char_tty(b);
                    self.stdout_capture.push(b as char);
                    off = off.wrapping_add(1);
                }
            }
            0x19 => self.w8(0, (vfs.cur_drive as u8).saturating_sub(b'A')),
            0x1A => {
                self.dta_seg = self.segs[3];
                self.dta_off = self.r16(2);
            }
            0x25 => {
                let ivt = (self.r8(0) as usize) * 4;
                let dx = self.r16(2);
                let ds = self.segs[3];
                self.mem[ivt..ivt + 2].copy_from_slice(&dx.to_le_bytes());
                self.mem[ivt + 2..ivt + 4].copy_from_slice(&ds.to_le_bytes());
            }
            0x2A => {
                self.w16(1, 1996);
                self.w8(6, 12);
                self.w8(2, 12);
                self.w8(0, 4);
            }
            0x2C => {
                self.w8(5, 18);
                self.w8(1, 30);
                self.w8(6, (self.cycles_exec % 60) as u8);
                self.w8(2, 0);
            }
            0x30 => {
                // Report configured DOS version (supports VER SET)
                let (maj, min) = cfg
                    .dos_version
                    .split_once('.')
                    .map(|(a, b)| (a.parse::<u8>().unwrap_or(4), b.parse::<u8>().unwrap_or(10)))
                    .unwrap_or((4, 10));
                self.w8(0, maj);
                self.w8(4, min);
                self.w16(3, 0xFF00);
            }
            0x35 => {
                let ivt = (self.r8(0) as usize) * 4;
                let off = u16::from_le_bytes([self.mem[ivt], self.mem[ivt + 1]]);
                let seg = u16::from_le_bytes([self.mem[ivt + 2], self.mem[ivt + 3]]);
                self.w16(3, off);
                self.segs[0] = seg;
            }
            0x3B => {
                let path = self.read_asciiz(self.segs[3], self.r16(2) as u32);
                match vfs.resolve_dos_path(&path) {
                    Ok((d, rel)) => {
                        vfs.cur_drive = d;
                        vfs.cur_dirs.insert(d, rel);
                        self.eflags &= !CF;
                    }
                    Err(_) => {
                        self.w16(0, 3);
                        self.eflags |= CF;
                    }
                }
            }
            0x33 => {
                let al = self.r8(0);
                match al {
                    0x00 => self.w8(2, vfs.dos_break as u8),
                    0x01 => vfs.dos_break = self.r8(2) != 0,
                    0x05 => self.w8(2, 3), // Boot drive C:
                    0x06 => {
                        self.w16(3, (10 << 8) | 4);
                        self.w16(2, 0x1000);
                    }
                    _ => {}
                }
            }
            0x3C | 0x3D => {
                let path = self.read_asciiz(self.segs[3], self.r16(2) as u32);
                let create_trunc = ah == 0x3C;
                let writable = create_trunc || (self.r8(0) & 3) != 0;
                match vfs.open_handle(&path, create_trunc, writable) {
                    Ok(h) => {
                        self.w16(0, h);
                        self.eflags &= !CF;
                    }
                    Err(_) => {
                        self.w16(0, 2);
                        self.eflags |= CF;
                    }
                }
            }
            0x3E => {
                let h = self.r16(3);
                if vfs.close_handle(h).is_ok() {
                    self.eflags &= !CF;
                } else {
                    self.w16(0, 6);
                    self.eflags |= CF;
                }
            }
            0x3F => {
                let h = self.r16(3);
                let cnt = self.r16(1) as usize;
                let ds = self.segs[3];
                let dx = self.r16(2) as u32;
                let mut tmp = Vec::new();
                if let Some(fh) = vfs.handles.get_mut(&h) {
                    let avail = fh.data.len().saturating_sub(fh.pos).min(cnt);
                    tmp.extend_from_slice(&fh.data[fh.pos..fh.pos + avail]);
                    fh.pos += avail;
                } else {
                    self.w16(0, 6);
                    self.eflags |= CF;
                    return;
                }
                for (i, &b) in tmp.iter().enumerate() {
                    let p = self.phys(ds, dx + i as u32);
                    self.write_u8_phys(p, b, vid, cfg.smc_trit64);
                }
                self.w16(0, tmp.len() as u16);
                self.eflags &= !CF;
            }
            0x40 => {
                let h = self.r16(3);
                let cnt = self.r16(1) as usize;
                let ds = self.segs[3];
                let dx = self.r16(2) as u32;
                if h == 1 || h == 2 {
                    for i in 0..cnt {
                        let ch = self.read_u8_phys(self.phys(ds, dx + i as u32));
                        vid.put_char_tty(ch);
                        self.stdout_capture.push(ch as char);
                    }
                    self.w16(0, cnt as u16);
                    self.eflags &= !CF;
                } else {
                    let mut buf = Vec::with_capacity(cnt);
                    for i in 0..cnt {
                        buf.push(self.read_u8_phys(self.phys(ds, dx + i as u32)));
                    }
                    if let Some(fh) = vfs.handles.get_mut(&h) {
                        if fh.pos + cnt > fh.data.len() {
                            fh.data.resize(fh.pos + cnt, 0);
                        }
                        fh.data[fh.pos..fh.pos + cnt].copy_from_slice(&buf);
                        fh.pos += cnt;
                        fh.dirty = true;
                        self.w16(0, cnt as u16);
                        self.eflags &= !CF;
                    } else {
                        self.eflags |= CF;
                    }
                }
            }
            0x42 => {
                let h = self.r16(3);
                let origin = self.r8(0);
                let disp = (((self.r16(1) as u32) << 16) | (self.r16(2) as u32)) as i32;
                if let Some(fh) = vfs.handles.get_mut(&h) {
                    let base = match origin {
                        0 => 0i64,
                        1 => fh.pos as i64,
                        _ => fh.data.len() as i64,
                    };
                    let new_pos = (base + disp as i64).max(0) as usize;
                    fh.pos = new_pos.min(fh.data.len());
                    self.w16(2, ((fh.pos as u32) >> 16) as u16);
                    self.w16(0, (fh.pos as u32 & 0xFFFF) as u16);
                    self.eflags &= !CF;
                } else {
                    self.w16(0, 6);
                    self.eflags |= CF;
                }
            }
            0x47 => {
                let drv_idx = self.r8(2);
                let drv = if drv_idx == 0 { vfs.cur_drive } else { (b'A' + drv_idx.saturating_sub(1).min(25)) as char };
                let dir_s = vfs.cur_dirs.get(&drv).cloned().unwrap_or_default().replace('/', "\\");
                let mut si = self.r16(6) as u32;
                let ds = self.segs[3];
                for &byte in dir_s.as_bytes().iter().take(63) {
                    let p = self.phys(ds, si);
                    self.mem[p] = byte;
                    si += 1;
                }
                let zp = self.phys(ds, si);
                self.mem[zp] = 0;
                self.eflags &= !CF;
            }
            0x48 => {
                let paras = self.r16(3);
                if self.next_free_para.saturating_add(paras) < 0x9FFF {
                    self.w16(0, self.next_free_para);
                    self.next_free_para = self.next_free_para.saturating_add(paras + 1);
                    self.eflags &= !CF;
                } else {
                    self.w16(0, 8);
                    self.w16(3, 0x9FFFusize.saturating_sub(self.next_free_para as usize) as u16);
                    self.eflags |= CF;
                }
            }
            0x49 | 0x4A => {
                self.eflags &= !CF;
            }
            0x51 | 0x62 => {
                self.w16(3, 0x1000);
            }
            0x4C => {
                let code = self.r8(0);
                vfs.last_child_exit = code as u16;
                self.exit_code = Some(code);
                self.halted = true;
            }
            0x4E => {
                let spec = self.read_asciiz(self.segs[3], self.r16(2) as u32);
                let (dir_spec, pat) = match spec.rsplit_once(['/', '\\']) {
                    Some((d, p)) => (if d.is_empty() { "\\" } else { d }, p),
                    None => ("", spec.as_str()),
                };
                let pat = if pat.is_empty() { "*.*" } else { pat };
                if let Ok(items) = vfs.list_dir(dir_spec) {
                    let filtered: Vec<DosDirItem> = items
                        .into_iter()
                        .filter(|it| wildcard_match(pat, &it.name))
                        .collect();
                    vfs.find_results = filtered;
                    vfs.find_cursor = 0;
                    if let Some(first) = vfs.find_results.first().cloned() {
                        self.write_dta_find(&first);
                        self.eflags &= !CF;
                    } else {
                        self.w16(0, 18);
                        self.eflags |= CF;
                    }
                } else {
                    self.w16(0, 3);
                    self.eflags |= CF;
                }
            }
            0x4F => {
                vfs.find_cursor += 1;
                if let Some(item) = vfs.find_results.get(vfs.find_cursor).cloned() {
                    self.write_dta_find(&item);
                    self.eflags &= !CF;
                } else {
                    self.w16(0, 18);
                    self.eflags |= CF;
                }
            }
            _ => self.dos_int21_ext(ah, vfs, vid, cfg),
        }
    }

    fn dos_int21_ext(&mut self, ah: u8, vfs: &mut DosVfs, vid: &mut DosVideoState, cfg: &DosConfig) {
        match ah {
            0x0A => {
                let base = self.phys(self.segs[3], self.r16(2) as u32);
                let max_c = self.read_u8_phys(base).max(1) as usize;
                let mut written = 0u8;
                while (written as usize) + 1 < max_c {
                    let Some(k) = self.key_queue.pop_front() else { break; };
                    let ch = (k & 0xFF) as u8;
                    if ch == b'\r' {
                        break;
                    }
                    self.write_u8_phys(base + 2 + written as usize, ch, vid, cfg.smc_trit64);
                    written += 1;
                }
                self.write_u8_phys(base + 1, written, vid, cfg.smc_trit64);
                self.write_u8_phys(base + 2 + written as usize, b'\r', vid, cfg.smc_trit64);
            }
            0x0C => {
                let sub = self.r8(0);
                self.key_queue.clear();
                if matches!(sub, 0x01 | 0x06 | 0x07 | 0x08 | 0x0A) {
                    self.w8(4, sub);
                    self.int21_dos(vfs, vid, cfg);
                }
            }
            0x0D => {} // Disk reset
            0x1B | 0x1C => {
                self.w8(0, 8);
                self.w16(1, 512);
                self.w16(2, 65535);
            }
            0x2B | 0x2D => self.w8(0, 0),
            0x2F => {
                self.segs[0] = self.dta_seg;
                self.w16(3, self.dta_off);
            }
            0x36 => {
                self.w16(0, 8);
                self.w16(3, 65535);
                self.w16(1, 512);
                self.w16(2, 65535);
            }
            0x38 => {
                let buf = self.phys(self.segs[3], self.r16(2) as u32);
                self.write_u16_phys(buf, 0, vid, cfg.smc_trit64);
                self.write_u8_phys(buf + 2, b'$', vid, cfg.smc_trit64);
                self.w16(3, 1);
                self.eflags &= !CF;
            }
            0x39 => {
                let p = self.read_asciiz(self.segs[3], self.r16(2) as u32);
                if vfs.mkdir(&p).is_ok() { self.eflags &= !CF; } else { self.w16(0, 5); self.eflags |= CF; }
            }
            0x3A => {
                let p = self.read_asciiz(self.segs[3], self.r16(2) as u32);
                if vfs.rmdir(&p, false).is_ok() { self.eflags &= !CF; } else { self.w16(0, 5); self.eflags |= CF; }
            }
            0x41 => {
                let p = self.read_asciiz(self.segs[3], self.r16(2) as u32);
                if vfs.delete_file(&p).is_ok() { self.eflags &= !CF; } else { self.w16(0, 2); self.eflags |= CF; }
            }
            0x43 => {
                let p = self.read_asciiz(self.segs[3], self.r16(2) as u32);
                if self.r8(0) == 0 {
                    if vfs.is_dir(&p) {
                        self.w16(1, 0x0010);
                        self.eflags &= !CF;
                    } else if vfs.exists(&p) {
                        self.w16(1, 0x0020);
                        self.eflags &= !CF;
                    } else {
                        self.w16(0, 2);
                        self.eflags |= CF;
                    }
                } else {
                    self.eflags &= !CF;
                }
            }
            0x44 => {
                let al = self.r8(0);
                let h = self.r16(3);
                match al {
                    0x00 => {
                        self.w16(2, if h <= 4 { 0x80D3 } else { 0x0002 });
                        self.eflags &= !CF;
                    }
                    0x01 | 0x06 | 0x07 => {
                        self.w8(0, 0xFF);
                        self.eflags &= !CF;
                    }
                    0x08 => {
                        self.w16(0, 1); // Non-removable fixed disk
                        self.eflags &= !CF;
                    }
                    _ => self.eflags &= !CF,
                }
            }
            0x45 | 0x46 => {
                let src_h = self.r16(3);
                if let Some(cloned) = vfs.handles.get(&src_h).cloned() {
                    let target = if ah == 0x45 {
                        let id = vfs.next_handle;
                        vfs.next_handle = vfs.next_handle.saturating_add(1).max(5);
                        id
                    } else {
                        self.r16(1)
                    };
                    vfs.handles.insert(target, cloned);
                    self.w16(0, target);
                    self.eflags &= !CF;
                } else {
                    self.w16(0, 6);
                    self.eflags |= CF;
                }
            }
            0x4D => self.w16(0, vfs.last_child_exit),
            0x56 => {
                let src = self.read_asciiz(self.segs[3], self.r16(2) as u32);
                let dst = self.read_asciiz(self.segs[0], self.r16(7) as u32);
                if vfs.rename_file(&src, &dst).is_ok() { self.eflags &= !CF; } else { self.w16(0, 2); self.eflags |= CF; }
            }
            0x57 => {
                if self.r8(0) == 0 {
                    self.w16(1, 0x4800);
                    self.w16(2, 0x218C);
                }
                self.eflags &= !CF;
            }
            0x58 => {
                if self.r8(0) == 0 { self.w16(0, vfs.alloc_strategy as u16); } else if self.r8(0) == 1 { vfs.alloc_strategy = self.r8(3); }
                self.eflags &= !CF;
            }
            0x5A | 0x5B => {
                let dir_p = self.read_asciiz(self.segs[3], self.r16(2) as u32);
                let target = if ah == 0x5A {
                    format!("{}\\TMP{:04}.$$$", dir_p.trim_end_matches(['\\', '/']), self.cycles_exec % 9999)
                } else {
                    if vfs.exists(&dir_p) {
                        self.w16(0, 80);
                        self.eflags |= CF;
                        return;
                    }
                    dir_p
                };
                match vfs.open_handle(&target, true, true) {
                    Ok(h) => { self.w16(0, h); self.eflags &= !CF; }
                    Err(_) => { self.w16(0, 5); self.eflags |= CF; }
                }
            }
            0x60 => {
                let src = self.read_asciiz(self.segs[3], self.r16(6) as u32);
                match vfs.resolve_dos_path(&src) {
                    Ok((d, rel)) => {
                        let canon = format!("{}:\\{}", d, rel.replace('/', "\\").to_ascii_uppercase());
                        let mut di = self.r16(7) as u32;
                        let es = self.segs[0];
                        for &b in canon.as_bytes().iter().take(126) {
                            let p = self.phys(es, di);
                            self.write_u8_phys(p, b, vid, cfg.smc_trit64);
                            di += 1;
                        }
                        let zp = self.phys(es, di);
                        self.write_u8_phys(zp, 0, vid, cfg.smc_trit64);
                        self.eflags &= !CF;
                    }
                    Err(_) => { self.w16(0, 3); self.eflags |= CF; }
                }
            }
            0x66 => {
                self.w16(3, 437);
                self.w16(2, 437);
                self.eflags &= !CF;
            }
            0x68 => self.eflags &= !CF,
            _ => {}
        }
    }

    fn write_dta_find(&mut self, item: &DosDirItem) {
        let base = self.phys(self.dta_seg, self.dta_off as u32);
        self.mem[base + 21] = if item.is_dir { 0x10 } else { 0x20 };
        let sb = (item.size as u32).to_le_bytes();
        self.mem[base + 26..base + 30].copy_from_slice(&sb);
        let nb = item.name.as_bytes();
        let nlen = nb.len().min(12);
        self.mem[base + 30..base + 30 + nlen].copy_from_slice(&nb[..nlen]);
        self.mem[base + 30 + nlen] = 0;
    }

    fn read_asciiz(&self, seg: u16, off: u32) -> String {
        let mut s = Vec::new();
        for i in 0..256u32 {
            let b = self.read_u8_phys(self.phys(seg, off + i));
            if b == 0 {
                break;
            }
            s.push(b);
        }
        String::from_utf8_lossy(&s).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dos_cpu_loads_programs_and_vfs_works() {
        let vfs = DosVfs::default();
        let hello = vfs.read_file("Z:\\HELLO.COM").expect("read hello");
        let mut cpu = DosCpu::new();
        cpu.load_program(&hello, "arg1").expect("load hello");
        assert_eq!(cpu.eip, 0x0100);
        assert!(!cpu.pmode_requested);
        let mut fpu = X87FpuState::default();
        fpu.fpu_push(3.5);
        fpu.fpu_push(1.5);
        assert!((fpu.fpu_pop() - 1.5).abs() < 1e-9);
        assert!((fpu.fpu_pop() - 3.5).abs() < 1e-9);

        // Test wildcard & path normalization
        assert!(wildcard_match("*.EXE", "DOOM.EXE"));
        assert!(wildcard_match("*.*", "README"));
        assert!(!wildcard_match("DOOM.*", "HEXEN.EXE"));
        assert_eq!(normalize_host_path(Path::new("c:/dosgames/")), PathBuf::from(r"c:\dosgames"));

        // Test VFS mkdir / copy / rename / delete / expanded INT 11h, 12h, 15h, 21h
        let tmp = std::env::temp_dir().join(format!("stackc_vfs_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let mut rw = DosVfs::default();
        rw.mount_host_dir('C', tmp.clone()).expect("mount");
        rw.mkdir("C:\\SUB").expect("vfs mkdir");
        assert!(rw.is_dir("C:\\SUB"));
        rw.write_file("C:\\SUB\\A.TXT", b"hello dos").expect("write");
        assert!(rw.exists("C:\\SUB\\A.TXT"));
        rw.copy_file("C:\\SUB\\A.TXT", "C:\\SUB\\B.TXT").expect("copy");
        rw.rename_file("C:\\SUB\\B.TXT", "C:\\SUB\\C.TXT").expect("rename");
        assert!(rw.exists("C:\\SUB\\C.TXT"));
        rw.delete_file("C:\\SUB\\A.TXT").expect("delete");
        assert!(!rw.exists("C:\\SUB\\A.TXT"));

        let mut cfg = DosConfig::default();
        cfg.xms_mb = 32;
        let plan = crate::dos_cfg::solve_dos_resources_sat(&cfg);
        let pool = ParallelPool::new(Some(1));
        let mut vid = DosVideoState::default();
        cpu.dispatch_interrupt(0x11, &mut rw, &mut vid, &cfg, &plan, &pool);
        assert_eq!(cpu.r16(0), 0x4427);
        cpu.dispatch_interrupt(0x12, &mut rw, &mut vid, &cfg, &plan, &pool);
        assert_eq!(cpu.r16(0), 640);
        cpu.w8(4, 0x88);
        cpu.dispatch_interrupt(0x15, &mut rw, &mut vid, &cfg, &plan, &pool);
        assert_eq!(cpu.r16(0), 32768);
        cpu.w8(4, 0x36);
        cpu.dispatch_interrupt(0x21, &mut rw, &mut vid, &cfg, &plan, &pool);
        assert_eq!(cpu.r16(0), 8);

        // INT 21h AH=3Dh (AL=2 RW) must preserve existing bytes instead of truncating.
        rw.write_file("C:\\SUB\\KEEP.TXT", b"abcdef").expect("seed keep");
        let name = b"C:\\SUB\\KEEP.TXT\0";
        let ds = cpu.segs[3];
        let base_off = 0x0500u32;
        for (i, &b) in name.iter().enumerate() {
            let p = cpu.phys(ds, base_off + i as u32);
            cpu.mem[p] = b;
        }
        cpu.w16(2, base_off as u16); // DX
        cpu.w16(0, 0x3D02); // AH=3Dh, AL=2 (read/write)
        cpu.dispatch_interrupt(0x21, &mut rw, &mut vid, &cfg, &plan, &pool);
        assert_eq!(cpu.eflags & CF, 0, "AH=3Dh RW open failed");
        let h = cpu.r16(0);
        assert_eq!(rw.read_file("C:\\SUB\\KEEP.TXT").expect("after open"), b"abcdef");
        cpu.w16(3, h); // BX = handle
        cpu.w16(0, 0x3E00); // AH=3Eh close
        cpu.dispatch_interrupt(0x21, &mut rw, &mut vid, &cfg, &plan, &pool);

        // INT 21h AH=3Fh on invalid handle must return AX=6 and CF=1.
        cpu.w16(3, 99);
        cpu.w16(1, 4);
        cpu.w16(2, 0x0600);
        cpu.w16(0, 0x3F00);
        cpu.dispatch_interrupt(0x21, &mut rw, &mut vid, &cfg, &plan, &pool);
        assert_ne!(cpu.eflags & CF, 0, "expected CF=1 on invalid handle read");
        assert_eq!(cpu.r16(0), 6, "expected AX=6 on invalid handle read");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn close_handle_preserves_subdir_separator() {
        let tmp = std::env::temp_dir().join(format!("stackc_dos_hclose_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("SUB")).expect("mkdir");
        let mut vfs = DosVfs::default();
        vfs.mount_host_dir('C', tmp.clone()).expect("mount");
        let hid = vfs.open_handle("C:\\SUB\\FILE.TXT", true, true).expect("open");
        vfs.handles.get_mut(&hid).expect("handle").data = b"SUBDIR_OK".to_vec();
        vfs.handles.get_mut(&hid).expect("handle").dirty = true;
        vfs.close_handle(hid).expect("close");
        assert_eq!(std::fs::read(tmp.join("SUB").join("FILE.TXT")).expect("read"), b"SUBDIR_OK");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
