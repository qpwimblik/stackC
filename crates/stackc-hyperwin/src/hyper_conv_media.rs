//! Hyper Converter — Media Tool Discovery, `ffprobe` JSON Inspector & Output Verifier.
//!
//! Pure Rust `std` only. Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug)]
pub struct ToolPaths {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
}

#[derive(Clone, Debug, Default)]
pub struct VideoStreamProbe {
    pub codec_name: String,
    pub profile: String,
    pub codec_tag: String,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub avg_fps_num: u32,
    pub avg_fps_den: u32,
    pub start_time_s: f64,
    pub duration_s: f64,
    pub pix_fmt: String,
    pub color_primaries: String,
    pub color_transfer: String,
    pub color_space: String,
    pub color_range: String,
    pub field_order: String,
    pub has_dovi: bool,
    pub dovi_profile: Option<u32>,
    pub dovi_compat_id: Option<u32>,
    pub has_hdr10_mastering: bool,
    pub has_hdr10_cll: bool,
    pub bit_rate: u64,
    pub nb_frames: u64,
}

impl VideoStreamProbe {
    /// Picks the reliable FPS rational (preferring `avg_frame_rate` when `r_frame_rate`
    /// is inflated/tbr-like or disagrees by > 2%) and snaps to standard broadcast rates.
    pub fn effective_fps_ratio(&self) -> (u32, u32) {
        let r_fps = if self.fps_den > 0 { self.fps_num as f64 / self.fps_den as f64 } else { 0.0 };
        let a_fps = if self.avg_fps_den > 0 { self.avg_fps_num as f64 / self.avg_fps_den as f64 } else { 0.0 };
        let (mut n, mut d) = if (1.0..=240.0).contains(&a_fps)
            && (r_fps < 1.0 || r_fps > 120.5 || ((r_fps - a_fps).abs() / a_fps) > 0.02)
        {
            (self.avg_fps_num, self.avg_fps_den.max(1))
        } else if r_fps >= 1.0 {
            (self.fps_num, self.fps_den.max(1))
        } else if a_fps >= 1.0 {
            (self.avg_fps_num, self.avg_fps_den.max(1))
        } else {
            (30, 1)
        };
        let f = n as f64 / d.max(1) as f64;
        for &(sn, sd) in &[
            (24_000u32, 1001u32),
            (24, 1),
            (25, 1),
            (30_000, 1001),
            (30, 1),
            (50, 1),
            (60_000, 1001),
            (60, 1),
        ] {
            let sf = sn as f64 / sd as f64;
            if ((f - sf).abs() / sf) <= 0.0005 {
                n = sn;
                d = sd;
                break;
            }
        }
        (n.max(1), d.max(1))
    }

    pub fn fps_f64(&self) -> f64 {
        let (n, d) = self.effective_fps_ratio();
        n as f64 / d.max(1) as f64
    }
}

#[derive(Clone, Debug, Default)]
pub struct AudioStreamProbe {
    pub codec_name: String,
    pub profile: String,
    pub sample_rate_hz: u32,
    pub channels: u32,
    pub bits_per_raw_sample: u32,
    pub bit_rate: u64,
    pub start_time_s: f64,
    pub duration_s: f64,
    pub title: String,
}

#[derive(Clone, Debug, Default)]
pub struct MediaProbeInfo {
    pub path: PathBuf,
    pub format_name: String,
    pub start_time_s: f64,
    pub duration_s: f64,
    pub size_bytes: u64,
    pub video: Option<VideoStreamProbe>,
    pub audio_streams: Vec<AudioStreamProbe>,
}

#[derive(Clone, Debug)]
pub struct VerifyCheck {
    pub label: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
pub struct ConversionVerifyReport {
    pub path: PathBuf,
    pub is_video: bool,
    pub all_passed: bool,
    pub checks: Vec<VerifyCheck>,
    pub summary: String,
}

fn find_exe_in_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Discovers `ffmpeg` and `ffprobe` from env override, exe dir, `PATH`, or Shotcut install.
pub fn discover_media_tools() -> Result<ToolPaths, String> {
    let mut ff_cands: Vec<PathBuf> = Vec::new();
    if let Ok(p) = env::var("HYPER_CONVERTER_FFMPEG") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            ff_cands.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            ff_cands.push(dir.join("ffmpeg.exe"));
            ff_cands.push(dir.join("ffmpeg"));
        }
    }
    if let Some(p) = find_exe_in_path("ffmpeg.exe") {
        ff_cands.push(p);
    }
    if let Some(p) = find_exe_in_path("ffmpeg") {
        ff_cands.push(p);
    }
    ff_cands.push(PathBuf::from(r"C:\Program Files\Shotcut\ffmpeg.exe"));
    ff_cands.push(PathBuf::from(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"));
    ff_cands.push(PathBuf::from(r"C:\ffmpeg\bin\ffmpeg.exe"));
    if let Some(local) = env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        ff_cands.push(local.join("Programs").join("HyperCutout").join("bin").join("ffmpeg.exe"));
        ff_cands.push(local.join("Programs").join("HyperVideo").join("bin").join("ffmpeg.exe"));
        ff_cands.push(local.join("Microsoft").join("WinGet").join("Links").join("ffmpeg.exe"));
    }
    if let Some(home) = env::var_os("USERPROFILE").map(PathBuf::from) {
        ff_cands.push(home.join("scoop").join("shims").join("ffmpeg.exe"));
    }
    if let Some(pd) = env::var_os("ProgramData").map(PathBuf::from) {
        ff_cands.push(pd.join("chocolatey").join("bin").join("ffmpeg.exe"));
    }

    let ffmpeg = ff_cands
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| "ffmpeg not found (set HYPER_CONVERTER_FFMPEG or install FFmpeg/Shotcut)".to_string())?;

    let mut fp_cands: Vec<PathBuf> = Vec::new();
    if let Ok(p) = env::var("HYPER_CONVERTER_FFPROBE") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            fp_cands.push(PathBuf::from(trimmed));
        }
    }
    if let Some(dir) = ffmpeg.parent() {
        fp_cands.push(dir.join("ffprobe.exe"));
        fp_cands.push(dir.join("ffprobe"));
    }
    if let Some(p) = find_exe_in_path("ffprobe.exe") {
        fp_cands.push(p);
    }
    fp_cands.push(PathBuf::from(r"C:\Program Files\Shotcut\ffprobe.exe"));

    let ffprobe = fp_cands
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| "ffprobe not found alongside ffmpeg".to_string())?;

    Ok(ToolPaths { ffmpeg, ffprobe })
}

// ---------- Minimal pure-Rust JSON helpers (zero external deps) ----------

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(#[allow(dead_code)] bool),
    Num(String),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn json_as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            JsonVal::Num(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        self.json_as_str().and_then(|s| s.parse::<u64>().ok())
    }

    fn as_u32(&self) -> Option<u32> {
        self.json_as_str().and_then(|s| s.parse::<u32>().ok())
    }

    fn as_f64(&self) -> Option<f64> {
        self.json_as_str().and_then(|s| s.parse::<f64>().ok())
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() {
            match self.b[self.i] {
                b' ' | b'\t' | b'\r' | b'\n' => self.i += 1,
                _ => break,
            }
        }
    }

    fn parse_ffprobe_json_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let &ch = self.b.get(self.i).ok_or_else(|| "unexpected eof".to_string())?;
        match ch {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => self.consume(b"true", JsonVal::Bool(true)),
            b'f' => self.consume(b"false", JsonVal::Bool(false)),
            b'n' => self.consume(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(format!("unexpected json byte {}", ch)),
        }
    }

    fn consume(&mut self, kw: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.b.get(self.i..self.i + kw.len()) == Some(kw) {
            self.i += kw.len();
            Ok(val)
        } else {
            Err("invalid json keyword".to_string())
        }
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        while self.i < self.b.len() {
            match self.b[self.i] {
                b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9' => self.i += 1,
                _ => break,
            }
        }
        let s = String::from_utf8_lossy(&self.b[start..self.i]).to_string();
        Ok(JsonVal::Num(s))
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err("expected string quote".to_string());
        }
        self.i += 1;
        let mut out = Vec::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(String::from_utf8_lossy(&out).to_string());
            }
            if c == b'\\' {
                let esc = *self.b.get(self.i).ok_or_else(|| "dangling escape".to_string())?;
                self.i += 1;
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0c),
                    b'u' => {
                        let hex = self
                            .b
                            .get(self.i..self.i + 4)
                            .and_then(|s| std::str::from_utf8(s).ok())
                            .and_then(|s| u32::from_str_radix(s, 16).ok())
                            .unwrap_or(b'?' as u32);
                        self.i = (self.i + 4).min(self.b.len());
                        if let Some(ch) = char::from_u32(hex) {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                    other => out.push(other),
                }
            } else {
                out.push(c);
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.i += 1;
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b']') {
                self.i += 1;
                return Ok(JsonVal::Arr(items));
            }
            items.push(self.parse_ffprobe_json_val()?);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b']') => {
                    self.i += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err("expected ',' or ']'".to_string()),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.i += 1;
        let mut entries = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b'}') {
                self.i += 1;
                return Ok(JsonVal::Obj(entries));
            }
            let key = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err("expected ':'".to_string());
            }
            self.i += 1;
            let val = self.parse_ffprobe_json_val()?;
            entries.push((key, val));
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b'}') => {
                    self.i += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                _ => return Err("expected ',' or '}'".to_string()),
            }
        }
    }
}

fn parse_ratio(s: &str) -> (u32, u32) {
    let mut parts = s.split('/');
    let num = parts.next().and_then(|x| x.parse::<u32>().ok()).unwrap_or(0);
    let den = parts.next().and_then(|x| x.parse::<u32>().ok()).unwrap_or(1);
    (num, den.max(1))
}

fn parse_stream_side_data(st: &JsonVal, v: &mut VideoStreamProbe) {
    let Some(sdl) = st.get("side_data_list").and_then(|x| x.as_arr()) else {
        return;
    };
    for sd in sdl {
        let stype = sd
            .get("side_data_type")
            .and_then(|x| x.json_as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if stype.contains("dovi") || stype.contains("dolby vision") {
            v.has_dovi = true;
            if let Some(p) = sd.get("dv_profile").and_then(|x| x.as_u32()) {
                v.dovi_profile = Some(p);
            }
            if let Some(c) = sd.get("dv_bl_signal_compatibility_id").and_then(|x| x.as_u32()) {
                v.dovi_compat_id = Some(c);
            }
        } else if stype.contains("mastering display") {
            v.has_hdr10_mastering = true;
        } else if stype.contains("content light level") {
            v.has_hdr10_cll = true;
        }
    }
}

/// Probes any audio/video file using `ffprobe` JSON output.
pub fn probe_media(path: &Path) -> Result<MediaProbeInfo, String> {
    let tools = discover_media_tools()?;
    let mut cmd = Command::new(&tools.ffprobe);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-i",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("ffprobe exec failed: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let mut parser = JsonParser {
        b: &out.stdout,
        i: 0,
    };
    let root = parser.parse_ffprobe_json_val()?;

    let mut info = MediaProbeInfo {
        path: path.to_path_buf(),
        ..Default::default()
    };
    if let Some(fmt) = root.get("format") {
        info.format_name = fmt.get("format_name").and_then(|x| x.json_as_str()).unwrap_or("").to_string();
        info.start_time_s = fmt.get("start_time").and_then(|x| x.as_f64()).unwrap_or(0.0);
        info.duration_s = fmt.get("duration").and_then(|x| x.as_f64()).unwrap_or(0.0);
        info.size_bytes = fmt.get("size").and_then(|x| x.as_u64()).unwrap_or(0);
    }
    if info.size_bytes == 0 {
        info.size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    }

    if let Some(streams) = root.get("streams").and_then(|x| x.as_arr()) {
        for st in streams {
            let ctype = st.get("codec_type").and_then(|x| x.json_as_str()).unwrap_or("");
            if ctype == "video" && info.video.is_none() {
                let disp_pic = st
                    .get("disposition")
                    .and_then(|d| d.get("attached_pic"))
                    .and_then(|x| x.as_u32())
                    .unwrap_or(0);
                if disp_pic == 1 {
                    continue;
                }
                let fps_raw = st
                    .get("r_frame_rate")
                    .and_then(|x| x.json_as_str())
                    .or_else(|| st.get("avg_frame_rate").and_then(|x| x.json_as_str()))
                    .unwrap_or("0/1");
                let avg_raw = st
                    .get("avg_frame_rate")
                    .and_then(|x| x.json_as_str())
                    .unwrap_or("0/1");
                let (fn_, fd_) = parse_ratio(fps_raw);
                let (afn_, afd_) = parse_ratio(avg_raw);
                let mut v = VideoStreamProbe {
                    codec_name: st.get("codec_name").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    profile: st.get("profile").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    codec_tag: st.get("codec_tag_string").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    width: st.get("width").and_then(|x| x.as_u32()).unwrap_or(0),
                    height: st.get("height").and_then(|x| x.as_u32()).unwrap_or(0),
                    fps_num: fn_,
                    fps_den: fd_,
                    avg_fps_num: afn_,
                    avg_fps_den: afd_,
                    start_time_s: st.get("start_time").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    duration_s: st.get("duration").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    pix_fmt: st.get("pix_fmt").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    color_primaries: st.get("color_primaries").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    color_transfer: st.get("color_transfer").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    color_space: st.get("color_space").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    color_range: st.get("color_range").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    field_order: st.get("field_order").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    bit_rate: st.get("bit_rate").and_then(|x| x.as_u64()).unwrap_or(0),
                    nb_frames: st.get("nb_frames").and_then(|x| x.as_u64()).unwrap_or(0),
                    ..Default::default()
                };
                parse_stream_side_data(st, &mut v);
                info.video = Some(v);
            } else if ctype == "audio" {
                let bits = st
                    .get("bits_per_raw_sample")
                    .and_then(|x| x.as_u32())
                    .or_else(|| st.get("bits_per_sample").and_then(|x| x.as_u32()))
                    .unwrap_or(0);
                let title = st
                    .get("tags")
                    .and_then(|t| t.get("title"))
                    .and_then(|x| x.json_as_str())
                    .unwrap_or("")
                    .to_string();
                info.audio_streams.push(AudioStreamProbe {
                    codec_name: st.get("codec_name").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    profile: st.get("profile").and_then(|x| x.json_as_str()).unwrap_or("").to_string(),
                    sample_rate_hz: st.get("sample_rate").and_then(|x| x.as_u32()).unwrap_or(0),
                    channels: st.get("channels").and_then(|x| x.as_u32()).unwrap_or(0),
                    bits_per_raw_sample: bits,
                    bit_rate: st.get("bit_rate").and_then(|x| x.as_u64()).unwrap_or(0),
                    start_time_s: st.get("start_time").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    duration_s: st.get("duration").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    title,
                });
            }
        }
    }
    Ok(info)
}

/// Runs automated quality/spec verification checks on an output `.flac` or `.mp4`.
pub fn verify_converted_output(path: &Path) -> Result<ConversionVerifyReport, String> {
    verify_converted_output_with_expected_fps(path, None)
}

/// Runs automated quality/spec verification checks with an optional expected output frame rate.
pub fn verify_converted_output_with_expected_fps(
    path: &Path,
    expected_fps: Option<f64>,
) -> Result<ConversionVerifyReport, String> {
    let probe = probe_media(path)?;
    let mut checks = Vec::new();

    if let Some(ref v) = probe.video {
        let is_4k = v.width == 3840 && v.height == 2160;
        let is_1080p = v.width == 1920 && v.height == 1080;
        let res_label = if is_1080p {
            "Resolution 1080p"
        } else if is_4k {
            "Resolution 4K"
        } else {
            "Resolution 4K/1080p"
        };
        checks.push(VerifyCheck {
            label: res_label.to_string(),
            passed: is_4k || is_1080p,
            detail: format!("{}x{}", v.width, v.height),
        });
        let fps = v.fps_f64();
        let (fps_label, fps_ok) = if let Some(exp) = expected_fps {
            let tol = (exp * 0.005).max(0.05);
            let lbl = if (exp - 60.0).abs() < 0.05 {
                "Frame Rate 60fps"
            } else if (exp - 24.0).abs() < 0.05 || (exp - 23.976).abs() < 0.05 {
                "Frame Rate 24fps Cinema"
            } else {
                "Frame Rate Native"
            };
            (lbl, (fps - exp).abs() <= tol)
        } else {
            let lbl = if (fps - 60.0).abs() < 0.05 {
                "Frame Rate 60fps"
            } else if (fps - 24.0).abs() < 0.05 || (fps - 23.976).abs() < 0.05 {
                "Frame Rate 24fps Cinema"
            } else {
                "Frame Rate Native"
            };
            (lbl, (1.0..=240.0).contains(&fps))
        };
        checks.push(VerifyCheck {
            label: fps_label.to_string(),
            passed: fps_ok,
            detail: format!("{:.3} fps ({}/{})", fps, v.fps_num, v.fps_den),
        });
        let is_hdr_pq = v.color_primaries == "bt2020" && v.color_transfer == "smpte2084";
        let is_sdr_709 = v.color_primaries == "bt709"
            && v.color_transfer == "bt709"
            && v.color_space == "bt709";
        let prof_low = v.profile.to_ascii_lowercase();
        let is_av1 = v.codec_name == "av1";
        let (codec_label, codec_ok) = if is_av1 {
            if is_sdr_709 {
                ("AV1 Codec (SDR)", true)
            } else {
                ("AV1 Main 10", v.pix_fmt.contains("10"))
            }
        } else if is_sdr_709 {
            ("HEVC Codec (SDR)", v.codec_name == "hevc" && prof_low.contains("main"))
        } else {
            (
                "HEVC Main 10",
                v.codec_name == "hevc" && prof_low.contains("main 10") && v.pix_fmt.contains("10"),
            )
        };
        checks.push(VerifyCheck {
            label: codec_label.to_string(),
            passed: codec_ok,
            detail: format!("{} / {} / {}", v.codec_name, v.profile, v.pix_fmt),
        });
        let (color_label, color_ok) = if is_hdr_pq {
            ("BT.2020 PQ HDR10", true)
        } else if is_sdr_709 {
            ("Standard SDR (Rec.709)", true)
        } else {
            ("Color Format (HDR/SDR)", false)
        };
        checks.push(VerifyCheck {
            label: color_label.to_string(),
            passed: color_ok,
            detail: format!("{} / {} / {}", v.color_primaries, v.color_transfer, v.color_space),
        });
        let tag_ok_base = v.codec_tag.eq_ignore_ascii_case("hvc1") || v.codec_tag.eq_ignore_ascii_case("av01");
        let (tag_label, tag_ok, tag_detail) =
            if v.has_dovi || v.codec_tag.eq_ignore_ascii_case("dvh1") {
                let dovi_ok = v.has_dovi && v.dovi_profile == Some(8) && v.dovi_compat_id == Some(1);
                let det = if v.has_dovi {
                    format!(
                        "DoVi P{}.{} (tag={})",
                        v.dovi_profile.unwrap_or(0),
                        v.dovi_compat_id.unwrap_or(0),
                        v.codec_tag
                    )
                } else {
                    format!("No dvcC box (tag={})", v.codec_tag)
                };
                ("Dolby Vision 8.1", dovi_ok, det)
            } else if is_hdr_pq {
                (
                    "HDR10 Static (MDCV+CLLI)",
                    tag_ok_base && v.has_hdr10_mastering && v.has_hdr10_cll,
                    format!(
                        "tag={} MDCV={} CLLI={}",
                        v.codec_tag, v.has_hdr10_mastering, v.has_hdr10_cll
                    ),
                )
            } else if is_sdr_709 {
                (
                    if is_av1 { "Standard SDR (av01)" } else { "Standard SDR (hvc1)" },
                    tag_ok_base,
                    format!("Rec.709 SDR {} (tag={})", v.pix_fmt, v.codec_tag),
                )
            } else {
                (
                    "Dolby Vision / Color Tag",
                    false,
                    format!("Unrecognized color/tag (tag={})", v.codec_tag),
                )
            };
        checks.push(VerifyCheck {
            label: tag_label.to_string(),
            passed: tag_ok,
            detail: tag_detail,
        });
        if let Some(a0) = probe.audio_streams.first() {
            if a0.codec_name == "aac" {
                let ok0 = a0.sample_rate_hz == 48_000 && a0.channels >= 2;
                checks.push(VerifyCheck {
                    label: "Audio 1 (YouTube AAC-LC)".to_string(),
                    passed: ok0,
                    detail: format!(
                        "{} {}Hz {}kbps {}ch",
                        a0.codec_name,
                        a0.sample_rate_hz,
                        a0.bit_rate / 1000,
                        a0.channels
                    ),
                });
            } else {
                let ok0 = (a0.codec_name == "flac" || a0.codec_name == "alac")
                    && a0.sample_rate_hz == 96_000
                    && a0.bits_per_raw_sample == 24;
                checks.push(VerifyCheck {
                    label: "Audio 1 (24/96 Master)".to_string(),
                    passed: ok0,
                    detail: format!("{} {}b/{}Hz", a0.codec_name, a0.bits_per_raw_sample, a0.sample_rate_hz),
                });
            }
        } else {
            checks.push(VerifyCheck {
                label: "Audio 1 (24/96 Master)".to_string(),
                passed: false,
                detail: "Missing audio track".to_string(),
            });
        }
        if let Some(a1) = probe.audio_streams.get(1) {
            let ok1 = a1.codec_name == "eac3" || a1.codec_name == "ac3";
            checks.push(VerifyCheck {
                label: "Audio 2 (TV Compat)".to_string(),
                passed: ok1,
                detail: format!("{} {}Hz {}kbps", a1.codec_name, a1.sample_rate_hz, a1.bit_rate / 1000),
            });
        }
        if let Some(a0) = probe.audio_streams.first() {
            if v.duration_s >= 0.2 && a0.duration_s >= 0.2 {
                let diff_s = v.duration_s - a0.duration_s;
                checks.push(VerifyCheck {
                    label: "A/V Sync Duration".to_string(),
                    passed: diff_s.abs() <= 0.20,
                    detail: format!(
                        "V={:.3}s A={:.3}s (diff={:+.0}ms)",
                        v.duration_s,
                        a0.duration_s,
                        diff_s * 1000.0
                    ),
                });
            }
        }
        let all_passed = checks.iter().all(|c| c.passed);
        let summary = format!(
            "{} | {}x{} {:.2}fps {} | {}/{} checks OK",
            if all_passed { "PASS" } else { "CHECK" },
            v.width,
            v.height,
            fps,
            v.codec_name.to_uppercase(),
            checks.iter().filter(|c| c.passed).count(),
            checks.len()
        );
        Ok(ConversionVerifyReport {
            path: path.to_path_buf(),
            is_video: true,
            all_passed,
            checks,
            summary,
        })
    } else if let Some(a0) = probe.audio_streams.first() {
        checks.push(VerifyCheck {
            label: "FLAC Lossless".to_string(),
            passed: a0.codec_name == "flac",
            detail: a0.codec_name.clone(),
        });
        checks.push(VerifyCheck {
            label: "Sample Rate 96kHz".to_string(),
            passed: a0.sample_rate_hz == 96_000,
            detail: format!("{} Hz", a0.sample_rate_hz),
        });
        checks.push(VerifyCheck {
            label: "Bit Depth 24-bit".to_string(),
            passed: a0.bits_per_raw_sample == 24,
            detail: format!("{}-bit", a0.bits_per_raw_sample),
        });
        let all_passed = checks.iter().all(|c| c.passed);
        let summary = format!(
            "{} | FLAC {}-bit / {} Hz | {} ch | {:.1}s",
            if all_passed { "PASS" } else { "CHECK" },
            a0.bits_per_raw_sample,
            a0.sample_rate_hz,
            a0.channels,
            probe.duration_s
        );
        Ok(ConversionVerifyReport {
            path: path.to_path_buf(),
            is_video: false,
            all_passed,
            checks,
            summary,
        })
    } else {
        Err("File has neither video nor audio streams".to_string())
    }
}

/// Creates a `Command` configured with `CREATE_NO_WINDOW` on Windows to avoid console flashes.
pub fn hc_cmd_no_window(prog: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut cmd = Command::new(prog);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_parser_extracts_nested_dovi_and_audio() {
        let sample = br#"{"format":{"format_name":"mov,mp4","duration":"12.5","size":"4096"},"streams":[{"codec_type":"video","codec_name":"hevc","profile":"Main 10","codec_tag_string":"dvh1","width":3840,"height":2160,"r_frame_rate":"60/1","pix_fmt":"yuv420p10le","color_primaries":"bt2020","color_transfer":"smpte2084","color_space":"bt2020nc","side_data_list":[{"side_data_type":"DOVI configuration record","dv_profile":8,"dv_bl_signal_compatibility_id":1}]},{"codec_type":"audio","codec_name":"flac","sample_rate":"96000","channels":2,"bits_per_raw_sample":"24","tags":{"title":"FLAC 24-bit 96kHz"}}]}"#;
        let mut p = JsonParser { b: sample, i: 0 };
        let val = p.parse_ffprobe_json_val().expect("valid json");
        let streams = val.get("streams").and_then(|s| s.as_arr()).expect("streams");
        assert_eq!(streams.len(), 2);
        let mut vp = VideoStreamProbe::default();
        parse_stream_side_data(&streams[0], &mut vp);
        assert!(vp.has_dovi);
        assert_eq!(vp.dovi_profile, Some(8));
        assert_eq!(vp.dovi_compat_id, Some(1));
    }

    #[test]
    fn tools_discover_on_host() {
        let t = discover_media_tools().expect("ffmpeg and ffprobe present");
        assert!(t.ffmpeg.is_file());
        assert!(t.ffprobe.is_file());
    }

    #[test]
    fn effective_fps_ratio_prefers_avg_and_snaps_broadcast_rates() {
        let mut vp = VideoStreamProbe {
            fps_num: 1000,
            fps_den: 1,
            avg_fps_num: 30000,
            avg_fps_den: 1001,
            ..Default::default()
        };
        assert_eq!(vp.effective_fps_ratio(), (30_000, 1001));
        assert!((vp.fps_f64() - 29.970).abs() < 0.005);

        vp.fps_num = 24000;
        vp.fps_den = 1001;
        vp.avg_fps_num = 24000;
        vp.avg_fps_den = 1001;
        assert_eq!(vp.effective_fps_ratio(), (24_000, 1001));

        vp.fps_num = 2500;
        vp.fps_den = 100;
        vp.avg_fps_num = 0;
        vp.avg_fps_den = 0;
        assert_eq!(vp.effective_fps_ratio(), (25, 1));
    }

    #[test]
    fn verify_fps_check_accepts_native_and_rejects_mismatch() {
        let tools = discover_media_tools().expect("ffmpeg");
        let dir = env::temp_dir().join(format!("hc_media_fps_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let clip = dir.join("ntsc_2997.mp4");
        let ok = Command::new(&tools.ffmpeg)
            .args([
                "-v", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:r=30000/1001:d=0.2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
            ])
            .arg(&clip)
            .status()
            .expect("synth");
        assert!(ok.success());

        let rep_nat = verify_converted_output_with_expected_fps(&clip, None).expect("verify standalone");
        let fps_c = rep_nat.checks.iter().find(|c| c.label == "Frame Rate Native").expect("fps check");
        assert!(fps_c.passed, "standalone native check failed: {:?}", fps_c);

        let rep_ok = verify_converted_output_with_expected_fps(&clip, Some(30_000.0 / 1001.0)).expect("verify exact");
        let fps_ok = rep_ok.checks.iter().find(|c| c.label == "Frame Rate Native").expect("fps exact check");
        assert!(fps_ok.passed, "exact native check failed: {:?}", fps_ok);

        let rep_bad = verify_converted_output_with_expected_fps(&clip, Some(60.0)).expect("verify mismatch");
        let fps_bad = rep_bad.checks.iter().find(|c| c.label == "Frame Rate 60fps").expect("fps mismatch check");
        assert!(!fps_bad.passed, "60fps check must reject 29.97fps clip");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
