//! Live Joypad-to-Keyboard Auto-Mapper & Interactive Setup for HyperDOS 4+.
//!
//! Supports zero-crate Win32 XInput (`xinput1_4.dll` / `xinput1_3.dll` / `xinput9_1_0.dll`)
//! with automatic WinMM fallback (`joyGetPosEx` / `joyGetDevCapsW`), hot-plug auto-detection,
//! sticky-key-safe release on disconnect, 4 curated DOS presets (`arcade`, `fps`, `platformer`,
//! `rpg`), live interactive learn-and-bind mode, and direct BIOS/8042/Gameport translation.

#[derive(Clone, Copy, Debug)]
pub struct JoyPollConfig<'a> {
    pub enabled: bool,
    pub auto_map: bool,
    pub hotplug_ms: u32,
    pub deadzone: f32,
    pub preset: &'a str,
    pub map: &'a [String; 14],
}

/// Canonical 14 digital/mapped inputs across D-Pad, thumbstick, face buttons, shoulders, triggers, and Start/Back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoyInput {
    Up,
    Down,
    Left,
    Right,
    BtnA,
    BtnB,
    BtnX,
    BtnY,
    BtnLB,
    BtnRB,
    BtnStart,
    BtnBack,
    BtnLT,
    BtnRT,
}

impl JoyInput {
    pub const ALL: [JoyInput; 14] = [
        JoyInput::Up,
        JoyInput::Down,
        JoyInput::Left,
        JoyInput::Right,
        JoyInput::BtnA,
        JoyInput::BtnB,
        JoyInput::BtnX,
        JoyInput::BtnY,
        JoyInput::BtnLB,
        JoyInput::BtnRB,
        JoyInput::BtnStart,
        JoyInput::BtnBack,
        JoyInput::BtnLT,
        JoyInput::BtnRT,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn cfg_key(self) -> &'static str {
        match self {
            JoyInput::Up => "up",
            JoyInput::Down => "down",
            JoyInput::Left => "left",
            JoyInput::Right => "right",
            JoyInput::BtnA => "btn_a",
            JoyInput::BtnB => "btn_b",
            JoyInput::BtnX => "btn_x",
            JoyInput::BtnY => "btn_y",
            JoyInput::BtnLB => "btn_lb",
            JoyInput::BtnRB => "btn_rb",
            JoyInput::BtnStart => "btn_start",
            JoyInput::BtnBack => "btn_back",
            JoyInput::BtnLT => "btn_lt",
            JoyInput::BtnRT => "btn_rt",
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            JoyInput::Up => "D-PAD / STICK UP",
            JoyInput::Down => "D-PAD / STICK DOWN",
            JoyInput::Left => "D-PAD / STICK LEFT",
            JoyInput::Right => "D-PAD / STICK RIGHT",
            JoyInput::BtnA => "BTN A (SOUTH / 1)",
            JoyInput::BtnB => "BTN B (EAST / 2)",
            JoyInput::BtnX => "BTN X (WEST / 3)",
            JoyInput::BtnY => "BTN Y (NORTH / 4)",
            JoyInput::BtnLB => "LEFT BUMPER (L1)",
            JoyInput::BtnRB => "RIGHT BUMPER (R1)",
            JoyInput::BtnStart => "START / MENU",
            JoyInput::BtnBack => "BACK / SELECT",
            JoyInput::BtnLT => "LEFT TRIGGER (L2)",
            JoyInput::BtnRT => "RIGHT TRIGGER (R2)",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "up" => Some(JoyInput::Up),
            "down" => Some(JoyInput::Down),
            "left" => Some(JoyInput::Left),
            "right" => Some(JoyInput::Right),
            "a" | "btn_a" | "south" | "b1" => Some(JoyInput::BtnA),
            "b" | "btn_b" | "east" | "b2" => Some(JoyInput::BtnB),
            "x" | "btn_x" | "west" | "b3" => Some(JoyInput::BtnX),
            "y" | "btn_y" | "north" | "b4" => Some(JoyInput::BtnY),
            "lb" | "btn_lb" | "l1" => Some(JoyInput::BtnLB),
            "rb" | "btn_rb" | "r1" => Some(JoyInput::BtnRB),
            "start" | "btn_start" | "menu" => Some(JoyInput::BtnStart),
            "back" | "select" | "btn_back" => Some(JoyInput::BtnBack),
            "lt" | "btn_lt" | "l2" => Some(JoyInput::BtnLT),
            "rt" | "btn_rt" | "r2" => Some(JoyInput::BtnRT),
            _ => None,
        }
    }
}

/// Complete DOS key identity for BIOS `INT 16h`, port `0x60` make/break scancode, and BDA `0x0417` flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DosKeySpec {
    pub name: &'static str,
    pub bios_word: u16,
    pub scancode: u8,
    pub shift_bit: u8,
}

const SINGLE_LETTER_KEYS: [(u8, u16, u8); 26] = [
    (b'A', 0x1E61, 0x1E),
    (b'B', 0x3062, 0x30),
    (b'C', 0x2E63, 0x2E),
    (b'D', 0x2064, 0x20),
    (b'E', 0x1265, 0x12),
    (b'F', 0x2166, 0x21),
    (b'G', 0x2267, 0x22),
    (b'H', 0x2368, 0x23),
    (b'I', 0x1769, 0x17),
    (b'J', 0x246A, 0x24),
    (b'K', 0x256B, 0x25),
    (b'L', 0x266C, 0x26),
    (b'M', 0x326D, 0x32),
    (b'N', 0x316E, 0x31),
    (b'O', 0x186F, 0x18),
    (b'P', 0x1970, 0x19),
    (b'Q', 0x1071, 0x10),
    (b'R', 0x1372, 0x13),
    (b'S', 0x1F73, 0x1F),
    (b'T', 0x1474, 0x14),
    (b'U', 0x1675, 0x16),
    (b'V', 0x2F76, 0x2F),
    (b'W', 0x1177, 0x11),
    (b'X', 0x2D78, 0x2D),
    (b'Y', 0x1579, 0x15),
    (b'Z', 0x2C7A, 0x2C),
];

const LETTER_NAMES: [&str; 26] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z",
];

const DIGIT_NAMES: [&str; 10] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
const DIGIT_KEYS: [(u16, u8); 10] = [
    (0x0B30, 0x0B),
    (0x0231, 0x02),
    (0x0332, 0x03),
    (0x0433, 0x04),
    (0x0534, 0x05),
    (0x0635, 0x06),
    (0x0736, 0x07),
    (0x0837, 0x08),
    (0x0938, 0x09),
    (0x0A39, 0x0A),
];

const FN_NAMES: [&str; 10] = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"];

pub fn lookup_dos_key(name: &str) -> Option<DosKeySpec> {
    let up = name.trim().to_ascii_uppercase();
    match up.as_str() {
        "UP" => return Some(DosKeySpec { name: "UP", bios_word: 0x4800, scancode: 0x48, shift_bit: 0 }),
        "DOWN" => return Some(DosKeySpec { name: "DOWN", bios_word: 0x5000, scancode: 0x50, shift_bit: 0 }),
        "LEFT" => return Some(DosKeySpec { name: "LEFT", bios_word: 0x4B00, scancode: 0x4B, shift_bit: 0 }),
        "RIGHT" => return Some(DosKeySpec { name: "RIGHT", bios_word: 0x4D00, scancode: 0x4D, shift_bit: 0 }),
        "SPACE" => return Some(DosKeySpec { name: "SPACE", bios_word: 0x3920, scancode: 0x39, shift_bit: 0 }),
        "ENTER" | "RETURN" => return Some(DosKeySpec { name: "ENTER", bios_word: 0x1C0D, scancode: 0x1C, shift_bit: 0 }),
        "ESC" | "ESCAPE" => return Some(DosKeySpec { name: "ESC", bios_word: 0x011B, scancode: 0x01, shift_bit: 0 }),
        "TAB" => return Some(DosKeySpec { name: "TAB", bios_word: 0x0F09, scancode: 0x0F, shift_bit: 0 }),
        "BACKSPACE" | "BKSP" => return Some(DosKeySpec { name: "BACKSPACE", bios_word: 0x0E08, scancode: 0x0E, shift_bit: 0 }),
        "LCTRL" | "CTRL" => return Some(DosKeySpec { name: "LCTRL", bios_word: 0, scancode: 0x1D, shift_bit: 0x04 }),
        "LALT" | "ALT" => return Some(DosKeySpec { name: "LALT", bios_word: 0, scancode: 0x38, shift_bit: 0x08 }),
        "LSHIFT" | "SHIFT" => return Some(DosKeySpec { name: "LSHIFT", bios_word: 0, scancode: 0x2A, shift_bit: 0x02 }),
        "RSHIFT" => return Some(DosKeySpec { name: "RSHIFT", bios_word: 0, scancode: 0x36, shift_bit: 0x01 }),
        "PGUP" => return Some(DosKeySpec { name: "PGUP", bios_word: 0x4900, scancode: 0x49, shift_bit: 0 }),
        "PGDN" => return Some(DosKeySpec { name: "PGDN", bios_word: 0x5100, scancode: 0x51, shift_bit: 0 }),
        "HOME" => return Some(DosKeySpec { name: "HOME", bios_word: 0x4700, scancode: 0x47, shift_bit: 0 }),
        "END" => return Some(DosKeySpec { name: "END", bios_word: 0x4F00, scancode: 0x4F, shift_bit: 0 }),
        "INS" => return Some(DosKeySpec { name: "INS", bios_word: 0x5200, scancode: 0x52, shift_bit: 0 }),
        "DEL" => return Some(DosKeySpec { name: "DEL", bios_word: 0x5300, scancode: 0x53, shift_bit: 0 }),
        "," | "COMMA" => return Some(DosKeySpec { name: ",", bios_word: 0x332C, scancode: 0x33, shift_bit: 0 }),
        "." | "PERIOD" => return Some(DosKeySpec { name: ".", bios_word: 0x342E, scancode: 0x34, shift_bit: 0 }),
        "/" | "SLASH" => return Some(DosKeySpec { name: "/", bios_word: 0x352F, scancode: 0x35, shift_bit: 0 }),
        "-" | "MINUS" => return Some(DosKeySpec { name: "-", bios_word: 0x0C2D, scancode: 0x0C, shift_bit: 0 }),
        "=" | "EQUALS" => return Some(DosKeySpec { name: "=", bios_word: 0x0D3D, scancode: 0x0D, shift_bit: 0 }),
        _ => {}
    }
    if up.len() == 1 {
        let b = up.as_bytes()[0];
        if (b'A'..=b'Z').contains(&b) {
            let idx = (b - b'A') as usize;
            let (_, bios_word, scancode) = SINGLE_LETTER_KEYS[idx];
            return Some(DosKeySpec { name: LETTER_NAMES[idx], bios_word, scancode, shift_bit: 0 });
        }
        if (b'0'..=b'9').contains(&b) {
            let idx = (b - b'0') as usize;
            let (bios_word, scancode) = DIGIT_KEYS[idx];
            return Some(DosKeySpec { name: DIGIT_NAMES[idx], bios_word, scancode, shift_bit: 0 });
        }
    }
    if let Some(num) = up.strip_prefix('F').and_then(|rest| rest.parse::<usize>().ok()) {
        if (1..=10).contains(&num) {
            let sc = (0x3A + num) as u8;
            return Some(DosKeySpec {
                name: FN_NAMES[num - 1],
                bios_word: (sc as u16) << 8,
                scancode: sc,
                shift_bit: 0,
            });
        }
    }
    None
}

/// Translates a Win32 virtual-key code (`VK_*`) into a canonical DOS key token.
pub fn vk_to_dos_key_name(vk: u32) -> Option<&'static str> {
    match vk {
        0x26 => Some("UP"),
        0x28 => Some("DOWN"),
        0x25 => Some("LEFT"),
        0x27 => Some("RIGHT"),
        0x20 => Some("SPACE"),
        0x0D => Some("ENTER"),
        0x1B => Some("ESC"),
        0x09 => Some("TAB"),
        0x08 => Some("BACKSPACE"),
        0x10 | 0xA0 => Some("LSHIFT"),
        0xA1 => Some("RSHIFT"),
        0x11 | 0xA2 | 0xA3 => Some("LCTRL"),
        0x12 | 0xA4 | 0xA5 => Some("LALT"),
        0x21 => Some("PGUP"),
        0x22 => Some("PGDN"),
        0x24 => Some("HOME"),
        0x23 => Some("END"),
        0x2D => Some("INS"),
        0x2E => Some("DEL"),
        0xBC => Some(","),
        0xBE => Some("."),
        0xBF => Some("/"),
        0xBD => Some("-"),
        0xBB => Some("="),
        0x30..=0x39 => Some(DIGIT_NAMES[(vk - 0x30) as usize]),
        0x41..=0x5A => Some(LETTER_NAMES[(vk - 0x41) as usize]),
        0x70..=0x79 => Some(FN_NAMES[(vk - 0x70) as usize]),
        _ => None,
    }
}

/// Curated joypad -> DOS keyboard mappings tailored for retro DOS genres.
pub fn joy_preset_bindings(preset: &str) -> [String; 14] {
    let arr: [&str; 14] = match preset.trim().to_ascii_lowercase().as_str() {
        "fps" => [
            "W", "S", "LEFT", "RIGHT", // Up/Down/TurnLeft/TurnRight
            "SPACE", "ENTER", "R", "E", // Use/Confirm/Reload/Action
            ",", ".", "ESC", "TAB",     // StrafeL/StrafeR/Menu/Map
            "LSHIFT", "LCTRL",          // Run / Fire
        ],
        "platformer" => [
            "UP", "DOWN", "LEFT", "RIGHT",
            "LCTRL", "LALT", "SPACE", "ENTER",
            "Q", "W", "ESC", "TAB",
            "LSHIFT", "Z",
        ],
        "rpg" => [
            "UP", "DOWN", "LEFT", "RIGHT",
            "ENTER", "ESC", "SPACE", "I",
            "PGUP", "PGDN", "M", "TAB",
            "C", "A",
        ],
        _ => [
            // "arcade" (default: classic DOS platformer/shooter)
            "UP", "DOWN", "LEFT", "RIGHT",
            "SPACE", "LCTRL", "LALT", "LSHIFT",
            "Q", "E", "ENTER", "ESC",
            "Z", "X",
        ],
    };
    arr.map(|s| s.to_string())
}

#[derive(Clone, Debug, Default)]
pub struct JoyHardwareSnapshot {
    pub connected: bool,
    pub count: usize,
    pub device_name: String,
    pub backend: &'static str,
    pub mask: u16,
    pub axis_x: i8,
    pub axis_y: i8,
}

#[cfg(windows)]
mod win_joy {
    use super::JoyHardwareSnapshot;
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct XInputGamepad {
        w_buttons: u16,
        b_left_trigger: u8,
        b_right_trigger: u8,
        s_thumb_lx: i16,
        s_thumb_ly: i16,
        s_thumb_rx: i16,
        s_thumb_ry: i16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct XInputState {
        dw_packet_number: u32,
        gamepad: XInputGamepad,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct JoyInfoEx {
        dw_size: u32,
        dw_flags: u32,
        dw_xpos: u32,
        dw_ypos: u32,
        dw_zpos: u32,
        dw_rpos: u32,
        dw_upos: u32,
        dw_vpos: u32,
        dw_buttons: u32,
        dw_button_number: u32,
        dw_pov: u32,
        dw_reserved1: u32,
        dw_reserved2: u32,
    }

    #[repr(C)]
    struct JoyCapsW {
        w_mid: u16,
        w_pid: u16,
        sz_pname: [u16; 32],
        w_xmin: u32,
        w_xmax: u32,
        w_ymin: u32,
        w_ymax: u32,
        w_zmin: u32,
        w_zmax: u32,
        w_num_buttons: u32,
        w_period_min: u32,
        w_period_max: u32,
        w_rmin: u32,
        w_rmax: u32,
        w_umin: u32,
        w_umax: u32,
        w_vmin: u32,
        w_vmax: u32,
        w_caps: u32,
        w_max_axes: u32,
        w_num_axes: u32,
        w_max_buttons: u32,
        sz_reg_key: [u16; 32],
        sz_oem_vxd: [u16; 260],
    }

    type XInputGetStateFn = unsafe extern "system" fn(u32, *mut XInputState) -> u32;

    #[link(name = "kernel32")]
    extern "system" {
        fn FreeLibrary(h_lib_module: isize) -> i32;
        fn GetProcAddress(h_module: isize, lp_proc_name: *const u8) -> *const c_void;
    }

    #[link(name = "winmm")]
    extern "system" {
        fn joyGetNumDevs() -> u32;
        fn joyGetPosEx(u_joy_id: u32, pji: *mut JoyInfoEx) -> u32;
        fn joyGetDevCapsW(u_joy_id: usize, pjc: *mut JoyCapsW, cbjc: u32) -> u32;
    }

    pub struct JoyHardwarePoller {
        xinput_get_state: Option<XInputGetStateFn>,
    }

    impl JoyHardwarePoller {
        pub fn new() -> Self {
            static XINPUT_CACHE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let raw = *XINPUT_CACHE.get_or_init(|| {
                const DLLS: [&[u8]; 3] = [
                    b"xinput1_4.dll\0",
                    b"xinput1_3.dll\0",
                    b"xinput9_1_0.dll\0",
                ];
                // SAFETY: Constant nul-terminated ANSI DLL and export names; frees handle if export missing.
                unsafe {
                    for dll in DLLS {
                        let hmod = stackc::deep_hw::load_system_dll_a(dll);
                        if hmod != 0 {
                            let proc = GetProcAddress(hmod, b"XInputGetState\0".as_ptr());
                            if !proc.is_null() {
                                return proc as usize;
                            }
                            let _ = FreeLibrary(hmod);
                        }
                    }
                }
                0
            });
            let fn_ptr = if raw != 0 {
                // SAFETY: Cached non-null stdcall function pointer from GetProcAddress("XInputGetState").
                Some(unsafe { std::mem::transmute::<usize, XInputGetStateFn>(raw) })
            } else {
                None
            };
            Self { xinput_get_state: fn_ptr }
        }

        pub fn poll(&self, deadzone: f32) -> JoyHardwareSnapshot {
            let dz = deadzone.clamp(0.05, 0.85);
            if let Some(get_state) = self.xinput_get_state {
                let mut connected_count = 0usize;
                let mut best_snap: Option<JoyHardwareSnapshot> = None;
                for idx in 0..4u32 {
                    let mut st = XInputState::default();
                    // SAFETY: `st` is initialized C struct valid for XInputGetState write.
                    let rc = unsafe { get_state(idx, &mut st) };
                    if rc == 0 {
                        connected_count += 1;
                        if best_snap.is_none() {
                            let gp = st.gamepad;
                            let nx = (gp.s_thumb_lx as f32) / 32767.0;
                            let ny = (gp.s_thumb_ly as f32) / 32767.0;
                            let mut mask = 0u16;
                            if (gp.w_buttons & 0x0001) != 0 || ny > dz { mask |= 1 << 0; }
                            if (gp.w_buttons & 0x0002) != 0 || ny < -dz { mask |= 1 << 1; }
                            if (gp.w_buttons & 0x0004) != 0 || nx < -dz { mask |= 1 << 2; }
                            if (gp.w_buttons & 0x0008) != 0 || nx > dz { mask |= 1 << 3; }
                            if (gp.w_buttons & 0x1000) != 0 { mask |= 1 << 4; } // A
                            if (gp.w_buttons & 0x2000) != 0 { mask |= 1 << 5; } // B
                            if (gp.w_buttons & 0x4000) != 0 { mask |= 1 << 6; } // X
                            if (gp.w_buttons & 0x8000) != 0 { mask |= 1 << 7; } // Y
                            if (gp.w_buttons & 0x0100) != 0 { mask |= 1 << 8; } // LB
                            if (gp.w_buttons & 0x0200) != 0 { mask |= 1 << 9; } // RB
                            if (gp.w_buttons & 0x0010) != 0 { mask |= 1 << 10; } // Start
                            if (gp.w_buttons & 0x0020) != 0 { mask |= 1 << 11; } // Back
                            if gp.b_left_trigger > 48 { mask |= 1 << 12; }
                            if gp.b_right_trigger > 48 { mask |= 1 << 13; }
                            best_snap = Some(JoyHardwareSnapshot {
                                connected: true,
                                count: 1,
                                device_name: format!("XInput Controller #{}", idx + 1),
                                backend: "XInput",
                                mask,
                                axis_x: if nx.abs() > dz { (nx * 100.0).clamp(-100.0, 100.0) as i8 } else { 0 },
                                axis_y: if ny.abs() > dz { (ny * 100.0).clamp(-100.0, 100.0) as i8 } else { 0 },
                            });
                        }
                    }
                }
                if let Some(mut s) = best_snap {
                    s.count = connected_count;
                    return s;
                }
            }

            // WinMM fallback for DirectInput / HID / USB / retro gameport joysticks
            // SAFETY: joyGetNumDevs / joyGetPosEx / joyGetDevCapsW use stack-allocated structs with valid dwSize.
            unsafe {
                let devs = joyGetNumDevs().min(16);
                let mut count = 0usize;
                let mut first: Option<JoyHardwareSnapshot> = None;
                for id in 0..devs {
                    let mut ji = JoyInfoEx {
                        dw_size: std::mem::size_of::<JoyInfoEx>() as u32,
                        dw_flags: 0xFF, // JOY_RETURNALL
                        ..JoyInfoEx::default()
                    };
                    if joyGetPosEx(id, &mut ji) == 0 {
                        count += 1;
                        if first.is_none() {
                            let mut caps: JoyCapsW = std::mem::zeroed();
                            let caps_rc = joyGetDevCapsW(id as usize, &mut caps, std::mem::size_of::<JoyCapsW>() as u32);
                            let name = if caps_rc == 0 {
                                let len = caps.sz_pname.iter().position(|&c| c == 0).unwrap_or(caps.sz_pname.len());
                                let raw = String::from_utf16_lossy(&caps.sz_pname[..len]);
                                if raw.trim().is_empty() { format!("USB/HID Gamepad #{}", id + 1) } else { raw }
                            } else {
                                format!("USB/HID Gamepad #{}", id + 1)
                            };
                            let xmin = if caps_rc == 0 && caps.w_xmax > caps.w_xmin { caps.w_xmin as f32 } else { 0.0 };
                            let xmax = if caps_rc == 0 && caps.w_xmax > caps.w_xmin { caps.w_xmax as f32 } else { 65535.0 };
                            let ymin = if caps_rc == 0 && caps.w_ymax > caps.w_ymin { caps.w_ymin as f32 } else { 0.0 };
                            let ymax = if caps_rc == 0 && caps.w_ymax > caps.w_ymin { caps.w_ymax as f32 } else { 65535.0 };
                            let nx = ((ji.dw_xpos as f32 - xmin) / (xmax - xmin).max(1.0)) * 2.0 - 1.0;
                            let ny = -(((ji.dw_ypos as f32 - ymin) / (ymax - ymin).max(1.0)) * 2.0 - 1.0);
                            let mut mask = 0u16;
                            if ny > dz { mask |= 1 << 0; }
                            if ny < -dz { mask |= 1 << 1; }
                            if nx < -dz { mask |= 1 << 2; }
                            if nx > dz { mask |= 1 << 3; }
                            if ji.dw_pov <= 36000 {
                                let pov = ji.dw_pov;
                                if pov <= 4500 || pov >= 31500 { mask |= 1 << 0; }
                                if (13500..=22500).contains(&pov) { mask |= 1 << 1; }
                                if (22500..=31500).contains(&pov) { mask |= 1 << 2; }
                                if (4500..=13500).contains(&pov) { mask |= 1 << 3; }
                            }
                            for b in 0..10u32 {
                                if (ji.dw_buttons & (1u32 << b)) != 0 {
                                    mask |= 1 << (4 + b);
                                }
                            }
                            first = Some(JoyHardwareSnapshot {
                                connected: true,
                                count: 1,
                                device_name: name,
                                backend: "WinMM",
                                mask,
                                axis_x: if nx.abs() > dz { (nx * 100.0).clamp(-100.0, 100.0) as i8 } else { 0 },
                                axis_y: if ny.abs() > dz { (ny * 100.0).clamp(-100.0, 100.0) as i8 } else { 0 },
                            });
                        }
                    }
                }
                if let Some(mut s) = first {
                    s.count = count;
                    return s;
                }
            }

            JoyHardwareSnapshot {
                backend: "None",
                ..JoyHardwareSnapshot::default()
            }
        }
    }
}

#[cfg(not(windows))]
mod win_joy {
    use super::JoyHardwareSnapshot;
    pub struct JoyHardwarePoller;
    impl JoyHardwarePoller {
        pub fn new() -> Self { Self }
        pub fn poll(&self, _deadzone: f32) -> JoyHardwareSnapshot {
            JoyHardwareSnapshot {
                backend: "None",
                ..JoyHardwareSnapshot::default()
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct JoySetupState {
    pub selected_slot: usize,
    pub awaiting_key: bool,
    pub learn_mode: bool,
    pub status_hint: String,
}

impl Default for JoySetupState {
    fn default() -> Self {
        Self {
            selected_slot: 0,
            awaiting_key: false,
            learn_mode: false,
            status_hint: "Click a row or LEARN PAD, then press any keyboard key to bind.".into(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct JoyKeyEvent {
    pub input: JoyInput,
    pub key_spec: DosKeySpec,
    pub pressed: bool,
}

pub struct DosJoypadManager {
    poller: win_joy::JoyHardwarePoller,
    pub connected: bool,
    pub pad_count: usize,
    pub device_name: String,
    pub backend: &'static str,
    pub auto_mapped_active: bool,
    pub prev_mask: u16,
    pub cur_mask: u16,
    pub axis_x: i8,
    pub axis_y: i8,
    repeat_timers: [f32; 14],
    hotplug_accum_ms: f32,
    pub setup: JoySetupState,
    virtual_override: Option<JoyHardwareSnapshot>,
}

impl Default for DosJoypadManager {
    fn default() -> Self {
        Self::new()
    }
}

impl DosJoypadManager {
    pub fn new() -> Self {
        Self {
            poller: win_joy::JoyHardwarePoller::new(),
            connected: false,
            pad_count: 0,
            device_name: "None connected (plug USB/XInput pad)".into(),
            backend: "None",
            auto_mapped_active: false,
            prev_mask: 0,
            cur_mask: 0,
            axis_x: 0,
            axis_y: 0,
            repeat_timers: [0.0; 14],
            hotplug_accum_ms: 9999.0,
            setup: JoySetupState::default(),
            virtual_override: None,
        }
    }

    pub fn set_virtual_joypad(&mut self, snap: Option<JoyHardwareSnapshot>) {
        self.virtual_override = snap;
        self.hotplug_accum_ms = 9999.0;
    }

    pub fn poll_joypad_frame(&mut self, cfg: &JoyPollConfig<'_>, dt_s: f32) -> (Option<String>, Vec<JoyKeyEvent>) {
        let mut events = Vec::new();
        let mut notice: Option<String> = None;

        if !self.connected && self.virtual_override.is_none() {
            self.hotplug_accum_ms += dt_s * 1000.0;
            if self.hotplug_accum_ms < (cfg.hotplug_ms.max(50) as f32) {
                return (None, events);
            }
            self.hotplug_accum_ms = 0.0;
        }

        let snap = match self.virtual_override {
            Some(ref v) => v.clone(),
            None => self.poller.poll(cfg.deadzone),
        };

        let was_connected = self.connected;
        self.connected = snap.connected;
        self.pad_count = snap.count;
        self.backend = snap.backend;
        self.axis_x = snap.axis_x;
        self.axis_y = snap.axis_y;

        if !was_connected && snap.connected {
            self.device_name = snap.device_name.clone();
            self.auto_mapped_active = cfg.enabled && cfg.auto_map;
            let state_tag = if self.auto_mapped_active {
                format!("auto-mapped to DOS keys (preset={})", cfg.preset)
            } else {
                "connected (auto_map=false)".to_string()
            };
            notice = Some(format!(
                "Joypad detected [{}]: {} -> {}",
                snap.backend, self.device_name, state_tag
            ));
        } else if was_connected && !snap.connected {
            // Release all held mapped keys cleanly so no key stays stuck after unplugging.
            for (i, inp) in JoyInput::ALL.iter().enumerate() {
                if (self.prev_mask & (1u16 << i)) != 0 {
                    if let Some(spec) = lookup_dos_key(&cfg.map[i]) {
                        events.push(JoyKeyEvent { input: *inp, key_spec: spec, pressed: false });
                    }
                }
            }
            self.device_name = "None connected (plug USB/XInput pad)".into();
            self.auto_mapped_active = false;
            self.prev_mask = 0;
            self.cur_mask = 0;
            self.repeat_timers = [0.0; 14];
            notice = Some("Joypad disconnected -> released held DOS keys.".into());
            return (notice, events);
        } else if !snap.connected {
            return (None, events);
        }

        self.cur_mask = snap.mask;
        if !(cfg.enabled && (self.auto_mapped_active || cfg.auto_map)) {
            self.prev_mask = self.cur_mask;
            return (notice, events);
        }

        let newly_pressed = self.cur_mask & !self.prev_mask;
        if self.setup.learn_mode && newly_pressed != 0 {
            for (i, inp) in JoyInput::ALL.iter().enumerate() {
                if (newly_pressed & (1u16 << i)) != 0 {
                    self.setup.selected_slot = i;
                    self.setup.awaiting_key = true;
                    self.setup.learn_mode = false;
                    self.setup.status_hint = format!(
                        "Captured [{}] -> press any keyboard key (ESC cancels)",
                        inp.label()
                    );
                    break;
                }
            }
            self.prev_mask = self.cur_mask;
            return (notice, events);
        }

        for (i, inp) in JoyInput::ALL.iter().enumerate() {
            let bit = 1u16 << i;
            let now_down = (self.cur_mask & bit) != 0;
            let was_down = (self.prev_mask & bit) != 0;
            let Some(spec) = lookup_dos_key(&cfg.map[i]) else {
                continue;
            };
            if now_down != was_down {
                events.push(JoyKeyEvent { input: *inp, key_spec: spec, pressed: now_down });
                self.repeat_timers[i] = 0.0;
            } else if now_down && spec.bios_word != 0 {
                self.repeat_timers[i] += dt_s;
                if self.repeat_timers[i] >= 0.34 {
                    self.repeat_timers[i] -= 0.075;
                    events.push(JoyKeyEvent { input: *inp, key_spec: spec, pressed: true });
                }
            } else {
                self.repeat_timers[i] = 0.0;
            }
        }
        self.prev_mask = self.cur_mask;
        (notice, events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joypad_hotplug_automap_disconnect_release_and_learn_mode() {
        let map = joy_preset_bindings("fps");
        assert_eq!(map[JoyInput::Up.index()], "W");
        assert_eq!(map[JoyInput::BtnRT.index()], "LCTRL");
        let jcfg = JoyPollConfig {
            enabled: true,
            auto_map: true,
            hotplug_ms: 400,
            deadzone: 0.25,
            preset: "fps",
            map: &map,
        };

        let mut mgr = DosJoypadManager::new();
        mgr.set_virtual_joypad(Some(JoyHardwareSnapshot {
            connected: true,
            count: 1,
            device_name: "Virtual XInput Pad".into(),
            backend: "XInput",
            mask: (1 << JoyInput::Up.index()) | (1 << JoyInput::BtnA.index()),
            axis_x: 0,
            axis_y: 90,
        }));
        let (notice, evs) = mgr.poll_joypad_frame(&jcfg, 0.016);
        assert!(notice.as_deref().unwrap_or("").contains("auto-mapped"));
        assert!(mgr.auto_mapped_active);
        assert_eq!(evs.len(), 2);
        assert!(evs.iter().any(|e| e.key_spec.name == "W" && e.pressed));
        assert!(evs.iter().any(|e| e.key_spec.name == "SPACE" && e.pressed));

        // Disconnect releases all held keys without sticking
        mgr.set_virtual_joypad(Some(JoyHardwareSnapshot::default()));
        let (disc_notice, rels) = mgr.poll_joypad_frame(&jcfg, 0.016);
        assert!(disc_notice.as_deref().unwrap_or("").contains("disconnected"));
        assert_eq!(rels.len(), 2);
        assert!(rels.iter().all(|e| !e.pressed));

        // Reconnect and test Learn Mode capture
        mgr.set_virtual_joypad(Some(JoyHardwareSnapshot {
            connected: true,
            count: 1,
            device_name: "Virtual XInput Pad".into(),
            backend: "XInput",
            mask: 0,
            ..JoyHardwareSnapshot::default()
        }));
        let _ = mgr.poll_joypad_frame(&jcfg, 0.016);
        mgr.setup.learn_mode = true;
        mgr.set_virtual_joypad(Some(JoyHardwareSnapshot {
            connected: true,
            count: 1,
            device_name: "Virtual XInput Pad".into(),
            backend: "XInput",
            mask: 1 << JoyInput::BtnX.index(),
            ..JoyHardwareSnapshot::default()
        }));
        let (_, learn_evs) = mgr.poll_joypad_frame(&jcfg, 0.016);
        assert!(learn_evs.is_empty());
        assert_eq!(mgr.setup.selected_slot, JoyInput::BtnX.index());
        assert!(mgr.setup.awaiting_key);

        assert_eq!(vk_to_dos_key_name(0x70), Some("F1"));
        assert_eq!(vk_to_dos_key_name(0x41), Some("A"));
        assert_eq!(lookup_dos_key("SPACE").unwrap().scancode, 0x39);
    }
}
