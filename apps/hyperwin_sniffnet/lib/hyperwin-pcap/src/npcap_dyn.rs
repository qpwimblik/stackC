//! Dynamic runtime loader for Npcap (`wpcap.dll`).
//! Automatically activates full L2/L3 promiscuous capture when Npcap is installed,
//! without imposing any hard link-time dependency when it is absent.

#![allow(non_camel_case_types, non_snake_case)]

use crate::types::{Address, ConnectionStatus, Device, DeviceFlags, Error, IfFlags, Linktype, PacketHeader, Stat, Timeval};
use std::ffi::{CStr, CString, c_char, c_int, c_long, c_uchar, c_uint, c_void};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::OnceLock;

type PcapHandle = *mut c_void;

#[repr(C)]
struct PcapAddr {
    next: *mut PcapAddr,
    addr: *mut SockAddr,
    netmask: *mut SockAddr,
    broadaddr: *mut SockAddr,
    dstaddr: *mut SockAddr,
}

#[repr(C)]
struct PcapIf {
    next: *mut PcapIf,
    name: *mut c_char,
    description: *mut c_char,
    addresses: *mut PcapAddr,
    flags: c_uint,
}

#[repr(C)]
struct SockAddr {
    sa_family: u16,
    sa_data: [u8; 14],
}

#[repr(C)]
struct SockAddrIn {
    sin_family: u16,
    sin_port: u16,
    sin_addr: [u8; 4],
    sin_zero: [u8; 8],
}

#[repr(C)]
struct SockAddrIn6 {
    sin6_family: u16,
    sin6_port: u16,
    sin6_flowinfo: u32,
    sin6_addr: [u8; 16],
    sin6_scope_id: u32,
}

#[repr(C)]
struct CTimeval {
    tv_sec: c_long,
    tv_usec: c_long,
}

#[repr(C)]
struct CPcapPktHdr {
    ts: CTimeval,
    caplen: u32,
    len: u32,
}

#[repr(C)]
struct CPcapStat {
    ps_recv: c_uint,
    ps_drop: c_uint,
    ps_ifdrop: c_uint,
}

#[repr(C)]
struct CBpfProgram {
    bf_len: c_uint,
    bf_insns: *mut c_void,
}

type FnFindAllDevs = unsafe extern "C" fn(*mut *mut PcapIf, *mut c_char) -> c_int;
type FnFreeAllDevs = unsafe extern "C" fn(*mut PcapIf);
type FnCreate = unsafe extern "C" fn(*const c_char, *mut c_char) -> PcapHandle;
type FnSetInt = unsafe extern "C" fn(PcapHandle, c_int) -> c_int;
type FnActivate = unsafe extern "C" fn(PcapHandle) -> c_int;
type FnCompile = unsafe extern "C" fn(PcapHandle, *mut CBpfProgram, *const c_char, c_int, u32) -> c_int;
type FnSetFilter = unsafe extern "C" fn(PcapHandle, *mut CBpfProgram) -> c_int;
type FnFreeCode = unsafe extern "C" fn(*mut CBpfProgram);
type FnNextEx = unsafe extern "C" fn(PcapHandle, *mut *const CPcapPktHdr, *mut *const c_uchar) -> c_int;
type FnStats = unsafe extern "C" fn(PcapHandle, *mut CPcapStat) -> c_int;
type FnDatalink = unsafe extern "C" fn(PcapHandle) -> c_int;
type FnDatalinkName = unsafe extern "C" fn(c_int) -> *const c_char;
type FnClose = unsafe extern "C" fn(PcapHandle);
type FnGetErr = unsafe extern "C" fn(PcapHandle) -> *const c_char;

struct NpcapApi {
    _module: usize,
    findalldevs: FnFindAllDevs,
    freealldevs: FnFreeAllDevs,
    create: FnCreate,
    set_snaplen: FnSetInt,
    set_promisc: FnSetInt,
    set_buffer_size: Option<FnSetInt>,
    set_timeout: FnSetInt,
    set_immediate_mode: Option<FnSetInt>,
    activate: FnActivate,
    compile: FnCompile,
    setfilter: FnSetFilter,
    freecode: FnFreeCode,
    next_ex: FnNextEx,
    stats: FnStats,
    datalink: FnDatalink,
    datalink_val_to_name: Option<FnDatalinkName>,
    datalink_val_to_description: Option<FnDatalinkName>,
    close: FnClose,
    geterr: FnGetErr,
}

// Function pointers into a permanently loaded system DLL (`wpcap.dll`) are thread-safe.
unsafe impl Send for NpcapApi {}
unsafe impl Sync for NpcapApi {}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
}

static NPCAP: OnceLock<Option<NpcapApi>> = OnceLock::new();

fn api() -> Option<&'static NpcapApi> {
    NPCAP.get_or_init(load_npcap).as_ref()
}

pub fn is_available() -> bool {
    api().is_some()
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &[u8]) -> Option<T> {
    let p = unsafe { GetProcAddress(h, name.as_ptr().cast::<c_char>()) };
    if p.is_null() {
        return None;
    }
    // SAFETY: Caller supplies the exact C function pointer signature matching `name`.
    Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

fn load_npcap() -> Option<NpcapApi> {
    let sys_npcap = std::env::var_os("SystemRoot")
        .or_else(|| std::env::var_os("WINDIR"))
        .map(|sr| format!(r"{}\System32\Npcap\wpcap.dll", sr.to_string_lossy()))
        .unwrap_or_else(|| r"C:\Windows\System32\Npcap\wpcap.dll".to_string());
    let mut handle: *mut c_void = std::ptr::null_mut();
    let w = to_wide(&sys_npcap);
    let h = unsafe { LoadLibraryW(w.as_ptr()) };
    if !h.is_null() {
        handle = h;
    }
    if handle.is_null() {
        return None;
    }
    unsafe {
        Some(NpcapApi {
            _module: handle as usize,
            findalldevs: sym(handle, b"pcap_findalldevs\0")?,
            freealldevs: sym(handle, b"pcap_freealldevs\0")?,
            create: sym(handle, b"pcap_create\0")?,
            set_snaplen: sym(handle, b"pcap_set_snaplen\0")?,
            set_promisc: sym(handle, b"pcap_set_promisc\0")?,
            set_buffer_size: sym(handle, b"pcap_set_buffer_size\0"),
            set_timeout: sym(handle, b"pcap_set_timeout\0")?,
            set_immediate_mode: sym(handle, b"pcap_set_immediate_mode\0"),
            activate: sym(handle, b"pcap_activate\0")?,
            compile: sym(handle, b"pcap_compile\0")?,
            setfilter: sym(handle, b"pcap_setfilter\0")?,
            freecode: sym(handle, b"pcap_freecode\0")?,
            next_ex: sym(handle, b"pcap_next_ex\0")?,
            stats: sym(handle, b"pcap_stats\0")?,
            datalink: sym(handle, b"pcap_datalink\0")?,
            datalink_val_to_name: sym(handle, b"pcap_datalink_val_to_name\0"),
            datalink_val_to_description: sym(handle, b"pcap_datalink_val_to_description\0"),
            close: sym(handle, b"pcap_close\0")?,
            geterr: sym(handle, b"pcap_geterr\0")?,
        })
    }
}

pub fn datalink_name(val: i32) -> Option<String> {
    let a = api()?;
    let f = a.datalink_val_to_name?;
    let p = unsafe { f(val) };
    if p.is_null() {
        return None;
    }
    Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

pub fn datalink_description(val: i32) -> Option<String> {
    let a = api()?;
    let f = a.datalink_val_to_description?;
    let p = unsafe { f(val) };
    if p.is_null() {
        return None;
    }
    Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

unsafe fn sockaddr_to_ip(sa: *mut SockAddr) -> Option<IpAddr> {
    if sa.is_null() {
        return None;
    }
    let fam = unsafe { (*sa).sa_family };
    match fam {
        2 => {
            let sin = unsafe { &*(sa as *const SockAddrIn) };
            Some(IpAddr::V4(Ipv4Addr::from(sin.sin_addr)))
        }
        23 => {
            let sin6 = unsafe { &*(sa as *const SockAddrIn6) };
            Some(IpAddr::V6(Ipv6Addr::from(sin6.sin6_addr)))
        }
        _ => None,
    }
}

pub fn list_devices() -> Option<Result<Vec<Device>, Error>> {
    let a = api()?;
    let mut alldevs: *mut PcapIf = std::ptr::null_mut();
    let mut errbuf = [0u8; 256];
    let rc = unsafe { (a.findalldevs)(&mut alldevs, errbuf.as_mut_ptr().cast()) };
    if rc != 0 {
        let msg = unsafe { CStr::from_ptr(errbuf.as_ptr().cast()) }
            .to_string_lossy()
            .into_owned();
        return Some(Err(Error::PcapError(msg)));
    }
    let mut out = Vec::new();
    let mut cur = alldevs;
    while !cur.is_null() {
        let d = unsafe { &*cur };
        let name = if d.name.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(d.name) }
                .to_string_lossy()
                .into_owned()
        };
        let desc = if d.description.is_null() {
            None
        } else {
            Some(
                unsafe { CStr::from_ptr(d.description) }
                    .to_string_lossy()
                    .into_owned(),
            )
        };
        let mut addresses = Vec::new();
        let mut ap = d.addresses;
        while !ap.is_null() {
            let pa = unsafe { &*ap };
            if let Some(addr) = unsafe { sockaddr_to_ip(pa.addr) } {
                addresses.push(Address {
                    addr,
                    netmask: unsafe { sockaddr_to_ip(pa.netmask) },
                    broadcast_addr: unsafe { sockaddr_to_ip(pa.broadaddr) },
                    dst_addr: unsafe { sockaddr_to_ip(pa.dstaddr) },
                });
            }
            ap = pa.next;
        }
        let mut bits = 0u32;
        if (d.flags & 0x01) != 0 {
            bits |= IfFlags::LOOPBACK.bits();
        }
        if (d.flags & 0x02) != 0 {
            bits |= IfFlags::UP.bits();
        }
        if (d.flags & 0x04) != 0 {
            bits |= IfFlags::RUNNING.bits();
        }
        if (d.flags & 0x08) != 0 {
            bits |= IfFlags::WIRELESS.bits();
        }
        let conn = match (d.flags >> 4) & 0x03 {
            1 => ConnectionStatus::Connected,
            2 => ConnectionStatus::Disconnected,
            3 => ConnectionStatus::NotApplicable,
            _ => ConnectionStatus::Unknown,
        };
        out.push(Device {
            name,
            desc,
            addresses,
            flags: DeviceFlags {
                if_flags: IfFlags::from_bits_truncate(bits),
                connection_status: conn,
            },
        });
        cur = d.next;
    }
    if !alldevs.is_null() {
        unsafe { (a.freealldevs)(alldevs) };
    }
    Some(Ok(out))
}

pub struct NpcapLiveCapture {
    handle: PcapHandle,
    api: &'static NpcapApi,
}

unsafe impl Send for NpcapLiveCapture {}

impl NpcapLiveCapture {
    pub fn open(
        device: &str,
        promisc: bool,
        snaplen: i32,
        buffer_size: Option<i32>,
        timeout_ms: i32,
        immediate: bool,
    ) -> Result<Self, Error> {
        let a = api().ok_or_else(|| Error::PcapError("Npcap wpcap.dll not available".into()))?;
        let cname = CString::new(device).map_err(|_| Error::InvalidInputString)?;
        let mut errbuf = [0u8; 256];
        let h = unsafe { (a.create)(cname.as_ptr(), errbuf.as_mut_ptr().cast()) };
        if h.is_null() {
            let msg = unsafe { CStr::from_ptr(errbuf.as_ptr().cast()) }
                .to_string_lossy()
                .into_owned();
            return Err(Error::PcapError(msg));
        }
        unsafe {
            (a.set_snaplen)(h, snaplen.max(64));
            (a.set_promisc)(h, i32::from(promisc));
            (a.set_timeout)(h, timeout_ms.max(1));
            if let (Some(f), Some(bs)) = (a.set_buffer_size, buffer_size) {
                f(h, bs);
            }
            if let Some(f) = a.set_immediate_mode {
                f(h, i32::from(immediate));
            }
            let rc = (a.activate)(h);
            if rc < 0 {
                let err_p = (a.geterr)(h);
                let msg = if err_p.is_null() {
                    format!("pcap_activate failed ({rc})")
                } else {
                    CStr::from_ptr(err_p).to_string_lossy().into_owned()
                };
                (a.close)(h);
                return Err(Error::PcapError(msg));
            }
        }
        Ok(Self { handle: h, api: a })
    }

    pub fn get_datalink(&self) -> Linktype {
        Linktype(unsafe { (self.api.datalink)(self.handle) })
    }

    pub fn set_filter(&mut self, program: &str, optimize: bool) -> Result<(), Error> {
        let cprog = CString::new(program).map_err(|_| Error::InvalidInputString)?;
        let mut fp = CBpfProgram {
            bf_len: 0,
            bf_insns: std::ptr::null_mut(),
        };
        let rc = unsafe {
            (self.api.compile)(
                self.handle,
                &mut fp,
                cprog.as_ptr(),
                i32::from(optimize),
                0xFFFF_FFFF,
            )
        };
        if rc != 0 {
            let err_p = unsafe { (self.api.geterr)(self.handle) };
            let msg = if err_p.is_null() {
                "pcap_compile failed".into()
            } else {
                unsafe { CStr::from_ptr(err_p) }.to_string_lossy().into_owned()
            };
            return Err(Error::PcapError(msg));
        }
        let s_rc = unsafe { (self.api.setfilter)(self.handle, &mut fp) };
        unsafe { (self.api.freecode)(&mut fp) };
        if s_rc != 0 {
            let err_p = unsafe { (self.api.geterr)(self.handle) };
            let msg = if err_p.is_null() {
                "pcap_setfilter failed".into()
            } else {
                unsafe { CStr::from_ptr(err_p) }.to_string_lossy().into_owned()
            };
            return Err(Error::PcapError(msg));
        }
        Ok(())
    }

    pub fn next_owned(&mut self) -> Result<(PacketHeader, Vec<u8>), Error> {
        let mut hdr_ptr: *const CPcapPktHdr = std::ptr::null();
        let mut data_ptr: *const c_uchar = std::ptr::null();
        let rc = unsafe { (self.api.next_ex)(self.handle, &mut hdr_ptr, &mut data_ptr) };
        match rc {
            1 if !hdr_ptr.is_null() && !data_ptr.is_null() => {
                let h = unsafe { &*hdr_ptr };
                let slice = unsafe { std::slice::from_raw_parts(data_ptr, h.caplen as usize) };
                Ok((
                    PacketHeader {
                        ts: Timeval {
                            tv_sec: i64::from(h.ts.tv_sec),
                            tv_usec: i64::from(h.ts.tv_usec),
                        },
                        caplen: h.caplen,
                        len: h.len,
                    },
                    slice.to_vec(),
                ))
            }
            0 => Err(Error::TimeoutExpired),
            -2 => Err(Error::NoMorePackets),
            _ => {
                let err_p = unsafe { (self.api.geterr)(self.handle) };
                let msg = if err_p.is_null() {
                    format!("pcap_next_ex failed ({rc})")
                } else {
                    unsafe { CStr::from_ptr(err_p) }.to_string_lossy().into_owned()
                };
                Err(Error::PcapError(msg))
            }
        }
    }

    pub fn stats(&mut self) -> Result<Stat, Error> {
        let mut st = CPcapStat {
            ps_recv: 0,
            ps_drop: 0,
            ps_ifdrop: 0,
        };
        let rc = unsafe { (self.api.stats)(self.handle, &mut st) };
        if rc != 0 {
            return Err(Error::PcapError("pcap_stats failed".into()));
        }
        Ok(Stat {
            received: st.ps_recv,
            dropped: st.ps_drop,
            if_dropped: st.ps_ifdrop,
        })
    }
}

impl Drop for NpcapLiveCapture {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.api.close)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}
