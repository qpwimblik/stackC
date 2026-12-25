//! Drop-in `pcap` 2.5.0 compatible dual-backend crate for HyperWin Sniffnet.
//! - Backend 1: Dynamic `LoadLibraryW("Npcap\\wpcap.dll")` when Npcap is installed.
//! - Backend 2: Native Windows zero-SDK capture (elevated `SIO_RCVALL` raw socket,
//!   or non-admin IP Helper `GetExtendedTcpTable` / `GetExtendedUdpTable` / `GetIfEntry2`
//!   flow capture producing RFC-valid IPv4/IPv6 + TCP/UDP frames).
//! - Pure-Rust `.pcap`/`.pcapng` offline reader, `.pcap` `Savefile` writer, and BPF engine.

mod bpf;
#[cfg(windows)]
mod npcap_dyn;
mod pcap_io;
mod types;
#[cfg(windows)]
mod win_native;

use bpf::BpfFilter;
use pcap_io::OfflineReader;
use std::marker::PhantomData;
use std::path::Path;

pub use pcap_io::Savefile;
pub use types::{
    Activated, Active, Address, ConnectionStatus, Device, DeviceFlags, Error, IfFlags, Inactive,
    Linktype, Offline, Packet, PacketHeader, Stat, Timeval,
};

/// Returns the active packet-capture backend identifier for telemetry/diagnostics.
pub fn backend_mode() -> &'static str {
    #[cfg(windows)]
    {
        if npcap_dyn::is_available() {
            "npcap-dynamic"
        } else {
            win_native::preferred_mode()
        }
    }
    #[cfg(not(windows))]
    {
        "offline-only"
    }
}

/// Pins the calling background thread to the supplied E-core affinity mask
/// and enables Win11 EcoQoS throttling (`ThreadPowerThrottling`).
pub fn pin_current_thread_ecore_ecoqos(e_core_mask: usize) -> bool {
    #[cfg(windows)]
    {
        win_native::pin_current_thread_ecore_ecoqos(e_core_mask)
    }
    #[cfg(not(windows))]
    {
        let _ = e_core_mask;
        false
    }
}

impl Device {
    /// Lists available network interfaces using Npcap if present, else Windows IP Helper.
    pub fn list() -> Result<Vec<Device>, Error> {
        #[cfg(windows)]
        {
            if let Some(res) = npcap_dyn::list_devices() {
                if let Ok(devs) = &res
                    && !devs.is_empty()
                {
                    return res;
                }
            }
            win_native::enumerate_windows_devices()
        }
        #[cfg(not(windows))]
        {
            Ok(Vec::new())
        }
    }

    /// Returns the preferred default capture interface (first active non-loopback device).
    pub fn lookup() -> Result<Option<Device>, Error> {
        let devs = Self::list()?;
        let best = devs
            .iter()
            .find(|d| {
                !d.flags.is_loopback()
                    && d.flags.is_up()
                    && d.flags.is_running()
                    && !d.addresses.is_empty()
            })
            .or_else(|| devs.iter().find(|d| !d.flags.is_loopback() && !d.addresses.is_empty()))
            .or_else(|| devs.first())
            .cloned();
        Ok(best)
    }
}

enum ActiveBackend {
    #[cfg(windows)]
    Npcap(npcap_dyn::NpcapLiveCapture),
    #[cfg(windows)]
    Native(win_native::NativeLiveCapture),
    #[cfg(not(windows))]
    Unsupported,
}

/// Capture handle matching `pcap::Capture<T>`.
pub struct Capture<T> {
    _state: PhantomData<T>,
    device_name: String,
    promisc: bool,
    snaplen: i32,
    buffer_size: Option<i32>,
    timeout_ms: i32,
    immediate: bool,
    filter: BpfFilter,
    link_type: Linktype,
    last_header: PacketHeader,
    last_data: Vec<u8>,
    live: Option<ActiveBackend>,
    offline: Option<OfflineReader>,
}

impl Capture<Inactive> {
    pub fn from_device<D: Into<Device>>(device: D) -> Result<Self, Error> {
        let dev = device.into();
        if dev.name.trim().is_empty() {
            return Err(Error::PcapError("no capture device specified".into()));
        }
        Ok(Self {
            _state: PhantomData,
            device_name: dev.name,
            promisc: false,
            snaplen: 65535,
            buffer_size: None,
            timeout_ms: 150,
            immediate: false,
            filter: BpfFilter::compile("")?,
            link_type: Linktype::RAW_IP,
            last_header: PacketHeader::default(),
            last_data: Vec::new(),
            live: None,
            offline: None,
        })
    }

    pub fn promisc(mut self, promisc: bool) -> Self {
        self.promisc = promisc;
        self
    }

    pub fn snaplen(mut self, snaplen: i32) -> Self {
        self.snaplen = snaplen.max(64);
        self
    }

    pub fn buffer_size(mut self, buffer_size: i32) -> Self {
        self.buffer_size = Some(buffer_size.max(4096));
        self
    }

    pub fn timeout(mut self, timeout_ms: i32) -> Self {
        self.timeout_ms = timeout_ms.max(1);
        self
    }

    pub fn immediate_mode(mut self, immediate: bool) -> Self {
        self.immediate = immediate;
        self
    }

    pub fn open(self) -> Result<Capture<Active>, Error> {
        #[cfg(windows)]
        {
            if npcap_dyn::is_available() {
                if let Ok(cap) = npcap_dyn::NpcapLiveCapture::open(
                    &self.device_name,
                    self.promisc,
                    self.snaplen,
                    self.buffer_size,
                    self.timeout_ms,
                    self.immediate,
                ) {
                    let lt = cap.get_datalink();
                    return Ok(Capture {
                        _state: PhantomData,
                        device_name: self.device_name,
                        promisc: self.promisc,
                        snaplen: self.snaplen,
                        buffer_size: self.buffer_size,
                        timeout_ms: self.timeout_ms,
                        immediate: self.immediate,
                        filter: self.filter,
                        link_type: lt,
                        last_header: PacketHeader::default(),
                        last_data: Vec::new(),
                        live: Some(ActiveBackend::Npcap(cap)),
                        offline: None,
                    });
                }
            }
            let cap = win_native::NativeLiveCapture::open(
                &self.device_name,
                self.snaplen,
                self.timeout_ms,
            )?;
            let lt = cap.get_datalink();
            Ok(Capture {
                _state: PhantomData,
                device_name: self.device_name,
                promisc: self.promisc,
                snaplen: self.snaplen,
                buffer_size: self.buffer_size,
                timeout_ms: self.timeout_ms,
                immediate: self.immediate,
                filter: self.filter,
                link_type: lt,
                last_header: PacketHeader::default(),
                last_data: Vec::new(),
                live: Some(ActiveBackend::Native(cap)),
                offline: None,
            })
        }
        #[cfg(not(windows))]
        {
            Err(Error::PcapError(
                "live capture unsupported on non-Windows target".into(),
            ))
        }
    }
}

impl Capture<Offline> {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        let reader = OfflineReader::open(path)?;
        let lt = reader.link_type();
        Ok(Self {
            _state: PhantomData,
            device_name: String::new(),
            promisc: false,
            snaplen: 65535,
            buffer_size: None,
            timeout_ms: 150,
            immediate: false,
            filter: BpfFilter::compile("")?,
            link_type: lt,
            last_header: PacketHeader::default(),
            last_data: Vec::new(),
            live: None,
            offline: Some(reader),
        })
    }
}

impl<T: Activated> Capture<T> {
    pub fn get_datalink(&self) -> Linktype {
        self.link_type
    }

    pub fn filter(&mut self, program: &str, optimize: bool) -> Result<(), Error> {
        if let Some(backend) = self.live.as_mut() {
            match backend {
                #[cfg(windows)]
                ActiveBackend::Npcap(cap) => {
                    cap.set_filter(program, optimize)?;
                    self.filter = BpfFilter::compile("")?;
                    return Ok(());
                }
                #[cfg(windows)]
                ActiveBackend::Native(_) => {
                    self.filter = BpfFilter::compile(program)?;
                    return Ok(());
                }
                #[cfg(not(windows))]
                ActiveBackend::Unsupported => {}
            }
        }
        self.filter = BpfFilter::compile(program)?;
        Ok(())
    }

    pub fn next_packet(&mut self) -> Result<Packet<'_>, Error> {
        if let Some(reader) = self.offline.as_mut() {
            loop {
                let (hdr, data) = reader.next_owned()?;
                if self.filter.matches(&data, hdr.len as usize, self.link_type) {
                    self.last_header = hdr;
                    self.last_data = data;
                    return Ok(Packet {
                        header: &self.last_header,
                        data: &self.last_data,
                    });
                }
            }
        }
        if let Some(backend) = self.live.as_mut() {
            match backend {
                #[cfg(windows)]
                ActiveBackend::Npcap(cap) => {
                    let (hdr, data) = cap.next_owned()?;
                    self.last_header = hdr;
                    self.last_data = data;
                    return Ok(Packet {
                        header: &self.last_header,
                        data: &self.last_data,
                    });
                }
                #[cfg(windows)]
                ActiveBackend::Native(cap) => {
                    let deadline = std::time::Instant::now()
                        + std::time::Duration::from_millis(self.timeout_ms.max(1) as u64);
                    loop {
                        let remaining = deadline
                            .saturating_duration_since(std::time::Instant::now())
                            .as_millis() as i32;
                        let (hdr, data) = cap.next_owned(remaining.max(1))?;
                        if self.filter.matches(&data, hdr.len as usize, self.link_type) {
                            self.last_header = hdr;
                            self.last_data = data;
                            return Ok(Packet {
                                header: &self.last_header,
                                data: &self.last_data,
                            });
                        }
                        if std::time::Instant::now() >= deadline {
                            return Err(Error::TimeoutExpired);
                        }
                    }
                }
                #[cfg(not(windows))]
                ActiveBackend::Unsupported => {}
            }
        }
        Err(Error::NoMorePackets)
    }

    pub fn stats(&mut self) -> Result<Stat, Error> {
        if let Some(reader) = self.offline.as_ref() {
            return Ok(Stat {
                received: reader.received(),
                dropped: 0,
                if_dropped: 0,
            });
        }
        if let Some(backend) = self.live.as_mut() {
            match backend {
                #[cfg(windows)]
                ActiveBackend::Npcap(cap) => return cap.stats(),
                #[cfg(windows)]
                ActiveBackend::Native(cap) => return Ok(cap.stats()),
                #[cfg(not(windows))]
                ActiveBackend::Unsupported => {}
            }
        }
        Ok(Stat::default())
    }

    pub fn savefile<P: AsRef<Path>>(&self, path: P) -> Result<Savefile, Error> {
        Savefile::create(path, self.snaplen.max(64) as u32, self.link_type)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr};

    fn sample_eth_ipv4_tcp(src_port: u16, dst_port: u16) -> Vec<u8> {
        let mut p = Vec::with_capacity(54);
        // Ethernet header (14B)
        p.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0x08, 0x00]);
        // IPv4 header (20B): 192.168.1.10 -> 1.1.1.1, proto TCP (6)
        p.extend_from_slice(&[
            0x45, 0x00, 0x00, 0x28, 0x00, 0x01, 0x00, 0x00, 64, 6, 0, 0, 192, 168, 1, 10, 1, 1,
            1, 1,
        ]);
        // TCP header (20B)
        p.extend_from_slice(&src_port.to_be_bytes());
        p.extend_from_slice(&dst_port.to_be_bytes());
        p.extend_from_slice(&[0u8; 16]);
        p
    }

    #[test]
    fn bpf_filters_match_and_reject_invalid() {
        let pkt = sample_eth_ipv4_tcp(51234, 443);
        let check = |expr: &str| {
            let f = BpfFilter::compile(expr).expect("valid bpf");
            f.matches(&pkt, pkt.len(), Linktype::ETHERNET)
        };
        assert!(check(""));
        assert!(check("tcp and port 443"));
        assert!(check("tcp port 443"));
        assert!(check("dst port 443 and src host 192.168.1.10"));
        assert!(check("net 192.168.1.0/24 and not udp"));
        assert!(check("(udp or tcp) and greater 40"));
        assert!(!check("udp or icmp"));
        assert!(!check("less 2"));
        assert!(!check("src port 443"));
        assert!(BpfFilter::compile("bogus_kw 123").is_err());
        assert!(BpfFilter::compile("(tcp and udp").is_err());
    }

    #[test]
    fn pcap_savefile_and_offline_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("hyperwin_pcap_rt_{}.pcap", std::process::id()));
        let payload = sample_eth_ipv4_tcp(45000, 80);
        let hdr = PacketHeader {
            ts: Timeval {
                tv_sec: 1_700_000_123,
                tv_usec: 456_789,
            },
            caplen: payload.len() as u32,
            len: payload.len() as u32,
        };
        {
            let mut sf = Savefile::create(&tmp, 65535, Linktype::ETHERNET).expect("create");
            sf.write(&Packet {
                header: &hdr,
                data: &payload,
            });
            sf.flush().expect("flush");
        }
        let mut cap = Capture::<Offline>::from_file(&tmp).expect("open offline");
        assert_eq!(cap.get_datalink(), Linktype::ETHERNET);
        let p = cap.next_packet().expect("packet 1");
        assert_eq!(p.header.ts, hdr.ts);
        assert_eq!(p.data, payload.as_slice());
        assert_eq!(cap.next_packet().unwrap_err(), Error::NoMorePackets);
        assert_eq!(cap.stats().expect("stats").received, 1);
        let _ = std::fs::remove_file(&tmp);
    }

    #[cfg(windows)]
    #[test]
    fn windows_device_enumeration_and_native_capture() {
        let devs = Device::list().expect("device list");
        assert!(!devs.is_empty(), "expected at least one Windows adapter");
        assert!(
            devs.iter()
                .any(|d| d.addresses.iter().any(|a| matches!(a.addr, IpAddr::V4(v) if v != Ipv4Addr::UNSPECIFIED))),
            "expected an adapter with an IPv4 address"
        );
        let dev = Device::lookup().expect("lookup").expect("default dev");
        let mut cap = Capture::from_device(dev)
            .expect("from_device")
            .promisc(false)
            .snaplen(256)
            .timeout(150)
            .open()
            .expect("open native capture");
        let res = cap.next_packet();
        match res {
            Ok(p) => assert!(!p.data.is_empty()),
            Err(Error::TimeoutExpired) => {}
            Err(e) => panic!("unexpected native capture error: {e}"),
        }
    }
}
