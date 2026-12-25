//! Core `pcap` 2.5.0 compatible types for HyperWin Sniffnet.

use std::fmt;
use std::io;
use std::net::IpAddr;
use std::ops::{BitAnd, BitOr, Deref};

/// Portable `timeval` compatible with `i64::from(ts.tv_sec)` / `i64::from(ts.tv_usec)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Timeval {
    pub tv_sec: i64,
    pub tv_usec: i64,
}

/// Packet metadata header matching `pcap::PacketHeader`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PacketHeader {
    pub ts: Timeval,
    pub caplen: u32,
    pub len: u32,
}

/// Borrowed captured packet slice and header matching `pcap::Packet<'a>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet<'a> {
    pub header: &'a PacketHeader,
    pub data: &'a [u8],
}

impl Deref for Packet<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.data
    }
}

/// Packet capture drop/receive statistics matching `pcap::Stat`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Stat {
    pub received: u32,
    pub dropped: u32,
    pub if_dropped: u32,
}

/// Error type matching `pcap::Error` variants used by Sniffnet.
#[derive(Debug)]
pub enum Error {
    MalformedError(String),
    InvalidString,
    PcapError(String),
    InvalidLinktype,
    TimeoutExpired,
    NoMorePackets,
    NonNonBlock,
    InsufficientMemory,
    InvalidInputString,
    IoError(io::ErrorKind),
    InvalidRawFd,
    BufferOverflow,
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::MalformedError(a), Self::MalformedError(b)) => a == b,
            (Self::PcapError(a), Self::PcapError(b)) => a == b,
            (Self::InvalidString, Self::InvalidString)
            | (Self::InvalidLinktype, Self::InvalidLinktype)
            | (Self::TimeoutExpired, Self::TimeoutExpired)
            | (Self::NoMorePackets, Self::NoMorePackets)
            | (Self::NonNonBlock, Self::NonNonBlock)
            | (Self::InsufficientMemory, Self::InsufficientMemory)
            | (Self::InvalidInputString, Self::InvalidInputString)
            | (Self::InvalidRawFd, Self::InvalidRawFd)
            | (Self::BufferOverflow, Self::BufferOverflow) => true,
            (Self::IoError(a), Self::IoError(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for Error {}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedError(s) => write!(f, "malformed packet/capture: {s}"),
            Self::InvalidString => write!(f, "invalid UTF-8 string"),
            Self::PcapError(s) => write!(f, "{s}"),
            Self::InvalidLinktype => write!(f, "invalid link type"),
            Self::TimeoutExpired => write!(f, "timeout expired"),
            Self::NoMorePackets => write!(f, "no more packets"),
            Self::NonNonBlock => write!(f, "non-blocking mode unsupported"),
            Self::InsufficientMemory => write!(f, "insufficient memory"),
            Self::InvalidInputString => write!(f, "invalid input string"),
            Self::IoError(kind) => write!(f, "I/O error: {kind:?}"),
            Self::InvalidRawFd => write!(f, "invalid raw descriptor"),
            Self::BufferOverflow => write!(f, "buffer overflow"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Self::IoError(e.kind())
    }
}

/// Datalink type identifier matching `pcap::Linktype`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Linktype(pub i32);

impl Linktype {
    pub const NULL: Self = Self(0);
    pub const ETHERNET: Self = Self(1);
    pub const RAW_IP: Self = Self(12);
    pub const LOOP: Self = Self(108);
    pub const LINUX_SLL: Self = Self(113);
    pub const IPV4: Self = Self(228);
    pub const IPV6: Self = Self(229);
    pub const LINUX_SLL2: Self = Self(276);

    pub fn get_name(&self) -> Result<String, Error> {
        #[cfg(windows)]
        if let Some(name) = crate::npcap_dyn::datalink_name(self.0) {
            return Ok(name);
        }
        let s = match self.0 {
            0 => "NULL",
            1 => "EN10MB",
            12 => "RAW",
            101 => "RAW",
            108 => "LOOP",
            113 => "LINUX_SLL",
            228 => "IPV4",
            229 => "IPV6",
            276 => "LINUX_SLL2",
            _ => return Err(Error::InvalidLinktype),
        };
        Ok(s.to_string())
    }

    pub fn get_description(&self) -> Result<String, Error> {
        #[cfg(windows)]
        if let Some(desc) = crate::npcap_dyn::datalink_description(self.0) {
            return Ok(desc);
        }
        let s = match self.0 {
            0 => "BSD loopback",
            1 => "Ethernet",
            12 | 101 => "Raw IP",
            108 => "OpenBSD loopback",
            113 => "Linux cooked-mode capture",
            228 => "Raw IPv4",
            229 => "Raw IPv6",
            276 => "Linux cooked-mode capture v2",
            _ => return Err(Error::InvalidLinktype),
        };
        Ok(s.to_string())
    }
}

/// Network address associated with a capture device.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Address {
    pub addr: IpAddr,
    pub netmask: Option<IpAddr>,
    pub broadcast_addr: Option<IpAddr>,
    pub dst_addr: Option<IpAddr>,
}

/// Bitmask flags describing a network interface.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct IfFlags(u32);

impl IfFlags {
    pub const LOOPBACK: Self = Self(0x0000_0001);
    pub const UP: Self = Self(0x0000_0002);
    pub const RUNNING: Self = Self(0x0000_0004);
    pub const WIRELESS: Self = Self(0x0000_0008);

    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits)
    }

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl BitOr for IfFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for IfFlags {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Operational connection status of a network interface.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ConnectionStatus {
    #[default]
    Unknown,
    Connected,
    Disconnected,
    NotApplicable,
}

/// Combined flags for a `Device`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct DeviceFlags {
    pub if_flags: IfFlags,
    pub connection_status: ConnectionStatus,
}

impl DeviceFlags {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            if_flags: IfFlags::empty(),
            connection_status: ConnectionStatus::Unknown,
        }
    }

    #[must_use]
    pub const fn is_loopback(&self) -> bool {
        self.if_flags.contains(IfFlags::LOOPBACK)
    }

    #[must_use]
    pub const fn is_up(&self) -> bool {
        self.if_flags.contains(IfFlags::UP)
    }

    #[must_use]
    pub const fn is_running(&self) -> bool {
        self.if_flags.contains(IfFlags::RUNNING)
    }

    #[must_use]
    pub const fn is_wireless(&self) -> bool {
        self.if_flags.contains(IfFlags::WIRELESS)
    }
}

/// Network capture device descriptor matching `pcap::Device`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub name: String,
    pub desc: Option<String>,
    pub addresses: Vec<Address>,
    pub flags: DeviceFlags,
}

impl From<Device> for String {
    fn from(d: Device) -> Self {
        d.name
    }
}

impl From<&Device> for Device {
    fn from(d: &Device) -> Self {
        d.clone()
    }
}

impl From<&str> for Device {
    fn from(s: &str) -> Self {
        Self {
            name: s.to_string(),
            desc: None,
            addresses: Vec::new(),
            flags: DeviceFlags::empty(),
        }
    }
}

impl From<String> for Device {
    fn from(name: String) -> Self {
        Self {
            name,
            desc: None,
            addresses: Vec::new(),
            flags: DeviceFlags::empty(),
        }
    }
}

/// Marker state for an unactivated capture handle.
pub struct Inactive;
/// Marker state for an activated live capture handle.
pub struct Active;
/// Marker state for an offline file capture handle.
pub struct Offline;

/// Trait implemented by activated capture states.
pub trait Activated {}
impl Activated for Active {}
impl Activated for Offline {}
