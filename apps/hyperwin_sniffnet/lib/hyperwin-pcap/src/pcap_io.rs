//! Pure-Rust offline reader for classic `.pcap` (micro/nanosecond, LE/BE) and `.pcapng`,
//! plus classic `.pcap` `Savefile` writer.

use crate::types::{Error, Linktype, Packet, PacketHeader, Timeval};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

pub struct OfflineReader {
    link_type: Linktype,
    packets: PcapFormat,
    read_count: u32,
}

enum PcapFormat {
    Classic {
        data: Vec<u8>,
        pos: usize,
        big_endian: bool,
        nanos: bool,
    },
    PcapNg {
        data: Vec<u8>,
        pos: usize,
        big_endian: bool,
        if_links: Vec<(Linktype, u64)>,
    },
}

impl OfflineReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        let mut f = File::open(path).map_err(|e| Error::PcapError(e.to_string()))?;
        let mut data = Vec::new();
        f.read_to_end(&mut data)
            .map_err(|e| Error::PcapError(e.to_string()))?;
        if data.len() < 4 {
            return Err(Error::PcapError("capture file too short".into()));
        }
        let magic_le = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        match magic_le {
            0xA1B2_C3D4 | 0xD4C3_B2A1 | 0xA1B2_3C4D | 0x4D3C_B2A1 => {
                if data.len() < 24 {
                    return Err(Error::PcapError("truncated pcap global header".into()));
                }
                let big_endian = magic_le == 0xD4C3_B2A1 || magic_le == 0x4D3C_B2A1;
                let nanos = magic_le == 0xA1B2_3C4D || magic_le == 0x4D3C_B2A1;
                let link_raw = read_u32(&data[20..24], big_endian);
                Ok(Self {
                    link_type: Linktype(link_raw as i32),
                    packets: PcapFormat::Classic {
                        data,
                        pos: 24,
                        big_endian,
                        nanos,
                    },
                    read_count: 0,
                })
            }
            0x0A0D_0D0A => {
                let mut reader = Self {
                    link_type: Linktype::ETHERNET,
                    packets: PcapFormat::PcapNg {
                        data,
                        pos: 0,
                        big_endian: false,
                        if_links: Vec::new(),
                    },
                    read_count: 0,
                };
                reader.peek_first_ng_linktype();
                Ok(reader)
            }
            _ => Err(Error::PcapError(format!(
                "unrecognized capture file magic 0x{magic_le:08x}"
            ))),
        }
    }

    fn peek_first_ng_linktype(&mut self) {
        let mut first_link = None;
        if let PcapFormat::PcapNg {
            data,
            if_links,
            ..
        } = &mut self.packets
        {
            let mut pos = 0usize;
            let mut big_endian = false;
            while pos + 12 <= data.len() {
                let btype_le = u32::from_le_bytes([
                    data[pos],
                    data[pos + 1],
                    data[pos + 2],
                    data[pos + 3],
                ]);
                if btype_le == 0x0A0D_0D0A {
                    let bom_le = u32::from_le_bytes([
                        data[pos + 8],
                        data[pos + 9],
                        data[pos + 10],
                        data[pos + 11],
                    ]);
                    big_endian = bom_le == 0x4D3C_2B1A;
                }
                let btype = read_u32(&data[pos..pos + 4], big_endian);
                let blen = read_u32(&data[pos + 4..pos + 8], big_endian) as usize;
                if blen < 12 || pos + blen > data.len() {
                    break;
                }
                if btype == 1 && blen >= 20 {
                    let lt = read_u16(&data[pos + 8..pos + 10], big_endian) as i32;
                    let res = parse_ng_tsresol(&data[pos + 16..pos + blen - 4]);
                    let link = Linktype(lt);
                    if first_link.is_none() {
                        first_link = Some(link);
                    }
                    if_links.push((link, res));
                }
                pos += blen;
            }
        }
        if let Some(lt) = first_link {
            self.link_type = lt;
        }
    }

    pub fn link_type(&self) -> Linktype {
        self.link_type
    }

    pub fn received(&self) -> u32 {
        self.read_count
    }

    pub fn next_owned(&mut self) -> Result<(PacketHeader, Vec<u8>), Error> {
        let res = match &mut self.packets {
            PcapFormat::Classic {
                data,
                pos,
                big_endian,
                nanos,
            } => {
                if *pos + 16 > data.len() {
                    return Err(Error::NoMorePackets);
                }
                let tv_sec = read_u32(&data[*pos..*pos + 4], *big_endian) as i64;
                let sub = read_u32(&data[*pos + 4..*pos + 8], *big_endian) as i64;
                let caplen = read_u32(&data[*pos + 8..*pos + 12], *big_endian);
                let origlen = read_u32(&data[*pos + 12..*pos + 16], *big_endian);
                *pos += 16;
                let end = pos.saturating_add(caplen as usize);
                if end > data.len() {
                    return Err(Error::NoMorePackets);
                }
                let bytes = data[*pos..end].to_vec();
                *pos = end;
                let tv_usec = if *nanos { sub / 1_000 } else { sub };
                Ok((
                    PacketHeader {
                        ts: Timeval { tv_sec, tv_usec },
                        caplen,
                        len: origlen,
                    },
                    bytes,
                ))
            }
            PcapFormat::PcapNg {
                data,
                pos,
                big_endian,
                if_links,
            } => loop {
                if *pos + 12 > data.len() {
                    return Err(Error::NoMorePackets);
                }
                let btype_le = u32::from_le_bytes([
                    data[*pos],
                    data[*pos + 1],
                    data[*pos + 2],
                    data[*pos + 3],
                ]);
                if btype_le == 0x0A0D_0D0A {
                    let bom_le = u32::from_le_bytes([
                        data[*pos + 8],
                        data[*pos + 9],
                        data[*pos + 10],
                        data[*pos + 11],
                    ]);
                    *big_endian = bom_le == 0x4D3C_2B1A;
                }
                let btype = read_u32(&data[*pos..*pos + 4], *big_endian);
                let blen = read_u32(&data[*pos + 4..*pos + 8], *big_endian) as usize;
                if blen < 12 || *pos + blen > data.len() {
                    return Err(Error::NoMorePackets);
                }
                let block_start = *pos;
                *pos += blen;
                if btype == 6 && blen >= 32 {
                    // Enhanced Packet Block (EPB)
                    let if_id = read_u32(&data[block_start + 8..block_start + 12], *big_endian) as usize;
                    let ts_hi = read_u32(&data[block_start + 12..block_start + 16], *big_endian) as u64;
                    let ts_lo = read_u32(&data[block_start + 16..block_start + 20], *big_endian) as u64;
                    let caplen = read_u32(&data[block_start + 20..block_start + 24], *big_endian);
                    let origlen = read_u32(&data[block_start + 24..block_start + 28], *big_endian);
                    let pstart = block_start + 28;
                    let pend = pstart.saturating_add(caplen as usize);
                    if pend > block_start + blen - 4 {
                        continue;
                    }
                    let ts_units = (ts_hi << 32) | ts_lo;
                    let units_per_sec = if_links
                        .get(if_id)
                        .map(|&(_, r)| r)
                        .unwrap_or(1_000_000)
                        .max(1);
                    let tv_sec = (ts_units / units_per_sec) as i64;
                    let rem = ts_units % units_per_sec;
                    let tv_usec = ((rem as u128 * 1_000_000) / units_per_sec as u128) as i64;
                    break Ok((
                        PacketHeader {
                            ts: Timeval { tv_sec, tv_usec },
                            caplen,
                            len: origlen,
                        },
                        data[pstart..pend].to_vec(),
                    ));
                } else if btype == 3 && blen >= 16 {
                    // Simple Packet Block (SPB)
                    let origlen = read_u32(&data[block_start + 8..block_start + 12], *big_endian);
                    let avail = blen.saturating_sub(16);
                    let caplen = (origlen as usize).min(avail) as u32;
                    let pstart = block_start + 12;
                    break Ok((
                        PacketHeader {
                            ts: Timeval::default(),
                            caplen,
                            len: origlen,
                        },
                        data[pstart..pstart + caplen as usize].to_vec(),
                    ));
                }
            },
        };
        if res.is_ok() {
            self.read_count = self.read_count.saturating_add(1);
        }
        res
    }
}

fn parse_ng_tsresol(opts: &[u8]) -> u64 {
    let mut i = 0;
    while i + 4 <= opts.len() {
        let code = u16::from_le_bytes([opts[i], opts[i + 1]]);
        let len = u16::from_le_bytes([opts[i + 2], opts[i + 3]]) as usize;
        i += 4;
        if code == 0 {
            break;
        }
        if code == 9 && len >= 1 && i < opts.len() {
            let b = opts[i];
            if (b & 0x80) != 0 {
                let exp = (b & 0x7F) as u32;
                return 1u64.checked_shl(exp).unwrap_or(1_000_000);
            }
            return 10u64.checked_pow(u32::from(b)).unwrap_or(1_000_000);
        }
        let padded = (len + 3) & !3;
        i = i.saturating_add(padded);
    }
    1_000_000
}

#[inline]
fn read_u16(b: &[u8], be: bool) -> u16 {
    if be {
        u16::from_be_bytes([b[0], b[1]])
    } else {
        u16::from_le_bytes([b[0], b[1]])
    }
}

#[inline]
fn read_u32(b: &[u8], be: bool) -> u32 {
    if be {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

/// Classic `.pcap` dump writer matching `pcap::Savefile`.
pub struct Savefile {
    writer: BufWriter<File>,
}

impl Savefile {
    pub(crate) fn create<P: AsRef<Path>>(
        path: P,
        snaplen: u32,
        link: Linktype,
    ) -> Result<Self, Error> {
        let f = File::create(path).map_err(|e| Error::PcapError(e.to_string()))?;
        let mut writer = BufWriter::new(f);
        let mut gh = [0u8; 24];
        gh[0..4].copy_from_slice(&0xA1B2_C3D4u32.to_le_bytes());
        gh[4..6].copy_from_slice(&2u16.to_le_bytes());
        gh[6..8].copy_from_slice(&4u16.to_le_bytes());
        gh[16..20].copy_from_slice(&snaplen.max(64).to_le_bytes());
        gh[20..24].copy_from_slice(&(link.0 as u32).to_le_bytes());
        writer
            .write_all(&gh)
            .map_err(|e| Error::PcapError(e.to_string()))?;
        Ok(Self { writer })
    }

    pub fn write(&mut self, packet: &Packet<'_>) {
        let mut ph = [0u8; 16];
        ph[0..4].copy_from_slice(&(packet.header.ts.tv_sec as u32).to_le_bytes());
        ph[4..8].copy_from_slice(&(packet.header.ts.tv_usec as u32).to_le_bytes());
        let caplen = packet.data.len() as u32;
        ph[8..12].copy_from_slice(&caplen.to_le_bytes());
        ph[12..16].copy_from_slice(&packet.header.len.max(caplen).to_le_bytes());
        let _ = self.writer.write_all(&ph);
        let _ = self.writer.write_all(packet.data);
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        self.writer
            .flush()
            .map_err(|e| Error::PcapError(e.to_string()))
    }
}

impl Drop for Savefile {
    fn drop(&mut self) {
        let _ = self.writer.flush();
    }
}
