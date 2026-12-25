//! Zero-allocation 1024-bit SWAR Bloom prefilter with `BalTrit64` summary digest.
//! Used ahead of `HashSet<IpAddr>` / `JointPrefixSet<IpNet>` on the packet hot loop.

use std::net::IpAddr;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_io::splitmix64;

const WORDS: usize = 16; // 16 * 64 = 1024 bits (2 cache lines)

#[derive(Clone, Debug)]
pub struct SwarIpBloom {
    bits: [u64; WORDS],
    digest: BalTrit64,
    count: usize,
}

impl Default for SwarIpBloom {
    fn default() -> Self {
        Self::new()
    }
}

impl SwarIpBloom {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bits: [0u64; WORDS],
            digest: BalTrit64::ZERO,
            count: 0,
        }
    }

    #[inline]
    fn hash_ip(ip: IpAddr) -> u64 {
        match ip {
            IpAddr::V4(v4) => splitmix64(u64::from(u32::from(v4)) ^ 0x4E54_4950_0000_0004),
            IpAddr::V6(v6) => {
                let raw = u128::from(v6);
                let lo = splitmix64(raw as u64 ^ 0x4E54_4950_0000_0006);
                let hi = splitmix64((raw >> 64) as u64 ^ 0x9E37_79B9_7F4A_7C15);
                lo ^ hi.rotate_left(17)
            }
        }
    }

    #[inline]
    fn probes(h1: u64) -> [(usize, u64); 3] {
        let h2 = splitmix64(h1);
        let h3 = h1.wrapping_add(h2.rotate_left(23));
        [
            (((h1 as usize) & (WORDS - 1)), 1u64 << ((h1 >> 4) & 63)),
            (((h2 as usize) & (WORDS - 1)), 1u64 << ((h2 >> 4) & 63)),
            (((h3 as usize) & (WORDS - 1)), 1u64 << ((h3 >> 4) & 63)),
        ]
    }

    #[inline]
    pub fn insert(&mut self, ip: IpAddr) {
        let h = Self::hash_ip(ip);
        for (w, mask) in Self::probes(h) {
            self.bits[w] |= mask;
        }
        let pos = self.digest.pos | (1u64 << (h & 63));
        let neg = self.digest.neg | (1u64 << ((h >> 6) & 63));
        self.digest = BalTrit64::new(pos, neg & !pos);
        self.count = self.count.saturating_add(1);
    }

    /// Returns `false` if `ip` is definitively NOT in the blacklist set.
    #[inline]
    #[must_use]
    pub fn might_contain(&self, ip: IpAddr) -> bool {
        if self.count == 0 {
            return false;
        }
        let h = Self::hash_ip(ip);
        let p = Self::probes(h);
        ((self.bits[p[0].0] & p[0].1) != 0)
            & ((self.bits[p[1].0] & p[1].1) != 0)
            & ((self.bits[p[2].0] & p[2].1) != 0)
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub const fn count(&self) -> usize {
        self.count
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub const fn digest(&self) -> BalTrit64 {
        self.digest
    }
}
