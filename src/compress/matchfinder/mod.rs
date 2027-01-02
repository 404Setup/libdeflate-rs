mod bt;
mod hash_chain;
mod ht;
mod match_len;

pub use self::bt::BtMatchFinder;
pub use self::hash_chain::MatchFinder;
pub use self::ht::HtMatchFinder;

pub const MATCHFINDER_WINDOW_SIZE: usize = 32768;

macro_rules! dispatch_match_len {
    ($strategy:expr, $m:ident => $body:expr) => {{
        use $crate::compress::matchfinder::match_len::*;
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vl",
            target_feature = "avx512bw",
            target_feature = "avx2"
        ))]
        {
            let _ = $strategy;
            type $m = Avx10Strategy;
            $body
        }
        #[cfg(all(
            target_arch = "x86_64",
            not(target_feature = "avx512vl"),
            target_feature = "avx512bw",
            target_feature = "avx2"
        ))]
        {
            let _ = $strategy;
            type $m = Avx512Strategy;
            $body
        }
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx512bw", target_feature = "avx2")),
            target_feature = "avx2"
        ))]
        {
            let _ = $strategy;
            type $m = Avx2Strategy;
            $body
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            let _ = $strategy;
            type $m = NeonStrategy;
            $body
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let _ = $strategy;
            type $m = WasmSimd128Strategy;
            $body
        }
        #[cfg(not(any(
            all(
                target_arch = "x86_64",
                target_feature = "avx2"
            ),
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        match $strategy {
            MatchLenStrategy::Scalar => {
                type $m = ScalarStrategy;
                $body
            }
            #[cfg(target_arch = "x86_64")]
            MatchLenStrategy::Sse2 => {
                type $m = Sse2Strategy;
                $body
            }
            #[cfg(target_arch = "x86_64")]
            MatchLenStrategy::Avx2 => {
                type $m = Avx2Strategy;
                $body
            }
            #[cfg(target_arch = "x86_64")]
            MatchLenStrategy::Avx512 => {
                type $m = Avx512Strategy;
                $body
            }
            #[cfg(target_arch = "x86_64")]
            MatchLenStrategy::Avx10 => {
                type $m = Avx10Strategy;
                $body
            }
            #[cfg(target_arch = "aarch64")]
            MatchLenStrategy::Neon => {
                type $m = NeonStrategy;
                $body
            }
        }
    }};
}

pub(super) use dispatch_match_len;

pub trait MatchFinderTrait {
    fn prepare(&mut self, len: usize);
    fn advance(&mut self, len: usize);
    fn find_match(
        &mut self,
        data: &[u8],
        pos: usize,
        max_depth: usize,
        nice_len: usize,
    ) -> (usize, usize);
    fn skip_match(&mut self, data: &[u8], pos: usize, max_depth: usize, nice_len: usize);
    fn skip_positions(
        &mut self,
        data: &[u8],
        pos: usize,
        count: usize,
        max_depth: usize,
        nice_len: usize,
    ) {
        for i in 0..count {
            let Some(p) = pos.checked_add(i) else {
                break;
            };
            self.skip_match(data, p, max_depth, nice_len);
        }
    }
    fn find_matches_packed(
        &mut self,
        data: &[u8],
        pos: usize,
        max_depth: usize,
        nice_len: usize,
        out: &mut Vec<u32>,
    ) -> (usize, usize);
}

macro_rules! impl_matchfinder_trait {
    ($t:ty,
     find_match($self:ident, $d:ident, $p:ident, $md:ident, $nl:ident) $fm_body:block,
     skip_match($self2:ident, $sd:ident, $sp:ident, $smd:ident, $snl:ident) $sm_body:block,
     skip_positions($self3:ident, $spd:ident, $spp:ident, $spc:ident, $spmd:ident, $spnl:ident) $sp_body:block,
     find_matches_packed($self5:ident, $fpd:ident, $fpp:ident, $fpmd:ident, $fpnl:ident, $fpo:ident) $fp_body:block
    ) => {
        impl MatchFinderTrait for $t {
            fn prepare(&mut self, len: usize) {
                self.prepare(len);
            }

            fn advance(&mut self, len: usize) {
                self.advance(len);
            }

            fn find_match(
                &mut $self,
                $d: &[u8],
                $p: usize,
                $md: usize,
                $nl: usize,
            ) -> (usize, usize) {
                $fm_body
            }

            fn skip_match(&mut $self2, $sd: &[u8], $sp: usize, $smd: usize, $snl: usize) {
                $sm_body
            }

            fn skip_positions(
                &mut $self3,
                $spd: &[u8],
                $spp: usize,
                $spc: usize,
                $spmd: usize,
                $spnl: usize,
            ) {
                $sp_body
            }

            fn find_matches_packed(
                &mut $self5,
                $fpd: &[u8],
                $fpp: usize,
                $fpmd: usize,
                $fpnl: usize,
                $fpo: &mut Vec<u32>,
            ) -> (usize, usize) {
                $fp_body
            }
        }
    };
}

impl_matchfinder_trait!(
    MatchFinder,
    find_match(self, data, pos, max_depth, nice_len) {
        self.find_match(data, pos, max_depth, nice_len)
    },
    skip_match(self, data, pos, _max_depth, _nice_len) {
        self.skip_match(data, pos);
    },
    skip_positions(self, data, pos, count, _max_depth, _nice_len) {
        self.skip_positions(data, pos, count);
    },
    find_matches_packed(self, data, pos, max_depth, nice_len, out) {
        self.find_matches_packed(data, pos, max_depth, nice_len, out)
    }
);

impl_matchfinder_trait!(
    HtMatchFinder,
    find_match(self, data, pos, _max_depth, _nice_len) {
        self.find_match(data, pos)
    },
    skip_match(self, data, pos, _max_depth, _nice_len) {
        self.skip_match(data, pos);
    },
    skip_positions(self, data, pos, count, _max_depth, _nice_len) {
        self.skip_positions(data, pos, count);
    },
    find_matches_packed(self, data, pos, _max_depth, _nice_len, out) {
        let (len, offset) = self.find_match(data, pos);
        if len >= 3 {
            out.push((len as u32) | ((offset as u32) << 16));
            (len, offset)
        } else {
            (0, 0)
        }
    }
);

impl_matchfinder_trait!(
    BtMatchFinder,
    find_match(self, data, pos, max_depth, nice_len) {
        self.find_match(data, pos, max_depth, nice_len)
    },
    skip_match(self, data, pos, max_depth, nice_len) {
        self.skip_match(data, pos, max_depth, nice_len);
    },
    skip_positions(self, data, pos, count, max_depth, nice_len) {
        self.skip_positions(data, pos, count, max_depth, nice_len);
    },
    find_matches_packed(self, data, pos, max_depth, nice_len, out) {
        self.find_matches_packed(data, pos, max_depth, nice_len, out)
    }
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_match_finder_consistency() {
        let mut mf1 = MatchFinder::new();
        let mut mf2 = MatchFinder::new();
        let data = b"abcdeabcdeabcde";
        mf1.prepare(data.len());
        mf2.prepare(data.len());

        let max_depth = 10;
        let mut matches = Vec::new();
        for i in 0..5 {
            mf1.find_match(data, i, max_depth, 258);
            mf2.find_match(data, i, max_depth, 258);
        }

        let (len1, offset1) = mf1.find_match(data, 5, max_depth, 258);
        let (len2, offset2) = mf2.find_matches_packed(data, 5, max_depth, 258, &mut matches);

        assert_eq!(len1, len2);
        assert_eq!(offset1, offset2);
        assert_eq!(len1, 10);
        assert_eq!(offset1, 5);
        assert_eq!(matches.last(), Some(&(10u32 | (5u32 << 16))));
    }

    #[test]
    fn test_skip_match_overflow() {
        MatchFinder::new().skip_match(b"some data", usize::MAX);
        HtMatchFinder::new().skip_match(b"some data", usize::MAX);
        BtMatchFinder::new().skip_match(b"some data", usize::MAX, 10, 258);
    }

    #[test]
    fn test_match_len_selection() {
        let mf = MatchFinder::new();
        let a = b"abcdef";
        let b = b"abcxyz";
        let len = dispatch_match_len!(mf.match_len, M => unsafe {
            M::calc(a.as_ptr(), b.as_ptr(), 6)
        });
        assert_eq!(len, 3);
    }

    #[test]
    fn test_match_len_kernels() {
        #[cfg(target_arch = "x86_64")]
        {
            let mut a = vec![0u8; 300];
            let mut b = vec![0u8; 300];
            for i in 0..300 {
                a[i] = (i % 256) as u8;
                b[i] = (i % 256) as u8;
            }
            for &len in &[0usize, 1, 7, 15, 16, 31, 32, 35, 63, 64, 128, 200, 258] {
                if is_x86_feature_detected!("sse2") {
                    assert_eq!(
                        unsafe { match_len::match_len_sse2(a.as_ptr(), b.as_ptr(), len) },
                        len
                    );
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { match_len::match_len_avx2(a.as_ptr(), b.as_ptr(), len) },
                        len
                    );
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { match_len::match_len_avx512(a.as_ptr(), b.as_ptr(), len) },
                        len
                    );
                }
                if is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512bw") {
                    assert_eq!(
                        unsafe { match_len::match_len_avx10(a.as_ptr(), b.as_ptr(), len) },
                        len
                    );
                }
            }
            for mismatch in [10usize, 20, 31, 32, 34, 40, 70, 100, 130, 199] {
                b[mismatch] = 0xFF;
                if is_x86_feature_detected!("sse2") {
                    assert_eq!(
                        unsafe { match_len::match_len_sse2(a.as_ptr(), b.as_ptr(), 200) },
                        mismatch
                    );
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { match_len::match_len_avx2(a.as_ptr(), b.as_ptr(), 200) },
                        mismatch
                    );
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { match_len::match_len_avx512(a.as_ptr(), b.as_ptr(), 200) },
                        mismatch
                    );
                }
                if is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512bw") {
                    assert_eq!(
                        unsafe { match_len::match_len_avx10(a.as_ptr(), b.as_ptr(), 200) },
                        mismatch
                    );
                }
                b[mismatch] = a[mismatch];
            }
        }
    }

    #[test]
    fn test_match_len_kernels_exhaustive_0_to_258() {
        let mut a = vec![0u8; 270];
        let mut b = vec![0u8; 270];
        for i in 0..270 {
            a[i] = (i.wrapping_mul(37) ^ 0x5A) as u8;
            b[i] = a[i];
        }
        for max_len in 0usize..=258 {
            // All-equal case
            assert_eq!(unsafe { match_len::match_len_sw(a.as_ptr(), b.as_ptr(), max_len) }, max_len);
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse2") {
                    assert_eq!(unsafe { match_len::match_len_sse2(a.as_ptr(), b.as_ptr(), max_len) }, max_len);
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(unsafe { match_len::match_len_avx2(a.as_ptr(), b.as_ptr(), max_len) }, max_len);
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx2") {
                    assert_eq!(unsafe { match_len::match_len_avx512(a.as_ptr(), b.as_ptr(), max_len) }, max_len);
                }
                if is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512bw") {
                    assert_eq!(unsafe { match_len::match_len_avx10(a.as_ptr(), b.as_ptr(), max_len) }, max_len);
                }
            }
            // Every mismatch position 0..max_len
            for mismatch in 0..max_len {
                b[mismatch] ^= 0xFF;
                assert_eq!(unsafe { match_len::match_len_sw(a.as_ptr(), b.as_ptr(), max_len) }, mismatch);
                #[cfg(target_arch = "x86_64")]
                {
                    if is_x86_feature_detected!("sse2") {
                        assert_eq!(unsafe { match_len::match_len_sse2(a.as_ptr(), b.as_ptr(), max_len) }, mismatch);
                    }
                    if is_x86_feature_detected!("avx2") {
                        assert_eq!(unsafe { match_len::match_len_avx2(a.as_ptr(), b.as_ptr(), max_len) }, mismatch);
                    }
                    if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx2") {
                        assert_eq!(unsafe { match_len::match_len_avx512(a.as_ptr(), b.as_ptr(), max_len) }, mismatch);
                    }
                    if is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512bw") {
                        assert_eq!(unsafe { match_len::match_len_avx10(a.as_ptr(), b.as_ptr(), max_len) }, mismatch);
                    }
                }
                b[mismatch] = a[mismatch];
            }
        }
    }
}
