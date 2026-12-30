//! Half-float conversion matching Godot's `MResource::float_to_half` and
//! `MResource::half_to_uint32` exactly (subnormals flush to zero).

/// Convert an f32 to IEEE 754 half-precision bits, matching Godot's behavior:
/// subnormal inputs become zero, NaN mantissa is preserved, overflow becomes
/// infinity.
pub fn float_to_half(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = (x >> 31) as u16;
    let mantissa = x & ((1 << 23) - 1);
    let exponent = x & (0xFF << 23);

    if exponent >= 0x4780_0000 {
        // NaN or overflow -> Inf/NaN in half
        let m = if mantissa != 0 && exponent == (0xFF << 23) {
            (1 << 23) - 1
        } else {
            0
        };
        (sign << 15) | (0x1F << 10) | ((m >> 13) as u16)
    } else if exponent <= 0x3800_0000 {
        // Subnormals do not work for 3D; convert to zero (matches Godot).
        0
    } else {
        (sign << 15) | (((exponent - 0x3800_0000) >> 13) as u16) | ((mantissa >> 13) as u16)
    }
}

/// Convert IEEE 754 half-precision bits to f32 bits, matching Godot's
/// `half_to_uint32`.
pub fn half_to_uint32(h: u16) -> u32 {
    let h_exp = h & 0x7C00;
    let f_sgn = ((h as u32) & 0x8000) << 16;
    match h_exp {
        0x0000 => {
            let h_sig = h & 0x03FF;
            if h_sig == 0 {
                return f_sgn;
            }
            // Subnormal
            let mut sig = (h_sig as u32) << 1;
            let mut exp = h_exp as u32;
            while sig & 0x0400 == 0 {
                sig <<= 1;
                exp += 1;
            }
            let f_exp = (127 - 15 - exp) << 23;
            let f_sig = (sig & 0x03FF) << 13;
            f_sgn + f_exp + f_sig
        }
        0x7C00 => {
            // Inf or NaN
            f_sgn + 0x7F80_0000 + (((h as u32) & 0x03FF) << 13)
        }
        _ => {
            // Normalized
            f_sgn + ((((h as u32) & 0x7FFF) + 0x1C000) << 13)
        }
    }
}

/// Convert IEEE 754 half-precision bits to f32.
pub fn half_to_float(h: u16) -> f32 {
    f32::from_bits(half_to_uint32(h))
}

/// The largest finite half float `<= v`, or `None` if there is none.
pub fn half_floor(v: f32) -> Option<u16> {
    // `float_to_half` truncates toward zero (and flushes tiny values to zero),
    // so only a result above `v` needs one step down.
    let h = float_to_half(v);
    let h = if half_to_float(h) <= v {
        h
    } else if h == 0 {
        0x8001
    } else if h & 0x8000 == 0 {
        h - 1
    } else {
        h + 1
    };
    half_to_float(h).is_finite().then_some(h)
}

/// The smallest finite half float `>= v`, or `None` if there is none.
pub fn half_ceil(v: f32) -> Option<u16> {
    half_floor(-v).map(|h| h ^ 0x8000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_roundtrip() {
        assert_eq!(float_to_half(0.0), 0);
        assert_eq!(half_to_float(0), 0.0);
    }

    #[test]
    fn one_roundtrip() {
        let h = float_to_half(1.0);
        assert_eq!(h, 0x3C00);
        assert_eq!(half_to_float(h), 1.0);
    }

    #[test]
    fn subnormal_flushes_to_zero() {
        assert_eq!(float_to_half(1e-10), 0);
        assert_eq!(float_to_half(-1e-10), 0);
    }

    #[test]
    fn infinity() {
        let h = float_to_half(f32::INFINITY);
        assert_eq!(h, 0x7C00);
        assert!(half_to_float(h).is_infinite());
    }

    #[test]
    fn nan() {
        let h = float_to_half(f32::NAN);
        assert!(half_to_float(h).is_nan());
    }

    #[test]
    fn directed_rounding_brackets_the_value() {
        for v in [
            0.0f32, 1e-10, -1e-10, 0.1, -0.1, 1234.567, -1234.567, 65504.0,
        ] {
            let lo = half_to_float(half_floor(v).unwrap());
            let hi = half_to_float(half_ceil(v).unwrap());
            assert!(lo <= v && v <= hi, "{v}: [{lo}, {hi}]");
        }
        assert_eq!(half_ceil(70000.0), None);
        assert_eq!(half_floor(-70000.0), None);
    }

    #[test]
    fn negative() {
        let h = float_to_half(-2.5);
        assert_eq!(half_to_float(h), -2.5);
    }
}
