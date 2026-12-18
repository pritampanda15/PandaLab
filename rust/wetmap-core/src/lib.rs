//! PandaLab Core — Scientifically rigorous Rust/WASM numerical kernels.
//!
//! Exports four hot-path algorithms for browser & desktop analysis studios:
//! - [`bin_density_2d`]: 2D histogram binning with optional 3x3 binomial Gaussian blur (FlowMap)
//! - [`fft_radix2`]: In-place Cooley-Tukey radix-2 decimation-in-time complex FFT (NMRMap)
//! - [`rolling_ball_bg`]: Separable morphological rolling-ball background subtraction (BlotMap / GelMap)
//! - [`asinh_transform`]: Biexponential inverse hyperbolic sine cytometry transform (FlowMap)

use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

/// Bin 2D normalized coordinates `xs, ys ∈ [0, 1]` onto a `grid_size × grid_size` density grid.
///
/// Follows image/canvas row orientation (`y = 1.0` maps to row `0`, `y = 0.0` maps to row `grid_size - 1`)
/// to match FlowMap biaxial density plots. Points outside `[0, 1]` or non-finite values are skipped.
///
/// When `smooth` is `true`, applies a separable 3×3 binomial Gaussian filter
/// `([1, 2, 1] ⊗ [1, 2, 1]) / 16` with clamped-edge boundary conditions.
#[wasm_bindgen]
pub fn bin_density_2d(xs: &[f32], ys: &[f32], grid_size: usize, smooth: bool) -> Vec<f32> {
    if grid_size == 0 {
        return Vec::new();
    }

    let n = xs.len().min(ys.len());
    let total = grid_size * grid_size;
    let mut grid = vec![0.0_f32; total];
    let scale = if grid_size > 1 {
        (grid_size - 1) as f64
    } else {
        0.0
    };

    for i in 0..n {
        let x = xs[i];
        let y = ys[i];
        if !x.is_finite() || !y.is_finite() || !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y)
        {
            continue;
        }
        let gx = (((x as f64) * scale).floor() as usize).min(grid_size - 1);
        let gy = (((1.0_f64 - (y as f64)) * scale).floor() as usize).min(grid_size - 1);
        grid[gy * grid_size + gx] += 1.0;
    }

    if !smooth || grid_size < 2 {
        return grid;
    }

    // Separable 3x3 binomial Gaussian smoothing: [1, 2, 1]/4 horizontal, then vertical.
    let mut tmp = vec![0.0_f32; total];
    for y in 0..grid_size {
        let row = y * grid_size;
        for x in 0..grid_size {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(grid_size - 1);
            tmp[row + x] = 0.25 * (grid[row + xm] + 2.0 * grid[row + x] + grid[row + xp]);
        }
    }

    let mut out = vec![0.0_f32; total];
    for y in 0..grid_size {
        let ym = y.saturating_sub(1) * grid_size;
        let yc = y * grid_size;
        let yp = (y + 1).min(grid_size - 1) * grid_size;
        for x in 0..grid_size {
            out[yc + x] = 0.25 * (tmp[ym + x] + 2.0 * tmp[yc + x] + tmp[yp + x]);
        }
    }

    out
}

/// Core pure-Rust in-place Cooley-Tukey radix-2 forward complex FFT:
/// `X[k] = Σ_{m=0}^{N-1} x[m] · exp(-i · 2π · k · m / N)`.
///
/// Uses `f64` twiddle factors precomputed per butterfly stage to prevent cumulative drift on
/// large NMR FIDs while operating in-place on `f32` buffers.
pub fn fft_radix2_core(re: &mut [f32], im: &mut [f32]) -> Result<(), &'static str> {
    if re.len() != im.len() {
        return Err("fft_radix2: real and imaginary slices must have identical length");
    }
    let n = re.len();
    if n <= 1 {
        return Ok(());
    }
    if !n.is_power_of_two() {
        return Err("fft_radix2: input length must be a power of 2");
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Iterative decimation-in-time butterfly stages
    let mut len = 2usize;
    let mut tw_re = Vec::with_capacity(n >> 1);
    let mut tw_im = Vec::with_capacity(n >> 1);

    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f64);
        tw_re.clear();
        tw_im.clear();
        for k in 0..half {
            let theta = ang * (k as f64);
            tw_re.push(theta.cos());
            tw_im.push(theta.sin());
        }

        let mut i = 0;
        while i < n {
            for k in 0..half {
                let w_re = tw_re[k];
                let w_im = tw_im[k];
                let idx_even = i + k;
                let idx_odd = idx_even + half;

                let u_re = re[idx_even] as f64;
                let u_im = im[idx_even] as f64;
                let o_re = re[idx_odd] as f64;
                let o_im = im[idx_odd] as f64;

                let v_re = o_re * w_re - o_im * w_im;
                let v_im = o_re * w_im + o_im * w_re;

                re[idx_even] = (u_re + v_re) as f32;
                im[idx_even] = (u_im + v_im) as f32;
                re[idx_odd] = (u_re - v_re) as f32;
                im[idx_odd] = (u_im - v_im) as f32;
            }
            i += len;
        }
        len <<= 1;
    }

    Ok(())
}

/// In-place Cooley-Tukey radix-2 forward complex FFT exported to WebAssembly.
#[wasm_bindgen]
pub fn fft_radix2(re: &mut [f32], im: &mut [f32]) -> Result<(), JsValue> {
    fft_radix2_core(re, im).map_err(|msg| JsValue::from_str(msg))
}

/// Morphological rolling-ball background subtraction (Sternberg separable spherical opening).
///
/// Estimates the smooth background envelope `B(x, y)` via exact 4-pass separable grayscale
/// morphological opening (`erode_x → erode_y → dilate_x → dilate_y`) with a semicircular
/// structuring element of pixel `radius`, intensity-scaled to `(max - min) / 255` so the
/// operator is affine-invariant across `[0, 1]`, 8-bit `[0, 255]`, and 16-bit `[0, 65535]`
/// images.
///
/// Assumes bright foreground signal on a darker background; for dark bands on a bright PVDF
/// chemiluminescence membrane, invert (`max - lum`) prior to calling.
///
/// Returns the non-negative background-subtracted signal `max(0, gray - B)`.
#[wasm_bindgen]
pub fn rolling_ball_bg(gray: &[f32], width: usize, height: usize, radius: f32) -> Vec<f32> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let n = match width.checked_mul(height) {
        Some(v) if v <= gray.len() => v,
        _ => return Vec::new(),
    };

    if !radius.is_finite() || radius <= 0.0 {
        return vec![0.0_f32; n];
    }

    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &v in &gray[..n] {
        if v.is_finite() {
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
    }

    let range = vmax - vmin;
    if !vmin.is_finite() || !vmax.is_finite() || range <= 1e-12 {
        return vec![0.0_f32; n];
    }

    let z_scale = (range as f64) / 255.0;
    let r = radius as f64;
    let r2 = r * r;
    let max_span = width.max(height);
    let r_int = (r.ceil() as usize).clamp(1, max_span);

    // Non-negative drop profile: drop[d] = (R - sqrt(max(0, R^2 - d^2))) * z_scale
    let mut drop = vec![0.0_f32; r_int + 1];
    for (d, slot) in drop.iter_mut().enumerate() {
        let df = d as f64;
        let h = (r2 - df * df).max(0.0).sqrt();
        *slot = ((r - h) * z_scale) as f32;
    }

    // Sanitize non-finite pixels to vmin
    let mut src = vec![0.0_f32; n];
    for i in 0..n {
        let v = gray[i];
        src[i] = if v.is_finite() { v } else { vmin };
    }

    // Pass 1: Horizontal grayscale erosion: e_row[y, x] = min_{|dx| <= r} (src[y, x + dx] + drop[|dx|])
    let mut e_row = vec![0.0_f32; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let x0 = x.saturating_sub(r_int);
            let x1 = (x + r_int).min(width - 1);
            let mut m = f32::INFINITY;
            for xi in x0..=x1 {
                let d = xi.abs_diff(x);
                let cand = src[row + xi] + drop[d];
                if cand < m {
                    m = cand;
                }
            }
            e_row[row + x] = m;
        }
    }

    // Pass 2: Vertical grayscale erosion: e[y, x] = min_{|dy| <= r} (e_row[y + dy, x] + drop[|dy|])
    let mut eroded = vec![0.0_f32; n];
    for y in 0..height {
        let y0 = y.saturating_sub(r_int);
        let y1 = (y + r_int).min(height - 1);
        let dst_row = y * width;
        for x in 0..width {
            let mut m = f32::INFINITY;
            for yi in y0..=y1 {
                let d = yi.abs_diff(y);
                let cand = e_row[yi * width + x] + drop[d];
                if cand < m {
                    m = cand;
                }
            }
            eroded[dst_row + x] = m;
        }
    }

    // Pass 3: Horizontal grayscale dilation: d_row[y, x] = max_{|dx| <= r} (eroded[y, x + dx] - drop[|dx|])
    let mut d_row = vec![0.0_f32; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let x0 = x.saturating_sub(r_int);
            let x1 = (x + r_int).min(width - 1);
            let mut m = f32::NEG_INFINITY;
            for xi in x0..=x1 {
                let d = xi.abs_diff(x);
                let cand = eroded[row + xi] - drop[d];
                if cand > m {
                    m = cand;
                }
            }
            d_row[row + x] = m;
        }
    }

    // Pass 4: Vertical grayscale dilation + top-hat subtraction: out = max(0, src - bg)
    let mut out = vec![0.0_f32; n];
    for y in 0..height {
        let y0 = y.saturating_sub(r_int);
        let y1 = (y + r_int).min(height - 1);
        let dst_row = y * width;
        for x in 0..width {
            let mut bg = f32::NEG_INFINITY;
            for yi in y0..=y1 {
                let d = yi.abs_diff(y);
                let cand = d_row[yi * width + x] - drop[d];
                if cand > bg {
                    bg = cand;
                }
            }
            let diff = src[dst_row + x] - bg;
            out[dst_row + x] = if diff > 0.0 { diff } else { 0.0 };
        }
    }

    out
}

/// Biexponential inverse hyperbolic sine transformation: `asinh(x / cofactor)`.
///
/// Standard cytometry fluorescence linearization near zero with logarithmic compression at
/// high intensities (Parks et al., Cytometry A 2006). Defaults to `cofactor = 150.0` if
/// non-positive or non-finite.
#[wasm_bindgen]
pub fn asinh_transform(vals: &[f32], cofactor: f32) -> Vec<f32> {
    let c = if cofactor.is_finite() && cofactor > 0.0 {
        cofactor as f64
    } else {
        150.0
    };
    vals.iter()
        .map(|&v| {
            if v.is_finite() {
                ((v as f64) / c).asinh() as f32
            } else {
                0.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bin_density_2d_exact_and_smoothed() {
        let xs = [0.0_f32, 0.5, 0.5, 1.0, -0.2, 1.5, f32::NAN];
        let ys = [0.0_f32, 0.5, 0.5, 1.0, 0.5, 0.5, 0.5];

        let raw = bin_density_2d(&xs, &ys, 5, false);
        assert_eq!(raw.len(), 25);
        // Only 4 valid points in [0, 1]
        let sum: f32 = raw.iter().sum();
        assert!((sum - 4.0).abs() < 1e-6);
        // (0.0, 0.0) -> gx=0, gy=4
        assert_eq!(raw[4 * 5 + 0], 1.0);
        // (0.5, 0.5) -> gx=2, gy=2 (count = 2)
        assert_eq!(raw[2 * 5 + 2], 2.0);
        // (1.0, 1.0) -> gx=4, gy=0
        assert_eq!(raw[0 * 5 + 4], 1.0);

        let sm = bin_density_2d(&xs, &ys, 5, true);
        assert_eq!(sm.len(), 25);
        // Center pixel (2, 2) has value 2, all 8 neighbors 0 -> 2 * 4/16 = 0.5
        assert!((sm[2 * 5 + 2] - 0.5).abs() < 1e-6);
        // Orthogonal neighbor (2, 1) -> 2 * 2/16 = 0.25
        assert!((sm[1 * 5 + 2] - 0.25).abs() < 1e-6);
        // Diagonal neighbor (1, 1) -> 2 * 1/16 = 0.125
        assert!((sm[1 * 5 + 1] - 0.125).abs() < 1e-6);
    }

    #[test]
    fn test_bin_density_2d_empty_grid() {
        assert!(bin_density_2d(&[0.5], &[0.5], 0, true).is_empty());
        assert_eq!(bin_density_2d(&[0.5, 0.2], &[0.1, 0.9], 1, true), vec![2.0]);
    }

    #[test]
    fn test_fft_radix2_impulse_and_cosine_and_parseval() {
        // 1. Unit impulse -> flat spectrum of all 1 + 0i
        let mut re = vec![1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut im = vec![0.0_f32; 8];
        fft_radix2_core(&mut re, &mut im).unwrap();
        for k in 0..8 {
            assert!((re[k] - 1.0).abs() < 1e-6);
            assert!(im[k].abs() < 1e-6);
        }

        // 2. Pure cosine at frequency bin f = 3, N = 32 -> peaks of N/2 = 16 at k=3 and k=29
        let n = 32usize;
        let mut cos_re = vec![0.0_f32; n];
        let mut cos_im = vec![0.0_f32; n];
        for m in 0..n {
            cos_re[m] = (2.0 * PI * 3.0 * (m as f64) / (n as f64)).cos() as f32;
        }
        let time_energy: f64 = cos_re.iter().map(|&v| (v as f64).powi(2)).sum();
        fft_radix2_core(&mut cos_re, &mut cos_im).unwrap();
        assert!((cos_re[3] - 16.0).abs() < 1e-4);
        assert!((cos_re[n - 3] - 16.0).abs() < 1e-4);
        assert!(cos_im[3].abs() < 1e-4);
        for k in 0..n {
            if k != 3 && k != n - 3 {
                assert!(cos_re[k].abs() < 1e-4);
                assert!(cos_im[k].abs() < 1e-4);
            }
        }
        // Parseval's theorem: sum |X_k|^2 == N * sum |x_m|^2
        let freq_energy: f64 = cos_re
            .iter()
            .zip(cos_im.iter())
            .map(|(&r, &i)| (r as f64).powi(2) + (i as f64).powi(2))
            .sum();
        assert!((freq_energy - (n as f64) * time_energy).abs() < 1e-2);

        // 3. Rejects non-power-of-2 and mismatched lengths
        let mut bad_re = vec![1.0_f32; 6];
        let mut bad_im = vec![0.0_f32; 6];
        assert!(fft_radix2_core(&mut bad_re, &mut bad_im).is_err());
        let mut short_im = vec![0.0_f32; 4];
        assert!(fft_radix2_core(&mut bad_re, &mut short_im).is_err());
    }

    #[test]
    fn test_rolling_ball_bg_constant_slope_and_band() {
        let w = 64usize;
        let h = 48usize;

        // 1. Constant image -> strictly 0 everywhere
        let flat = vec![120.0_f32; w * h];
        let flat_sub = rolling_ball_bg(&flat, w, h, 15.0);
        assert_eq!(flat_sub.len(), w * h);
        assert!(flat_sub.iter().all(|&v| v == 0.0));

        // 2. Smooth sloping background + narrow bright Western blot band
        let mut img = vec![0.0_f32; w * h];
        let cx = 32.0_f32;
        let cy = 24.0_f32;
        for y in 0..h {
            for x in 0..w {
                let bg = 30.0 + 0.25 * (x as f32) + 0.20 * (y as f32);
                let dx = (x as f32 - cx) / 4.0;
                let dy = (y as f32 - cy) / 2.5;
                let band = 180.0 * (-(dx * dx + dy * dy)).exp();
                img[y * w + x] = bg + band;
            }
        }

        let sub = rolling_ball_bg(&img, w, h, 18.0);
        assert!(sub.iter().all(|&v| v >= 0.0));

        // Far background pixels should be reduced close to zero
        let corner = sub[4 * w + 4];
        let far_right = sub[(h - 5) * w + (w - 5)];
        assert!(corner < 1.0, "expected corner bg < 1.0, got {corner}");
        assert!(far_right < 1.0, "expected far_right bg < 1.0, got {far_right}");

        // Band peak height should be largely preserved (~180 above sloping background)
        let peak = sub[24 * w + 32];
        assert!(
            peak > 165.0 && peak <= 181.0,
            "expected preserved band peak ~180, got {peak}"
        );

        // 3. Affine scale invariance: scaling intensities by 1/255 scales output by 1/255
        let img_norm: Vec<f32> = img.iter().map(|&v| v / 255.0).collect();
        let sub_norm = rolling_ball_bg(&img_norm, w, h, 18.0);
        for i in 0..(w * h) {
            assert!(
                (sub_norm[i] * 255.0 - sub[i]).abs() < 1e-3,
                "scale invariance mismatch at {i}: {} vs {}",
                sub_norm[i] * 255.0,
                sub[i]
            );
        }
    }

    #[test]
    fn test_asinh_transform_properties() {
        let vals = [-1500.0_f32, -150.0, 0.0, 150.0, 1500.0, 15000.0];
        let out = asinh_transform(&vals, 150.0);
        assert_eq!(out.len(), vals.len());
        assert_eq!(out[2], 0.0);
        // Odd symmetry: asinh(-x) == -asinh(x)
        assert!((out[0] + out[4]).abs() < 1e-6);
        assert!((out[1] + out[3]).abs() < 1e-6);
        // asinh(1) = ln(1 + sqrt(2)) ≈ 0.8813736
        assert!((out[3] - 1.0_f32.asinh()).abs() < 1e-6);
        // asinh(100) ≈ ln(200) ≈ 5.2983
        assert!((out[5] - 100.0_f32.asinh()).abs() < 1e-5);
    }
}
