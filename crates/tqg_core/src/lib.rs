//! Native Rust Core Acceleration Kernel for The Quantum Garage (`tqg_core`).
//!
//! Zero external crate dependencies (`std` + `std::thread` only) so offline builds succeed
//! instantaneously across Python 3.10–3.13 via a stable C ABI (`ctypes` + contiguous NumPy buffers).
//!
//! Accelerated subsystems:
//! 1. `u64` Bit-Packed Aaronson–Gottesman Stabilizer Tableau & Clifford Pauli Backpropagation.
//! 2. Multithreaded Heisenberg Pauli-Generator Backpropagation, `u64` GF(2) RREF / Phase-Polynomial
//!    Synthesis, and Iterative Gate Peephole Optimization.
//! 3. Multithreaded CSR Tanner-Graph `BP-OSD` Syndrome Decoder & CSS Memory Monte-Carlo Runner.
//! 4. Multithreaded Complex128 Statevector Evolution & Parallel $6^K$ Circuit-Knitting Evaluator.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::panic::catch_unwind;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

// ============================================================================
// Fast Deterministic 64-bit FxHasher (zero external dependencies)
// ============================================================================

#[derive(Default)]
struct FxHasher64 {
    hash: u64,
}

impl Hasher for FxHasher64 {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[i..i + 8]);
            let word = u64::from_ne_bytes(buf);
            self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(K);
            i += 8;
        }
        while i < bytes.len() {
            self.hash = (self.hash.rotate_left(5) ^ (bytes[i] as u64)).wrapping_mul(K);
            i += 1;
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517cc1b727220a95;
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(K);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher64>>;

#[inline]
fn num_workers() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .max(1)
}

#[no_mangle]
pub extern "C" fn tqg_rust_core_version() -> u32 {
    1800
}

#[no_mangle]
pub extern "C" fn tqg_rust_num_threads() -> u32 {
    num_workers() as u32
}

// ============================================================================
// 1. SIMD / u64 Bit-Packed Stabilizer Tableau & Clifford Pauli Engine
// ============================================================================

#[inline]
fn stab_apply_h(a: usize, col_words: usize, x_cols: &mut [u64], z_cols: &mut [u64], r_col: &mut [u64]) {
    let base = a * col_words;
    for w in 0..col_words {
        let xv = x_cols[base + w];
        let zv = z_cols[base + w];
        r_col[w] ^= xv & zv;
        x_cols[base + w] = zv;
        z_cols[base + w] = xv;
    }
}

#[inline]
fn stab_apply_s(a: usize, col_words: usize, x_cols: &mut [u64], z_cols: &mut [u64], r_col: &mut [u64]) {
    let base = a * col_words;
    for w in 0..col_words {
        let xv = x_cols[base + w];
        let zv = z_cols[base + w];
        r_col[w] ^= xv & zv;
        z_cols[base + w] = zv ^ xv;
    }
}

#[inline]
fn stab_apply_sdg(a: usize, col_words: usize, x_cols: &mut [u64], z_cols: &mut [u64], r_col: &mut [u64]) {
    let base = a * col_words;
    for w in 0..col_words {
        let xv = x_cols[base + w];
        let zv = z_cols[base + w];
        r_col[w] ^= xv & !zv;
        z_cols[base + w] = zv ^ xv;
    }
}

#[inline]
fn stab_apply_cx(
    a: usize,
    b: usize,
    col_words: usize,
    x_cols: &mut [u64],
    z_cols: &mut [u64],
    r_col: &mut [u64],
) {
    if a == b {
        return;
    }
    let ba = a * col_words;
    let bb = b * col_words;
    for w in 0..col_words {
        let xa = x_cols[ba + w];
        let za = z_cols[ba + w];
        let xb = x_cols[bb + w];
        let zb = z_cols[bb + w];
        r_col[w] ^= xa & zb & !(xb ^ za);
        x_cols[bb + w] = xb ^ xa;
        z_cols[ba + w] = za ^ zb;
    }
}

fn evolve_stabilizer_columns(
    n: usize,
    init_bits: &[u8],
    opcodes: &[u8],
    q0_arr: &[u32],
    q1_arr: &[u32],
) -> Result<(usize, Vec<u64>, Vec<u64>, Vec<u64>), i32> {
    let total_rows = 2 * n;
    let col_words = (total_rows + 63) / 64;
    let mut x_cols = vec![0u64; n * col_words];
    let mut z_cols = vec![0u64; n * col_words];
    let mut r_col = vec![0u64; col_words];

    for i in 0..n {
        x_cols[i * col_words + (i / 64)] |= 1u64 << (i % 64);
        let s_row = n + i;
        z_cols[i * col_words + (s_row / 64)] |= 1u64 << (s_row % 64);
        if i < init_bits.len() && init_bits[i] != 0 {
            r_col[s_row / 64] |= 1u64 << (s_row % 64);
        }
    }

    for idx in 0..opcodes.len() {
        let op = opcodes[idx];
        let q0 = q0_arr[idx] as usize;
        let q1 = q1_arr[idx] as usize;
        if q0 >= n || (op >= 6 && q1 >= n) {
            return Err(-2);
        }
        match op {
            0 => stab_apply_h(q0, col_words, &mut x_cols, &mut z_cols, &mut r_col),
            1 => stab_apply_s(q0, col_words, &mut x_cols, &mut z_cols, &mut r_col),
            2 => stab_apply_sdg(q0, col_words, &mut x_cols, &mut z_cols, &mut r_col),
            3 => {
                let base = q0 * col_words;
                for w in 0..col_words {
                    r_col[w] ^= z_cols[base + w];
                }
            }
            4 => {
                let base = q0 * col_words;
                for w in 0..col_words {
                    r_col[w] ^= x_cols[base + w] ^ z_cols[base + w];
                }
            }
            5 => {
                let base = q0 * col_words;
                for w in 0..col_words {
                    r_col[w] ^= x_cols[base + w];
                }
            }
            6 => stab_apply_cx(q0, q1, col_words, &mut x_cols, &mut z_cols, &mut r_col),
            7 => {
                stab_apply_h(q1, col_words, &mut x_cols, &mut z_cols, &mut r_col);
                stab_apply_cx(q0, q1, col_words, &mut x_cols, &mut z_cols, &mut r_col);
                stab_apply_h(q1, col_words, &mut x_cols, &mut z_cols, &mut r_col);
            }
            8 => {
                stab_apply_cx(q0, q1, col_words, &mut x_cols, &mut z_cols, &mut r_col);
                stab_apply_cx(q1, q0, col_words, &mut x_cols, &mut z_cols, &mut r_col);
                stab_apply_cx(q0, q1, col_words, &mut x_cols, &mut z_cols, &mut r_col);
            }
            _ => return Err(-3),
        }
    }

    Ok((col_words, x_cols, z_cols, r_col))
}

#[inline]
fn get_bit_u64(words: &[u64], bit_idx: usize) -> u32 {
    ((words[bit_idx >> 6] >> (bit_idx & 63)) & 1) as u32
}

#[inline]
fn set_bit_u64(words: &mut [u64], bit_idx: usize, val: u32) {
    let w = bit_idx >> 6;
    let mask = 1u64 << (bit_idx & 63);
    if val != 0 {
        words[w] |= mask;
    } else {
        words[w] &= !mask;
    }
}

#[inline]
fn clifford_backprop_single_pauli(
    q_words: usize,
    x_vec: &mut [u64],
    z_vec: &mut [u64],
    opcodes: &[u8],
    q0_arr: &[u32],
    q1_arr: &[u32],
    init_packed: &[u64],
) -> f64 {
    let mut sign: u32 = 0;

    for idx in (0..opcodes.len()).rev() {
        let op = opcodes[idx];
        let a = q0_arr[idx] as usize;
        match op {
            0 => {
                let xa = get_bit_u64(x_vec, a);
                let za = get_bit_u64(z_vec, a);
                sign ^= xa & za;
                set_bit_u64(x_vec, a, za);
                set_bit_u64(z_vec, a, xa);
            }
            1 => {
                // S^\dagger P S
                let xa = get_bit_u64(x_vec, a);
                let za = get_bit_u64(z_vec, a);
                sign ^= xa & (za ^ 1);
                set_bit_u64(z_vec, a, za ^ xa);
            }
            2 => {
                // S P S^\dagger
                let xa = get_bit_u64(x_vec, a);
                let za = get_bit_u64(z_vec, a);
                sign ^= xa & za;
                set_bit_u64(z_vec, a, za ^ xa);
            }
            3 => {
                sign ^= get_bit_u64(z_vec, a);
            }
            4 => {
                sign ^= get_bit_u64(x_vec, a) ^ get_bit_u64(z_vec, a);
            }
            5 => {
                sign ^= get_bit_u64(x_vec, a);
            }
            6 => {
                let b = q1_arr[idx] as usize;
                let xa = get_bit_u64(x_vec, a);
                let za = get_bit_u64(z_vec, a);
                let xb = get_bit_u64(x_vec, b);
                let zb = get_bit_u64(z_vec, b);
                sign ^= xa & zb & (xb ^ za ^ 1);
                set_bit_u64(x_vec, b, xb ^ xa);
                set_bit_u64(z_vec, a, za ^ zb);
            }
            7 => {
                let b = q1_arr[idx] as usize;
                // H(b) -> CX(a, b) -> H(b)
                let xb0 = get_bit_u64(x_vec, b);
                let zb0 = get_bit_u64(z_vec, b);
                sign ^= xb0 & zb0;
                let xb1 = zb0;
                let zb1 = xb0;

                let xa = get_bit_u64(x_vec, a);
                let za = get_bit_u64(z_vec, a);
                sign ^= xa & zb1 & (xb1 ^ za ^ 1);
                let xb2 = xb1 ^ xa;
                let za2 = za ^ zb1;
                set_bit_u64(z_vec, a, za2);

                sign ^= xb2 & zb1;
                set_bit_u64(x_vec, b, zb1);
                set_bit_u64(z_vec, b, xb2);
            }
            8 => {
                let b = q1_arr[idx] as usize;
                let xa = get_bit_u64(x_vec, a);
                let za = get_bit_u64(z_vec, a);
                let xb = get_bit_u64(x_vec, b);
                let zb = get_bit_u64(z_vec, b);
                set_bit_u64(x_vec, a, xb);
                set_bit_u64(z_vec, a, zb);
                set_bit_u64(x_vec, b, xa);
                set_bit_u64(z_vec, b, za);
            }
            _ => {}
        }
    }

    for w in 0..q_words {
        if x_vec[w] != 0 {
            return 0.0;
        }
    }

    let mut pop: u32 = 0;
    for w in 0..q_words {
        pop += (z_vec[w] & init_packed[w]).count_ones();
    }
    if ((sign ^ pop) & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

#[no_mangle]
pub extern "C" fn tqg_stabilizer_evolve_and_eval(
    num_qubits: usize,
    init_bits_ptr: *const u8,
    opcodes_ptr: *const u8,
    q0_ptr: *const u32,
    q1_ptr: *const u32,
    num_ops: usize,
    num_observables: usize,
    obs_term_offsets_ptr: *const usize,
    term_coeffs_ptr: *const f64,
    term_pauli_offsets_ptr: *const usize,
    term_qubits_ptr: *const u32,
    term_kinds_ptr: *const u8,
    expvals_out_ptr: *mut f64,
    stabilizer_weight_out_ptr: *mut u64,
    tableau_out_ptr: *mut u8,
) -> i32 {
    let res = catch_unwind(|| -> i32 {
        if num_qubits == 0 {
            return 0;
        }
        let init_bits = if init_bits_ptr.is_null() {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(init_bits_ptr, num_qubits) }
        };
        let opcodes = if num_ops == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(opcodes_ptr, num_ops) }
        };
        let q0_arr = if num_ops == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(q0_ptr, num_ops) }
        };
        let q1_arr = if num_ops == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(q1_ptr, num_ops) }
        };

        let (col_words, x_cols, z_cols, r_col) =
            match evolve_stabilizer_columns(num_qubits, init_bits, opcodes, q0_arr, q1_arr) {
                Ok(v) => v,
                Err(code) => return code,
            };

        if !stabilizer_weight_out_ptr.is_null() {
            // Count non-identity Paulis across stabilizer rows [n .. 2n) using hardware popcount
            let mut weight_sum = 0u64;
            for q in 0..num_qubits {
                let base = q * col_words;
                for w in 0..col_words {
                    let word_start = w * 64;
                    let word_end = word_start + 64;
                    if word_end <= num_qubits || word_start >= 2 * num_qubits {
                        continue;
                    }
                    let lo = num_qubits.saturating_sub(word_start);
                    let hi = (2 * num_qubits - word_start).min(64);
                    let mask = if hi - lo == 64 {
                        !0u64
                    } else {
                        ((1u64 << (hi - lo)) - 1) << lo
                    };
                    let active = (x_cols[base + w] | z_cols[base + w]) & mask;
                    weight_sum += active.count_ones() as u64;
                }
            }
            unsafe {
                *stabilizer_weight_out_ptr = weight_sum;
            }
        }

        if !tableau_out_ptr.is_null() {
            let total_rows = 2 * num_qubits;
            let row_stride = 2 * num_qubits + 1;
            let tab_out = unsafe { slice::from_raw_parts_mut(tableau_out_ptr, total_rows * row_stride) };
            tab_out.fill(0);
            for q in 0..num_qubits {
                let base = q * col_words;
                for row in 0..total_rows {
                    let w = row >> 6;
                    let b = row & 63;
                    tab_out[row * row_stride + q] = ((x_cols[base + w] >> b) & 1) as u8;
                    tab_out[row * row_stride + num_qubits + q] = ((z_cols[base + w] >> b) & 1) as u8;
                }
            }
            for row in 0..total_rows {
                let w = row >> 6;
                let b = row & 63;
                tab_out[row * row_stride + 2 * num_qubits] = ((r_col[w] >> b) & 1) as u8;
            }
        }

        if num_observables > 0 && !expvals_out_ptr.is_null() {
            let obs_offsets = unsafe { slice::from_raw_parts(obs_term_offsets_ptr, num_observables + 1) };
            let total_terms = obs_offsets[num_observables];
            let coeffs = if total_terms == 0 {
                &[][..]
            } else {
                unsafe { slice::from_raw_parts(term_coeffs_ptr, total_terms) }
            };
            let pauli_offsets = unsafe { slice::from_raw_parts(term_pauli_offsets_ptr, total_terms + 1) };
            let total_entries = pauli_offsets[total_terms];
            let t_qubits = if total_entries == 0 {
                &[][..]
            } else {
                unsafe { slice::from_raw_parts(term_qubits_ptr, total_entries) }
            };
            let t_kinds = if total_entries == 0 {
                &[][..]
            } else {
                unsafe { slice::from_raw_parts(term_kinds_ptr, total_entries) }
            };
            let expvals_out = unsafe { slice::from_raw_parts_mut(expvals_out_ptr, num_observables) };

            let q_words = (num_qubits + 63) / 64;
            let mut init_packed = vec![0u64; q_words];
            for (i, &b) in init_bits.iter().enumerate() {
                if b != 0 {
                    init_packed[i >> 6] |= 1u64 << (i & 63);
                }
            }

            let mut x_vec = vec![0u64; q_words];
            let mut z_vec = vec![0u64; q_words];

            for obs_i in 0..num_observables {
                let mut sum_val = 0.0f64;
                for t_idx in obs_offsets[obs_i]..obs_offsets[obs_i + 1] {
                    x_vec.fill(0);
                    z_vec.fill(0);
                    for p_idx in pauli_offsets[t_idx]..pauli_offsets[t_idx + 1] {
                        let q = t_qubits[p_idx] as usize;
                        match t_kinds[p_idx] {
                            1 => set_bit_u64(&mut x_vec, q, 1),
                            2 => {
                                set_bit_u64(&mut x_vec, q, 1);
                                set_bit_u64(&mut z_vec, q, 1);
                            }
                            3 => set_bit_u64(&mut z_vec, q, 1),
                            _ => {}
                        }
                    }
                    let ev = clifford_backprop_single_pauli(
                        q_words,
                        &mut x_vec,
                        &mut z_vec,
                        opcodes,
                        q0_arr,
                        q1_arr,
                        &init_packed,
                    );
                    sum_val += coeffs[t_idx] * ev;
                }
                expvals_out[obs_i] = sum_val;
            }
        }

        0
    });
    res.unwrap_or(-99)
}

// ============================================================================
// 2. Heisenberg Pauli Backpropagation, GF(2) RREF & ZX / Peephole Passes
// ============================================================================

#[inline]
fn pauli_key_weight(key: &[u64], q_words: usize) -> usize {
    let mut w_sum = 0usize;
    for w in 0..q_words {
        w_sum += (key[w] | key[q_words + w]).count_ones() as usize;
    }
    w_sum
}

fn heisenberg_conjugate_cx(
    state: FastHashMap<Box<[u64]>, f64>,
    ctrl: usize,
    targ: usize,
    q_words: usize,
    max_weight: usize,
) -> FastHashMap<Box<[u64]>, f64> {
    let mut nxt: FastHashMap<Box<[u64]>, f64> =
        HashMap::with_capacity_and_hasher(state.len(), BuildHasherDefault::default());
    for (mut key, coeff) in state {
        let pc_x = get_bit_u64(&key[0..q_words], ctrl);
        let pc_z = get_bit_u64(&key[q_words..2 * q_words], ctrl);
        let pt_x = get_bit_u64(&key[0..q_words], targ);
        let pt_z = get_bit_u64(&key[q_words..2 * q_words], targ);
        if pc_x == 0 && pc_z == 0 && pt_x == 0 && pt_z == 0 {
            *nxt.entry(key).or_insert(0.0) += coeff;
            continue;
        }
        let flip = pc_x & pt_z & (pt_x ^ pc_z ^ 1);
        let sgn = if flip != 0 { -1.0 } else { 1.0 };
        set_bit_u64(&mut key[0..q_words], targ, pt_x ^ pc_x);
        set_bit_u64(&mut key[q_words..2 * q_words], ctrl, pc_z ^ pt_z);
        if pauli_key_weight(&key, q_words) <= max_weight {
            *nxt.entry(key).or_insert(0.0) += sgn * coeff;
        }
    }
    nxt
}

fn heisenberg_conjugate_rotation(
    state: FastHashMap<Box<[u64]>, f64>,
    axis: u8,
    wire: usize,
    angle: f64,
    q_words: usize,
    max_weight: usize,
    min_coeff: f64,
) -> FastHashMap<Box<[u64]>, f64> {
    let c_th = angle.cos();
    let s_th = angle.sin();
    if s_th.abs() < 1e-15 && (c_th - 1.0).abs() < 1e-15 {
        return state;
    }

    let (ax_x, ax_z): (u32, u32) = match axis {
        0 => (1, 0), // X
        1 => (1, 1), // Y
        _ => (0, 1), // Z
    };

    let mut nxt: FastHashMap<Box<[u64]>, f64> =
        HashMap::with_capacity_and_hasher(state.len() * 2, BuildHasherDefault::default());

    for (key, coeff) in state {
        let px = get_bit_u64(&key[0..q_words], wire);
        let pz = get_bit_u64(&key[q_words..2 * q_words], wire);
        let commutes = (px == 0 && pz == 0) || (px == ax_x && pz == ax_z);
        if commutes {
            *nxt.entry(key).or_insert(0.0) += coeff;
        } else {
            let mut rot_key = key.clone();
            if (c_th * coeff).abs() >= min_coeff {
                *nxt.entry(key).or_insert(0.0) += c_th * coeff;
            }
            // Exact sign of i * sigma_axis * P_wire:
            let rot_sign = match axis {
                0 => {
                    // X: Z(0,1) -> +Y, Y(1,1) -> -Z
                    if px == 0 { 1.0 } else { -1.0 }
                }
                1 => {
                    // Y: X(1,0) -> +Z, Z(0,1) -> -X
                    if pz == 0 { 1.0 } else { -1.0 }
                }
                _ => {
                    // Z: Y(1,1) -> +X, X(1,0) -> -Y
                    if pz == 1 { 1.0 } else { -1.0 }
                }
            };
            set_bit_u64(&mut rot_key[0..q_words], wire, px ^ ax_x);
            set_bit_u64(&mut rot_key[q_words..2 * q_words], wire, pz ^ ax_z);
            if pauli_key_weight(&rot_key, q_words) <= max_weight && (s_th * coeff).abs() >= min_coeff {
                *nxt.entry(rot_key).or_insert(0.0) += coeff * s_th * rot_sign;
            }
        }
    }

    nxt.retain(|_, v| v.abs() >= min_coeff);
    nxt
}

fn backprop_single_generator(
    num_qubits: usize,
    q_words: usize,
    wire: usize,
    is_z: bool,
    kinds: &[u8],
    q0_arr: &[u32],
    q1_arr: &[u32],
    angles: &[f64],
    max_terms: usize,
) -> Option<FastHashMap<Box<[u64]>, f64>> {
    let mut init_key = vec![0u64; 2 * q_words].into_boxed_slice();
    if is_z {
        set_bit_u64(&mut init_key[q_words..2 * q_words], wire, 1);
    } else {
        set_bit_u64(&mut init_key[0..q_words], wire, 1);
    }

    let mut map: FastHashMap<Box<[u64]>, f64> =
        HashMap::with_capacity_and_hasher(16, BuildHasherDefault::default());
    map.insert(init_key, 1.0);

    for idx in (0..kinds.len()).rev() {
        let k = kinds[idx];
        if k == 3 {
            map = heisenberg_conjugate_cx(map, q0_arr[idx] as usize, q1_arr[idx] as usize, q_words, num_qubits);
        } else {
            map = heisenberg_conjugate_rotation(
                map,
                k,
                q0_arr[idx] as usize,
                angles[idx],
                q_words,
                num_qubits,
                1e-15,
            );
        }
        if map.len() > max_terms {
            return None;
        }
    }
    map.retain(|_, v| v.abs() > 1e-14);
    Some(map)
}

#[no_mangle]
pub extern "C" fn tqg_verify_heisenberg_equivalence(
    num_qubits: usize,
    kinds_a_ptr: *const u8,
    q0_a_ptr: *const u32,
    q1_a_ptr: *const u32,
    angles_a_ptr: *const f64,
    len_a: usize,
    kinds_b_ptr: *const u8,
    q0_b_ptr: *const u32,
    q1_b_ptr: *const u32,
    angles_b_ptr: *const f64,
    len_b: usize,
    max_terms: usize,
    atol: f64,
    max_diff_out: *mut f64,
) -> i32 {
    let res = catch_unwind(|| -> i32 {
        if num_qubits == 0 {
            unsafe { *max_diff_out = 0.0 };
            return 0;
        }
        let kinds_a = if len_a == 0 { &[][..] } else { unsafe { slice::from_raw_parts(kinds_a_ptr, len_a) } };
        let q0_a = if len_a == 0 { &[][..] } else { unsafe { slice::from_raw_parts(q0_a_ptr, len_a) } };
        let q1_a = if len_a == 0 { &[][..] } else { unsafe { slice::from_raw_parts(q1_a_ptr, len_a) } };
        let angles_a = if len_a == 0 { &[][..] } else { unsafe { slice::from_raw_parts(angles_a_ptr, len_a) } };

        let kinds_b = if len_b == 0 { &[][..] } else { unsafe { slice::from_raw_parts(kinds_b_ptr, len_b) } };
        let q0_b = if len_b == 0 { &[][..] } else { unsafe { slice::from_raw_parts(q0_b_ptr, len_b) } };
        let q1_b = if len_b == 0 { &[][..] } else { unsafe { slice::from_raw_parts(q1_b_ptr, len_b) } };
        let angles_b = if len_b == 0 { &[][..] } else { unsafe { slice::from_raw_parts(angles_b_ptr, len_b) } };

        let q_words = (num_qubits + 63) / 64;
        let total_gens = 2 * num_qubits;
        let workers = num_workers().min(total_gens).max(1);

        let overflowed = AtomicBool::new(false);
        let failed_atol = AtomicBool::new(false);
        let mut thread_max_diffs = vec![0.0f64; workers];

        thread::scope(|s| {
            let chunk_size = (total_gens + workers - 1) / workers;
            for (t_id, out_slot) in thread_max_diffs.iter_mut().enumerate() {
                let start = t_id * chunk_size;
                let end = (start + chunk_size).min(total_gens);
                if start >= end {
                    continue;
                }
                let ov_ref = &overflowed;
                let fail_ref = &failed_atol;
                s.spawn(move || {
                    let mut local_max = 0.0f64;
                    for g_idx in start..end {
                        if ov_ref.load(Ordering::Relaxed) || fail_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        let wire = g_idx >> 1;
                        let is_z = (g_idx & 1) == 1;
                        let Some(map_a) = backprop_single_generator(
                            num_qubits, q_words, wire, is_z, kinds_a, q0_a, q1_a, angles_a, max_terms,
                        ) else {
                            ov_ref.store(true, Ordering::Relaxed);
                            break;
                        };
                        let Some(map_b) = backprop_single_generator(
                            num_qubits, q_words, wire, is_z, kinds_b, q0_b, q1_b, angles_b, max_terms,
                        ) else {
                            ov_ref.store(true, Ordering::Relaxed);
                            break;
                        };

                        let mut diff_sq = 0.0f64;
                        for (k, &va) in &map_a {
                            let vb = map_b.get(k).copied().unwrap_or(0.0);
                            let d = va - vb;
                            diff_sq += d * d;
                        }
                        for (k, &vb) in &map_b {
                            if !map_a.contains_key(k) {
                                diff_sq += vb * vb;
                            }
                        }
                        let dist = diff_sq.sqrt();
                        if dist > local_max {
                            local_max = dist;
                        }
                        if dist > atol {
                            fail_ref.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    *out_slot = local_max;
                });
            }
        });

        if overflowed.load(Ordering::Relaxed) {
            return 1;
        }
        let max_d = thread_max_diffs.into_iter().fold(0.0f64, f64::max);
        unsafe {
            *max_diff_out = max_d;
        }
        0
    });
    res.unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn tqg_pauli_propagation_eval(
    num_qubits: usize,
    init_bits_ptr: *const u8,
    kinds_ptr: *const u8,
    q0_ptr: *const u32,
    q1_ptr: *const u32,
    angles_ptr: *const f64,
    num_steps: usize,
    max_weight: usize,
    min_coeff: f64,
    num_observables: usize,
    obs_term_offsets_ptr: *const usize,
    term_coeffs_ptr: *const f64,
    term_pauli_offsets_ptr: *const usize,
    term_qubits_ptr: *const u32,
    term_kinds_ptr: *const u8,
    expvals_out_ptr: *mut f64,
) -> i32 {
    let res = catch_unwind(|| -> i32 {
        if num_qubits == 0 || num_observables == 0 {
            return 0;
        }
        let init_bits = if init_bits_ptr.is_null() {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(init_bits_ptr, num_qubits) }
        };
        let kinds = if num_steps == 0 { &[][..] } else { unsafe { slice::from_raw_parts(kinds_ptr, num_steps) } };
        let q0_arr = if num_steps == 0 { &[][..] } else { unsafe { slice::from_raw_parts(q0_ptr, num_steps) } };
        let q1_arr = if num_steps == 0 { &[][..] } else { unsafe { slice::from_raw_parts(q1_ptr, num_steps) } };
        let angles = if num_steps == 0 { &[][..] } else { unsafe { slice::from_raw_parts(angles_ptr, num_steps) } };

        let obs_offsets = unsafe { slice::from_raw_parts(obs_term_offsets_ptr, num_observables + 1) };
        let total_terms = obs_offsets[num_observables];
        let coeffs = if total_terms == 0 { &[][..] } else { unsafe { slice::from_raw_parts(term_coeffs_ptr, total_terms) } };
        let pauli_offsets = unsafe { slice::from_raw_parts(term_pauli_offsets_ptr, total_terms + 1) };
        let total_entries = pauli_offsets[total_terms];
        let t_qubits = if total_entries == 0 { &[][..] } else { unsafe { slice::from_raw_parts(term_qubits_ptr, total_entries) } };
        let t_kinds = if total_entries == 0 { &[][..] } else { unsafe { slice::from_raw_parts(term_kinds_ptr, total_entries) } };
        let expvals_out = unsafe { slice::from_raw_parts_mut(expvals_out_ptr, num_observables) };

        let q_words = (num_qubits + 63) / 64;
        let mut init_packed = vec![0u64; q_words];
        for (i, &b) in init_bits.iter().enumerate() {
            if b != 0 {
                init_packed[i >> 6] |= 1u64 << (i & 63);
            }
        }

        for obs_i in 0..num_observables {
            let mut pauli_sum: FastHashMap<Box<[u64]>, f64> =
                HashMap::with_capacity_and_hasher(32, BuildHasherDefault::default());
            for t_idx in obs_offsets[obs_i]..obs_offsets[obs_i + 1] {
                let mut key = vec![0u64; 2 * q_words].into_boxed_slice();
                for p_idx in pauli_offsets[t_idx]..pauli_offsets[t_idx + 1] {
                    let q = t_qubits[p_idx] as usize;
                    match t_kinds[p_idx] {
                        1 => set_bit_u64(&mut key[0..q_words], q, 1),
                        2 => {
                            set_bit_u64(&mut key[0..q_words], q, 1);
                            set_bit_u64(&mut key[q_words..2 * q_words], q, 1);
                        }
                        3 => set_bit_u64(&mut key[q_words..2 * q_words], q, 1),
                        _ => {}
                    }
                }
                *pauli_sum.entry(key).or_insert(0.0) += coeffs[t_idx];
            }

            for idx in (0..num_steps).rev() {
                let k = kinds[idx];
                if k == 3 {
                    pauli_sum = heisenberg_conjugate_cx(
                        pauli_sum,
                        q0_arr[idx] as usize,
                        q1_arr[idx] as usize,
                        q_words,
                        max_weight,
                    );
                } else {
                    pauli_sum = heisenberg_conjugate_rotation(
                        pauli_sum,
                        k,
                        q0_arr[idx] as usize,
                        angles[idx],
                        q_words,
                        max_weight,
                        min_coeff,
                    );
                }
            }

            let mut val = 0.0f64;
            for (key, coeff) in pauli_sum {
                let all_z = key[0..q_words].iter().all(|&w| w == 0);
                if all_z {
                    let mut pop = 0u32;
                    for w in 0..q_words {
                        pop += (key[q_words + w] & init_packed[w]).count_ones();
                    }
                    let sgn = if (pop & 1) == 0 { 1.0 } else { -1.0 };
                    val += sgn * coeff;
                }
            }
            expvals_out[obs_i] = val;
        }
        0
    });
    res.unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn tqg_gf2_rref(
    mat_in_ptr: *const u8,
    rows: usize,
    cols: usize,
    rref_out_ptr: *mut u8,
    pivots_out_ptr: *mut i32,
    num_pivots_out_ptr: *mut usize,
) -> i32 {
    let res = catch_unwind(|| -> i32 {
        if rows == 0 || cols == 0 {
            unsafe {
                *num_pivots_out_ptr = 0;
            }
            return 0;
        }
        let mat_in = unsafe { slice::from_raw_parts(mat_in_ptr, rows * cols) };
        let rref_out = unsafe { slice::from_raw_parts_mut(rref_out_ptr, rows * cols) };
        let pivots_out = unsafe { slice::from_raw_parts_mut(pivots_out_ptr, rows.min(cols)) };

        let row_words = (cols + 63) / 64;
        let mut packed = vec![0u64; rows * row_words];
        for r in 0..rows {
            let r_in = r * cols;
            let r_pk = r * row_words;
            for c in 0..cols {
                if (mat_in[r_in + c] & 1) != 0 {
                    packed[r_pk + (c >> 6)] |= 1u64 << (c & 63);
                }
            }
        }

        let mut num_pivs = 0usize;
        let mut cur_r = 0usize;
        for c in 0..cols {
            if cur_r >= rows {
                break;
            }
            let cw = c >> 6;
            let cmask = 1u64 << (c & 63);
            let mut piv = None;
            for r in cur_r..rows {
                if (packed[r * row_words + cw] & cmask) != 0 {
                    piv = Some(r);
                    break;
                }
            }
            let Some(piv_r) = piv else {
                continue;
            };
            if piv_r != cur_r {
                for w in 0..row_words {
                    packed.swap(cur_r * row_words + w, piv_r * row_words + w);
                }
            }
            for r in 0..rows {
                if r != cur_r && (packed[r * row_words + cw] & cmask) != 0 {
                    for w in 0..row_words {
                        let pv = packed[cur_r * row_words + w];
                        packed[r * row_words + w] ^= pv;
                    }
                }
            }
            pivots_out[num_pivs] = c as i32;
            num_pivs += 1;
            cur_r += 1;
        }

        rref_out.fill(0);
        for r in 0..rows {
            let r_out = r * cols;
            let r_pk = r * row_words;
            for c in 0..cols {
                if ((packed[r_pk + (c >> 6)] >> (c & 63)) & 1) != 0 {
                    rref_out[r_out + c] = 1;
                }
            }
        }
        unsafe {
            *num_pivots_out_ptr = num_pivs;
        }
        0
    });
    res.unwrap_or(-99)
}

fn gf2_solve_mask_combination(basis_masks: &[Vec<u64>], target_mask: &[u64], n: usize) -> Result<Vec<usize>, i32> {
    // Solve A * c = target_mask over GF(2), where column i of A is basis_masks[i].
    let aug_words = (n + 1 + 63) / 64;
    let mut aug = vec![0u64; n * aug_words];
    for col in 0..n {
        for row in 0..n {
            if get_bit_u64(&basis_masks[col], row) != 0 {
                set_bit_u64(&mut aug[row * aug_words..(row + 1) * aug_words], col, 1);
            }
        }
    }
    for row in 0..n {
        if get_bit_u64(target_mask, row) != 0 {
            set_bit_u64(&mut aug[row * aug_words..(row + 1) * aug_words], n, 1);
        }
    }

    for col in 0..n {
        let cw = col >> 6;
        let cmask = 1u64 << (col & 63);
        let mut piv = None;
        for r in col..n {
            if (aug[r * aug_words + cw] & cmask) != 0 {
                piv = Some(r);
                break;
            }
        }
        let Some(piv_r) = piv else {
            return Err(-4);
        };
        if piv_r != col {
            for w in 0..aug_words {
                aug.swap(col * aug_words + w, piv_r * aug_words + w);
            }
        }
        for r in 0..n {
            if r != col && (aug[r * aug_words + cw] & cmask) != 0 {
                for w in 0..aug_words {
                    let pv = aug[col * aug_words + w];
                    aug[r * aug_words + w] ^= pv;
                }
            }
        }
    }

    let mut comb = Vec::new();
    for i in 0..n {
        if get_bit_u64(&aug[i * aug_words..(i + 1) * aug_words], n) != 0 {
            comb.push(i);
        }
    }
    Ok(comb)
}

fn gf2_synthesize_linear_cnots(
    cur_masks: &mut [Vec<u64>],
    target_masks: &[Vec<u64>],
    n: usize,
) -> Result<Vec<(u32, u32)>, i32> {
    if cur_masks == target_masks {
        return Ok(Vec::new());
    }
    let q_words = (n + 63) / 64;
    let aug_words = (2 * n + 63) / 64;
    let mut aug_c = vec![0u64; n * aug_words];
    for r in 0..n {
        for c in 0..n {
            if get_bit_u64(&cur_masks[r], c) != 0 {
                set_bit_u64(&mut aug_c[r * aug_words..(r + 1) * aug_words], c, 1);
            }
        }
        set_bit_u64(&mut aug_c[r * aug_words..(r + 1) * aug_words], n + r, 1);
    }

    for col in 0..n {
        let cw = col >> 6;
        let cmask = 1u64 << (col & 63);
        let mut piv = None;
        for r in col..n {
            if (aug_c[r * aug_words + cw] & cmask) != 0 {
                piv = Some(r);
                break;
            }
        }
        let Some(piv_r) = piv else {
            return Err(-5);
        };
        if piv_r != col {
            for w in 0..aug_words {
                aug_c.swap(col * aug_words + w, piv_r * aug_words + w);
            }
        }
        for r in 0..n {
            if r != col && (aug_c[r * aug_words + cw] & cmask) != 0 {
                for w in 0..aug_words {
                    let pv = aug_c[col * aug_words + w];
                    aug_c[r * aug_words + w] ^= pv;
                }
            }
        }
    }

    // Extract C^{-1} rows and multiply M = T * C^{-1} over GF(2)
    let mut c_inv = vec![vec![0u64; q_words]; n];
    for r in 0..n {
        for c in 0..n {
            if get_bit_u64(&aug_c[r * aug_words..(r + 1) * aug_words], n + c) != 0 {
                set_bit_u64(&mut c_inv[r], c, 1);
            }
        }
    }

    let mut work = vec![vec![0u64; q_words]; n];
    for r in 0..n {
        for k in 0..n {
            if get_bit_u64(&target_masks[r], k) != 0 {
                for w in 0..q_words {
                    work[r][w] ^= c_inv[k][w];
                }
            }
        }
    }

    let mut row_ops: Vec<(u32, u32)> = Vec::new();
    for col in 0..n {
        if get_bit_u64(&work[col], col) == 0 {
            let mut piv = None;
            for r in (col + 1)..n {
                if get_bit_u64(&work[r], col) != 0 {
                    piv = Some(r);
                    break;
                }
            }
            let Some(piv_r) = piv else {
                return Err(-6);
            };
            for (ctrl_r, targ_r) in [(col, piv_r), (piv_r, col), (col, piv_r)] {
                for w in 0..q_words {
                    let cv = work[ctrl_r][w];
                    work[targ_r][w] ^= cv;
                }
                row_ops.push((ctrl_r as u32, targ_r as u32));
            }
        }
        for r in 0..n {
            if r != col && get_bit_u64(&work[r], col) != 0 {
                for w in 0..q_words {
                    let cv = work[col][w];
                    work[r][w] ^= cv;
                }
                row_ops.push((col as u32, r as u32));
            }
        }
    }

    row_ops.reverse();
    for &(ctrl_r, targ_r) in &row_ops {
        let cr = ctrl_r as usize;
        let tr = targ_r as usize;
        for w in 0..q_words {
            let cv = cur_masks[cr][w];
            cur_masks[tr][w] ^= cv;
        }
    }
    Ok(row_ops)
}

fn emit_fused_phase_codes(wire: u32, lam: f64, out_ops: &mut Vec<(u8, u32, u32, f64)>) {
    // Opcodes emitted:
    // 1=z, 2=s, 3=sdg, 4=t, 5=tdg, 6=p(ang)
    let two_pi = 2.0 * std::f64::consts::PI;
    let ang = lam.rem_euclid(two_pi);
    if ang < 1e-12 || (ang - two_pi).abs() < 1e-12 {
        return;
    }
    let quarter_pi = 0.25 * std::f64::consts::PI;
    let k = (ang / quarter_pi).round();
    if (ang - k * quarter_pi).abs() < 1e-10 {
        let k_mod = (k as i64).rem_euclid(8);
        match k_mod {
            0 => {}
            1 => out_ops.push((4, wire, 0, 0.0)),
            2 => out_ops.push((2, wire, 0, 0.0)),
            3 => {
                out_ops.push((2, wire, 0, 0.0));
                out_ops.push((4, wire, 0, 0.0));
            }
            4 => out_ops.push((1, wire, 0, 0.0)),
            5 => {
                out_ops.push((1, wire, 0, 0.0));
                out_ops.push((4, wire, 0, 0.0));
            }
            6 => out_ops.push((3, wire, 0, 0.0)),
            7 => out_ops.push((5, wire, 0, 0.0)),
            _ => {}
        }
    } else {
        out_ops.push((6, wire, 0, ang));
    }
}

#[no_mangle]
pub extern "C" fn tqg_optimize_phase_poly_zone(
    num_qubits: usize,
    is_cx_ptr: *const u8,
    q0_ptr: *const u32,
    q1_ptr: *const u32,
    lam_ptr: *const f64,
    gp_ptr: *const f64,
    zone_len: usize,
    out_cap: usize,
    out_opcode_ptr: *mut u8,
    out_q0_ptr: *mut u32,
    out_q1_ptr: *mut u32,
    out_angle_ptr: *mut f64,
    out_len_ptr: *mut usize,
    delta_gp_out_ptr: *mut f64,
) -> i32 {
    let res = catch_unwind(|| -> i32 {
        if num_qubits == 0 || zone_len == 0 {
            unsafe {
                *out_len_ptr = 0;
                *delta_gp_out_ptr = 0.0;
            }
            return 0;
        }
        let is_cx = unsafe { slice::from_raw_parts(is_cx_ptr, zone_len) };
        let q0_arr = unsafe { slice::from_raw_parts(q0_ptr, zone_len) };
        let q1_arr = unsafe { slice::from_raw_parts(q1_ptr, zone_len) };
        let lam_arr = unsafe { slice::from_raw_parts(lam_ptr, zone_len) };
        let gp_arr = unsafe { slice::from_raw_parts(gp_ptr, zone_len) };

        let q_words = (num_qubits + 63) / 64;
        let mut cur_masks: Vec<Vec<u64>> = (0..num_qubits)
            .map(|q| {
                let mut m = vec![0u64; q_words];
                set_bit_u64(&mut m, q, 1);
                m
            })
            .collect();

        let mut phase_order: Vec<Vec<u64>> = Vec::new();
        let mut phase_table: FastHashMap<Vec<u64>, f64> =
            HashMap::with_capacity_and_hasher(zone_len, BuildHasherDefault::default());
        let mut delta_gp = 0.0f64;

        for idx in 0..zone_len {
            if is_cx[idx] != 0 {
                let c = q0_arr[idx] as usize;
                let t = q1_arr[idx] as usize;
                if c != t {
                    for w in 0..q_words {
                        let cv = cur_masks[c][w];
                        cur_masks[t][w] ^= cv;
                    }
                }
            } else {
                delta_gp += gp_arr[idx];
                let w_q = q0_arr[idx] as usize;
                let m = &cur_masks[w_q];
                if m.iter().any(|&x| x != 0) {
                    if let Some(slot) = phase_table.get_mut(m) {
                        *slot += lam_arr[idx];
                    } else {
                        phase_order.push(m.clone());
                        phase_table.insert(m.clone(), lam_arr[idx]);
                    }
                }
            }
        }

        let target_masks = cur_masks;
        let mut synth_masks: Vec<Vec<u64>> = (0..num_qubits)
            .map(|q| {
                let mut m = vec![0u64; q_words];
                set_bit_u64(&mut m, q, 1);
                m
            })
            .collect();

        // Opcode 0 = cx(q0, q1); 1..6 = phase gates
        let mut out_ops: Vec<(u8, u32, u32, f64)> = Vec::with_capacity(zone_len);
        let mut remaining_masks: Vec<Vec<u64>> = Vec::new();

        for m in phase_order {
            let lam = phase_table[&m];
            let mut probe = Vec::new();
            emit_fused_phase_codes(0, lam, &mut probe);
            if probe.is_empty() {
                continue;
            }
            let pop: u32 = m.iter().map(|&x| x.count_ones()).sum();
            if pop == 1 {
                let mut wire = 0u32;
                for (wi, &word) in m.iter().enumerate() {
                    if word != 0 {
                        wire = (wi * 64 + word.trailing_zeros() as usize) as u32;
                        break;
                    }
                }
                emit_fused_phase_codes(wire, lam, &mut out_ops);
            } else {
                remaining_masks.push(m);
            }
        }

        for m in remaining_masks {
            let lam = phase_table[&m];
            let comb = match gf2_solve_mask_combination(&synth_masks, &m, num_qubits) {
                Ok(c) if !c.is_empty() => c,
                _ => return -4,
            };
            let targ_w = *comb.last().unwrap();
            for &ctrl_w in &comb[..comb.len() - 1] {
                for w in 0..q_words {
                    let cv = synth_masks[ctrl_w][w];
                    synth_masks[targ_w][w] ^= cv;
                }
                out_ops.push((0, ctrl_w as u32, targ_w as u32, 0.0));
            }
            emit_fused_phase_codes(targ_w as u32, lam, &mut out_ops);
        }

        let fixup_cnots = match gf2_synthesize_linear_cnots(&mut synth_masks, &target_masks, num_qubits) {
            Ok(ops) => ops,
            Err(code) => return code,
        };
        for (c, t) in fixup_cnots {
            out_ops.push((0, c, t, 0.0));
        }

        unsafe {
            *out_len_ptr = out_ops.len();
            *delta_gp_out_ptr = delta_gp;
        }
        if out_ops.len() > out_cap {
            return 2; // Caller should reallocate with `*out_len_ptr` capacity
        }

        let out_opcode = unsafe { slice::from_raw_parts_mut(out_opcode_ptr, out_ops.len()) };
        let out_q0 = unsafe { slice::from_raw_parts_mut(out_q0_ptr, out_ops.len()) };
        let out_q1 = unsafe { slice::from_raw_parts_mut(out_q1_ptr, out_ops.len()) };
        let out_ang = unsafe { slice::from_raw_parts_mut(out_angle_ptr, out_ops.len()) };
        for (i, &(op, a, b, ang)) in out_ops.iter().enumerate() {
            out_opcode[i] = op;
            out_q0[i] = a;
            out_q1[i] = b;
            out_ang[i] = ang;
        }
        0
    });
    res.unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn tqg_peephole_optimize(
    kinds_ptr: *const u8,
    qubit_sig_ptr: *const u64,
    clbit_sig_ptr: *const u64,
    angles_ptr: *const f64,
    num_insts: usize,
    max_iters: usize,
    surviving_indices_out: *mut usize,
    merged_angles_out: *mut f64,
    out_len_ptr: *mut usize,
) -> i32 {
    // kinds encoding:
    // 1..9: self-inverse (h, x, y, z, cx, cz, swap, ccx, cswap) -> cancels when prev.kind == kind
    // 10, 11: s, sdg (adjoint pair)
    // 12, 13: t, tdg (adjoint pair)
    // 20, 21, 22, 23: rx, ry, rz, p (numeric single-parameter mergeable rotations)
    // 0: opaque / symbolic / non-mergeable instruction
    let res = catch_unwind(|| -> i32 {
        if num_insts == 0 {
            unsafe { *out_len_ptr = 0 };
            return 0;
        }
        let kinds = unsafe { slice::from_raw_parts(kinds_ptr, num_insts) };
        let q_sigs = unsafe { slice::from_raw_parts(qubit_sig_ptr, num_insts) };
        let c_sigs = unsafe { slice::from_raw_parts(clbit_sig_ptr, num_insts) };
        let angles = unsafe { slice::from_raw_parts(angles_ptr, num_insts) };

        #[derive(Clone, Copy)]
        struct Item {
            orig_idx: usize,
            kind: u8,
            q_sig: u64,
            c_sig: u64,
            angle: f64,
        }

        let mut curr: Vec<Item> = (0..num_insts)
            .map(|i| Item {
                orig_idx: i,
                kind: kinds[i],
                q_sig: q_sigs[i],
                c_sig: c_sigs[i],
                angle: angles[i],
            })
            .collect();

        for _ in 0..max_iters {
            let prev_len = curr.len();
            // Pass 1: SelfInverseCancellationPass
            let mut stack1: Vec<Item> = Vec::with_capacity(curr.len());
            for item in curr {
                if let Some(&prev) = stack1.last() {
                    if prev.q_sig == item.q_sig && prev.c_sig == item.c_sig {
                        let self_inv = item.kind >= 1 && item.kind <= 9 && prev.kind == item.kind;
                        let adj_pair = (prev.kind == 10 && item.kind == 11)
                            || (prev.kind == 11 && item.kind == 10)
                            || (prev.kind == 12 && item.kind == 13)
                            || (prev.kind == 13 && item.kind == 12);
                        if self_inv || adj_pair {
                            stack1.pop();
                            continue;
                        }
                    }
                }
                stack1.push(item);
            }

            // Pass 2: SingleQubitRotationMergePass
            let mut stack2: Vec<Item> = Vec::with_capacity(stack1.len());
            for mut item in stack1 {
                if item.kind >= 20 && item.kind <= 23 {
                    if item.angle.abs() < 1e-14 {
                        continue;
                    }
                    if let Some(&prev) = stack2.last() {
                        if prev.kind == item.kind && prev.q_sig == item.q_sig {
                            let merged = prev.angle + item.angle;
                            stack2.pop();
                            if merged.abs() >= 1e-14 {
                                item.orig_idx = prev.orig_idx;
                                item.angle = merged;
                                stack2.push(item);
                            }
                            continue;
                        }
                    }
                }
                stack2.push(item);
            }

            curr = stack2;
            if curr.len() == prev_len {
                break;
            }
        }

        let out_idx = unsafe { slice::from_raw_parts_mut(surviving_indices_out, curr.len()) };
        let out_ang = unsafe { slice::from_raw_parts_mut(merged_angles_out, curr.len()) };
        for (i, it) in curr.iter().enumerate() {
            out_idx[i] = it.orig_idx;
            out_ang[i] = it.angle;
        }
        unsafe {
            *out_len_ptr = curr.len();
        }
        0
    });
    res.unwrap_or(-99)
}

// ============================================================================
// 3. Multithreaded CSR Tanner-Graph BP-OSD Decoder & CSS Memory Runner
// ============================================================================

struct TannerGraph {
    m: usize,
    n: usize,
    n_words: usize,
    h_dense: Vec<u8>,
    h_packed: Vec<u64>,
    num_edges: usize,
    check_ptr: Vec<usize>,
    check_edges: Vec<usize>,
    var_ptr: Vec<usize>,
    var_edges: Vec<usize>,
}

impl TannerGraph {
    fn from_parity_matrix(h: &[u8], m: usize, n: usize) -> Self {
        let n_words = (n + 63) / 64;
        let mut h_dense = vec![0u8; m * n];
        let mut h_packed = vec![0u64; m * n_words];

        let mut check_ptr = vec![0usize; m + 1];
        let mut edge_row_col: Vec<(usize, usize)> = Vec::new();
        for i in 0..m {
            for j in 0..n {
                let bit = h[i * n + j] & 1;
                h_dense[i * n + j] = bit;
                if bit != 0 {
                    h_packed[i * n_words + (j >> 6)] |= 1u64 << (j & 63);
                    edge_row_col.push((i, j));
                }
            }
            check_ptr[i + 1] = edge_row_col.len();
        }

        let num_edges = edge_row_col.len();
        let check_edges: Vec<usize> = (0..num_edges).collect();

        let mut var_counts = vec![0usize; n];
        for &(_, j) in &edge_row_col {
            var_counts[j] += 1;
        }
        let mut var_ptr = vec![0usize; n + 1];
        for j in 0..n {
            var_ptr[j + 1] = var_ptr[j] + var_counts[j];
        }
        let mut cursor = var_ptr[0..n].to_vec();
        let mut var_edges = vec![0usize; num_edges];
        for (e_idx, &(_, j)) in edge_row_col.iter().enumerate() {
            var_edges[cursor[j]] = e_idx;
            cursor[j] += 1;
        }

        Self {
            m,
            n,
            n_words,
            h_dense,
            h_packed,
            num_edges,
            check_ptr,
            check_edges,
            var_ptr,
            var_edges,
        }
    }

    #[inline]
    fn syndrome_matches(&self, e_hat: &[u8], s: &[u8]) -> bool {
        let mut e_packed = [0u64; 16];
        let mut e_vec: Vec<u64>;
        let ep: &mut [u64] = if self.n_words <= 16 {
            &mut e_packed[..self.n_words]
        } else {
            e_vec = vec![0u64; self.n_words];
            &mut e_vec[..]
        };
        for (j, &b) in e_hat.iter().enumerate() {
            if b != 0 {
                ep[j >> 6] |= 1u64 << (j & 63);
            }
        }
        for i in 0..self.m {
            let row_pk = &self.h_packed[i * self.n_words..(i + 1) * self.n_words];
            let mut pop = 0u32;
            for w in 0..self.n_words {
                pop += (row_pk[w] & ep[w]).count_ones();
            }
            if ((pop & 1) as u8) != (s[i] & 1) {
                return false;
            }
        }
        true
    }

    fn decode_syndrome(
        &self,
        s: &[u8],
        prior_llr: f64,
        max_bp_iters: usize,
        damping: f64,
        osd_order: usize,
        e_out: &mut [u8],
    ) {
        if s.iter().all(|&x| (x & 1) == 0) {
            e_out.fill(0);
            return;
        }

        let mut msg_v2c = vec![prior_llr; self.num_edges];
        let mut msg_c2v = vec![0.0f64; self.num_edges];
        let mut posterior_llr = vec![prior_llr; self.n];
        let mut t_vals = Vec::with_capacity(16);

        for _ in 0..max_bp_iters {
            for i in 0..self.m {
                let start = self.check_ptr[i];
                let end = self.check_ptr[i + 1];
                if start == end {
                    continue;
                }
                t_vals.clear();
                for &e in &self.check_edges[start..end] {
                    let clipped = msg_v2c[e].clamp(-30.0, 30.0);
                    t_vals.push((0.5 * clipped).tanh());
                }
                let sign_s = if (s[i] & 1) != 0 { -1.0 } else { 1.0 };
                let deg = end - start;
                for idx_k in 0..deg {
                    let mut prod = sign_s;
                    for (idx_other, &tv) in t_vals.iter().enumerate() {
                        if idx_other != idx_k {
                            prod *= tv;
                        }
                    }
                    prod = prod.clamp(-1.0 + 1e-15, 1.0 - 1e-15);
                    let new_msg = 2.0 * prod.atanh();
                    let e = self.check_edges[start + idx_k];
                    msg_c2v[e] = (1.0 - damping) * new_msg + damping * msg_c2v[e];
                }
            }

            for j in 0..self.n {
                let start = self.var_ptr[j];
                let end = self.var_ptr[j + 1];
                let mut total = prior_llr;
                for &e in &self.var_edges[start..end] {
                    total += msg_c2v[e];
                }
                posterior_llr[j] = total;
                for &e in &self.var_edges[start..end] {
                    msg_v2c[e] = total - msg_c2v[e];
                }
                e_out[j] = if total < 0.0 { 1 } else { 0 };
            }

            if self.syndrome_matches(e_out, s) {
                return;
            }
        }

        // OSD-0 + OSD-1 Post-Processing with u64 bit-packed GF(2) Gauss-Jordan elimination
        let mut col_order: Vec<usize> = (0..self.n).collect();
        col_order.sort_by(|&a, &b| posterior_llr[a].total_cmp(&posterior_llr[b]));

        let aug_cols = self.n + 1;
        let aug_words = (aug_cols + 63) / 64;
        let mut aug = vec![0u64; self.m * aug_words];
        for r in 0..self.m {
            let r_pk = r * aug_words;
            let r_hd = r * self.n;
            for (perm_c, &orig_c) in col_order.iter().enumerate() {
                if self.h_dense[r_hd + orig_c] != 0 {
                    aug[r_pk + (perm_c >> 6)] |= 1u64 << (perm_c & 63);
                }
            }
            if (s[r] & 1) != 0 {
                aug[r_pk + (self.n >> 6)] |= 1u64 << (self.n & 63);
            }
        }

        let mut piv_cols: Vec<usize> = Vec::with_capacity(self.m);
        let mut is_piv = vec![false; self.n];
        let mut cur_r = 0usize;
        for c in 0..self.n {
            if cur_r >= self.m {
                break;
            }
            let cw = c >> 6;
            let cmask = 1u64 << (c & 63);
            let mut piv = None;
            for i in cur_r..self.m {
                if (aug[i * aug_words + cw] & cmask) != 0 {
                    piv = Some(i);
                    break;
                }
            }
            let Some(piv_i) = piv else {
                continue;
            };
            if piv_i != cur_r {
                for w in 0..aug_words {
                    aug.swap(cur_r * aug_words + w, piv_i * aug_words + w);
                }
            }
            for i in 0..self.m {
                if i != cur_r && (aug[i * aug_words + cw] & cmask) != 0 {
                    for w in 0..aug_words {
                        let pv = aug[cur_r * aug_words + w];
                        aug[i * aug_words + w] ^= pv;
                    }
                }
            }
            piv_cols.push(c);
            is_piv[c] = true;
            cur_r += 1;
        }

        let rank = piv_cols.len();
        let free_cols: Vec<usize> = (0..self.n).filter(|&c| !is_piv[c]).collect();
        let mut rhs = vec![0u8; rank];
        let rhs_w = self.n >> 6;
        let rhs_b = self.n & 63;
        for r_idx in 0..rank {
            rhs[r_idx] = ((aug[r_idx * aug_words + rhs_w] >> rhs_b) & 1) as u8;
        }

        let mut e_perm_best = vec![0u8; self.n];
        let mut best_weight = 0usize;
        for (r_idx, &pc) in piv_cols.iter().enumerate() {
            let b = rhs[r_idx];
            e_perm_best[pc] = b;
            best_weight += b as usize;
        }

        if osd_order >= 1 && !free_cols.is_empty() {
            let search_width = free_cols.len().min(24);
            let mut cand = vec![0u8; self.n];
            for &fc in &free_cols[..search_width] {
                cand.fill(0);
                cand[fc] = 1;
                let mut w_cand = 1usize;
                let fc_w = fc >> 6;
                let fc_b = fc & 63;
                for (r_idx, &pc) in piv_cols.iter().enumerate() {
                    let aug_bit = ((aug[r_idx * aug_words + fc_w] >> fc_b) & 1) as u8;
                    let b = rhs[r_idx] ^ aug_bit;
                    cand[pc] = b;
                    w_cand += b as usize;
                }
                if w_cand < best_weight {
                    best_weight = w_cand;
                    e_perm_best.copy_from_slice(&cand);
                }
            }
        }

        for (perm_c, &orig_c) in col_order.iter().enumerate() {
            e_out[orig_c] = e_perm_best[perm_c];
        }
    }
}

#[no_mangle]
pub extern "C" fn tqg_bp_osd_decode(
    h_ptr: *const u8,
    m: usize,
    n: usize,
    syndrome_ptr: *const u8,
    num_syndromes: usize,
    error_rate: f64,
    max_bp_iters: usize,
    damping: f64,
    osd_order: usize,
    errors_out_ptr: *mut u8,
) -> i32 {
    let res = catch_unwind(|| -> i32 {
        if m == 0 || n == 0 || num_syndromes == 0 {
            return 0;
        }
        let h = unsafe { slice::from_raw_parts(h_ptr, m * n) };
        let syndromes = unsafe { slice::from_raw_parts(syndrome_ptr, num_syndromes * m) };
        let errors_out = unsafe { slice::from_raw_parts_mut(errors_out_ptr, num_syndromes * n) };

        let p = error_rate.clamp(1e-7, 0.49);
        let prior_llr = ((1.0 - p) / p).ln();
        let graph = TannerGraph::from_parity_matrix(h, m, n);

        if num_syndromes == 1 {
            graph.decode_syndrome(syndromes, prior_llr, max_bp_iters, damping, osd_order, errors_out);
        } else {
            let workers = num_workers().min(num_syndromes).max(1);
            let chunk_shots = (num_syndromes + workers - 1) / workers;
            thread::scope(|sc| {
                for (c_idx, out_chunk) in errors_out.chunks_mut(chunk_shots * n).enumerate() {
                    let s_start = c_idx * chunk_shots;
                    let count = out_chunk.len() / n;
                    let s_slice = &syndromes[s_start * m..(s_start + count) * m];
                    let g_ref = &graph;
                    sc.spawn(move || {
                        for k in 0..count {
                            g_ref.decode_syndrome(
                                &s_slice[k * m..(k + 1) * m],
                                prior_llr,
                                max_bp_iters,
                                damping,
                                osd_order,
                                &mut out_chunk[k * n..(k + 1) * n],
                            );
                        }
                    });
                }
            });
        }
        0
    });
    res.unwrap_or(-99)
}

#[inline]
fn bitmatrix_mul_vec(mat_packed: &[u64], rows: usize, n_words: usize, vec_bits: &[u8], out: &mut [u8]) {
    let mut vp_stack = [0u64; 16];
    let mut vp_heap: Vec<u64>;
    let vp: &mut [u64] = if n_words <= 16 {
        &mut vp_stack[..n_words]
    } else {
        vp_heap = vec![0u64; n_words];
        &mut vp_heap[..]
    };
    for (j, &b) in vec_bits.iter().enumerate() {
        if (b & 1) != 0 {
            vp[j >> 6] |= 1u64 << (j & 63);
        }
    }
    for r in 0..rows {
        let mut pop = 0u32;
        let row_pk = &mat_packed[r * n_words..(r + 1) * n_words];
        for w in 0..n_words {
            pop += (row_pk[w] & vp[w]).count_ones();
        }
        out[r] = (pop & 1) as u8;
    }
}

fn pack_bitmatrix(mat: &[u8], rows: usize, cols: usize) -> Vec<u64> {
    let n_words = (cols + 63) / 64;
    let mut pk = vec![0u64; rows * n_words];
    for r in 0..rows {
        for c in 0..cols {
            if (mat[r * cols + c] & 1) != 0 {
                pk[r * n_words + (c >> 6)] |= 1u64 << (c & 63);
            }
        }
    }
    pk
}

#[no_mangle]
pub extern "C" fn tqg_css_memory_decode_batch(
    hx_ptr: *const u8,
    mx: usize,
    hz_ptr: *const u8,
    mz: usize,
    lx_ptr: *const u8,
    lz_ptr: *const u8,
    k_log: usize,
    n: usize,
    ex_batch_ptr: *const u8,
    ez_batch_ptr: *const u8,
    shots: usize,
    error_rate: f64,
    max_bp_iters: usize,
    damping: f64,
    osd_order: usize,
    logical_failures_out: *mut usize,
) -> i32 {
    let res = catch_unwind(|| -> i32 {
        if shots == 0 || n == 0 {
            unsafe { *logical_failures_out = 0 };
            return 0;
        }
        let hx = unsafe { slice::from_raw_parts(hx_ptr, mx * n) };
        let hz = unsafe { slice::from_raw_parts(hz_ptr, mz * n) };
        let lx = unsafe { slice::from_raw_parts(lx_ptr, k_log * n) };
        let lz = unsafe { slice::from_raw_parts(lz_ptr, k_log * n) };
        let ex_batch = unsafe { slice::from_raw_parts(ex_batch_ptr, shots * n) };
        let ez_batch = unsafe { slice::from_raw_parts(ez_batch_ptr, shots * n) };

        let p = error_rate.clamp(1e-7, 0.49);
        let prior_llr = ((1.0 - p) / p).ln();

        let graph_z = TannerGraph::from_parity_matrix(hz, mz, n);
        let graph_x = TannerGraph::from_parity_matrix(hx, mx, n);
        let n_words = (n + 63) / 64;
        let lx_packed = pack_bitmatrix(lx, k_log, n);
        let lz_packed = pack_bitmatrix(lz, k_log, n);

        let workers = num_workers().min(shots).max(1);
        let chunk = (shots + workers - 1) / workers;
        let mut partial_fails = vec![0usize; workers];

        thread::scope(|sc| {
            for (t_id, fail_slot) in partial_fails.iter_mut().enumerate() {
                let start = t_id * chunk;
                let end = (start + chunk).min(shots);
                if start >= end {
                    continue;
                }
                let gz = &graph_z;
                let gx = &graph_x;
                let lxp = &lx_packed;
                let lzp = &lz_packed;
                sc.spawn(move || {
                    let mut sz = vec![0u8; mz];
                    let mut sx = vec![0u8; mx];
                    let mut ex_hat = vec![0u8; n];
                    let mut ez_hat = vec![0u8; n];
                    let mut res_vec = vec![0u8; n];
                    let mut log_check = vec![0u8; k_log];
                    let mut local_f = 0usize;

                    for s_idx in start..end {
                        let ex = &ex_batch[s_idx * n..(s_idx + 1) * n];
                        let ez = &ez_batch[s_idx * n..(s_idx + 1) * n];

                        bitmatrix_mul_vec(&gz.h_packed, mz, n_words, ex, &mut sz);
                        gz.decode_syndrome(&sz, prior_llr, max_bp_iters, damping, osd_order, &mut ex_hat);
                        for j in 0..n {
                            res_vec[j] = ex[j] ^ ex_hat[j];
                        }
                        bitmatrix_mul_vec(lzp, k_log, n_words, &res_vec, &mut log_check);
                        let fail_x = log_check.iter().any(|&b| b != 0);

                        let mut fail_z = false;
                        if !fail_x {
                            bitmatrix_mul_vec(&gx.h_packed, mx, n_words, ez, &mut sx);
                            gx.decode_syndrome(&sx, prior_llr, max_bp_iters, damping, osd_order, &mut ez_hat);
                            for j in 0..n {
                                res_vec[j] = ez[j] ^ ez_hat[j];
                            }
                            bitmatrix_mul_vec(lxp, k_log, n_words, &res_vec, &mut log_check);
                            fail_z = log_check.iter().any(|&b| b != 0);
                        }

                        if fail_x || fail_z {
                            local_f += 1;
                        }
                    }
                    *fail_slot = local_f;
                });
            }
        });

        unsafe {
            *logical_failures_out = partial_fails.into_iter().sum();
        }
        0
    });
    res.unwrap_or(-99)
}

// ============================================================================
// 4. Multithreaded Complex128 Statevector & Parallel 6^K Circuit Knitting
// ============================================================================

#[derive(Clone, Copy, Default)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
}

#[inline]
fn expand_1q_index(pair_idx: usize, bit_pos: usize) -> (usize, usize) {
    let low_mask = (1usize << bit_pos) - 1;
    let i0 = ((pair_idx & !low_mask) << 1) | (pair_idx & low_mask);
    (i0, i0 | (1usize << bit_pos))
}

#[inline]
fn expand_2q_index(quad_idx: usize, bit_hi: usize, bit_lo: usize) -> usize {
    // Insert 0 at bit_lo first, then 0 at bit_hi (where bit_hi > bit_lo)
    let low_mask = (1usize << bit_lo) - 1;
    let t = ((quad_idx & !low_mask) << 1) | (quad_idx & low_mask);
    let hi_mask = (1usize << bit_hi) - 1;
    ((t & !hi_mask) << 1) | (t & hi_mask)
}

fn apply_1q_inplace(psi: &mut [C64], n: usize, wire: usize, mat: &[C64; 4], parallel: bool) {
    let bit_pos = n - 1 - wire;
    let num_pairs = 1usize << (n - 1);
    let [u00, u01, u10, u11] = *mat;

    if parallel && num_pairs >= 4096 {
        let workers = num_workers().min(16);
        let ptr_addr = psi.as_mut_ptr() as usize;
        let chunk = (num_pairs + workers - 1) / workers;
        thread::scope(|sc| {
            for t_id in 0..workers {
                let start = t_id * chunk;
                let end = (start + chunk).min(num_pairs);
                if start >= end {
                    continue;
                }
                sc.spawn(move || {
                    let base_ptr = ptr_addr as *mut C64;
                    for p in start..end {
                        let (i0, i1) = expand_1q_index(p, bit_pos);
                        unsafe {
                            let a0 = *base_ptr.add(i0);
                            let a1 = *base_ptr.add(i1);
                            *base_ptr.add(i0) = u00.mul(a0).add(u01.mul(a1));
                            *base_ptr.add(i1) = u10.mul(a0).add(u11.mul(a1));
                        }
                    }
                });
            }
        });
    } else {
        for p in 0..num_pairs {
            let (i0, i1) = expand_1q_index(p, bit_pos);
            let a0 = psi[i0];
            let a1 = psi[i1];
            psi[i0] = u00.mul(a0).add(u01.mul(a1));
            psi[i1] = u10.mul(a0).add(u11.mul(a1));
        }
    }
}

fn apply_2q_inplace(psi: &mut [C64], n: usize, w0: usize, w1: usize, mat: &[C64; 16], parallel: bool) {
    let b0 = n - 1 - w0;
    let b1 = n - 1 - w1;
    let mask0 = 1usize << b0;
    let mask1 = 1usize << b1;
    let (bit_hi, bit_lo) = if b0 > b1 { (b0, b1) } else { (b1, b0) };
    let num_quads = 1usize << (n - 2);

    if parallel && num_quads >= 4096 {
        let workers = num_workers().min(16);
        let ptr_addr = psi.as_mut_ptr() as usize;
        let chunk = (num_quads + workers - 1) / workers;
        thread::scope(|sc| {
            for t_id in 0..workers {
                let start = t_id * chunk;
                let end = (start + chunk).min(num_quads);
                if start >= end {
                    continue;
                }
                sc.spawn(move || {
                    let base_ptr = ptr_addr as *mut C64;
                    for q in start..end {
                        let i00 = expand_2q_index(q, bit_hi, bit_lo);
                        let idxs = [i00, i00 | mask1, i00 | mask0, i00 | mask0 | mask1];
                        unsafe {
                            let v = [
                                *base_ptr.add(idxs[0]),
                                *base_ptr.add(idxs[1]),
                                *base_ptr.add(idxs[2]),
                                *base_ptr.add(idxs[3]),
                            ];
                            for r in 0..4 {
                                let row = &mat[r * 4..(r + 1) * 4];
                                let acc = row[0]
                                    .mul(v[0])
                                    .add(row[1].mul(v[1]))
                                    .add(row[2].mul(v[2]))
                                    .add(row[3].mul(v[3]));
                                *base_ptr.add(idxs[r]) = acc;
                            }
                        }
                    }
                });
            }
        });
    } else {
        for q in 0..num_quads {
            let i00 = expand_2q_index(q, bit_hi, bit_lo);
            let idxs = [i00, i00 | mask1, i00 | mask0, i00 | mask0 | mask1];
            let v = [psi[idxs[0]], psi[idxs[1]], psi[idxs[2]], psi[idxs[3]]];
            for r in 0..4 {
                let row = &mat[r * 4..(r + 1) * 4];
                psi[idxs[r]] = row[0]
                    .mul(v[0])
                    .add(row[1].mul(v[1]))
                    .add(row[2].mul(v[2]))
                    .add(row[3].mul(v[3]));
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn tqg_statevector_evolve(
    psi_re_im_ptr: *mut f64,
    num_qubits: usize,
    op_arities_ptr: *const u8,
    q0_ptr: *const u32,
    q1_ptr: *const u32,
    mats_re_im_ptr: *const f64,
    num_ops: usize,
) -> i32 {
    let res = catch_unwind(|| -> i32 {
        if num_qubits == 0 || num_ops == 0 {
            return 0;
        }
        let dim = 1usize << num_qubits;
        let psi = unsafe { slice::from_raw_parts_mut(psi_re_im_ptr as *mut C64, dim) };
        let arities = unsafe { slice::from_raw_parts(op_arities_ptr, num_ops) };
        let q0_arr = unsafe { slice::from_raw_parts(q0_ptr, num_ops) };
        let q1_arr = unsafe { slice::from_raw_parts(q1_ptr, num_ops) };
        let mats = unsafe { slice::from_raw_parts(mats_re_im_ptr as *const C64, num_ops * 16) };

        for idx in 0..num_ops {
            let m_base = &mats[idx * 16..(idx + 1) * 16];
            if arities[idx] == 1 {
                let mut m4 = [C64::default(); 4];
                m4.copy_from_slice(&m_base[0..4]);
                apply_1q_inplace(psi, num_qubits, q0_arr[idx] as usize, &m4, true);
            } else if arities[idx] == 2 {
                let mut m16 = [C64::default(); 16];
                m16.copy_from_slice(m_base);
                apply_2q_inplace(
                    psi,
                    num_qubits,
                    q0_arr[idx] as usize,
                    q1_arr[idx] as usize,
                    &m16,
                    true,
                );
            } else {
                return -2;
            }
        }
        0
    });
    res.unwrap_or(-99)
}

// Channel encoding for _CZ_KNIT_CHANNELS:
// 0: (+0.5, S, S)
// 1: (+0.5, Sdg, Sdg)
// 2: (+0.5, Id, ProjZ)
// 3: (-0.5, Z, ProjZ)
// 4: (+0.5, ProjZ, Id)
// 5: (-0.5, ProjZ, Z)
// Channel op codes: 0=Id, 1=S, 2=Sdg, 3=Z, 4=ProjZ
const KNIT_CHANNELS: [(f64, u8, u8); 6] = [
    (0.5, 1, 1),
    (0.5, 2, 2),
    (0.5, 0, 4),
    (-0.5, 3, 4),
    (0.5, 4, 0),
    (-0.5, 4, 3),
];

fn apply_channel_op_to_branches(branches: &mut Vec<(f64, Vec<C64>)>, n: usize, wire: usize, ch_op: u8) {
    match ch_op {
        0 => {} // Identity
        1 => {
            // S = diag(1, i)
            let m = [
                C64::new(1.0, 0.0),
                C64::new(0.0, 0.0),
                C64::new(0.0, 0.0),
                C64::new(0.0, 1.0),
            ];
            for (_, vec) in branches.iter_mut() {
                apply_1q_inplace(vec, n, wire, &m, false);
            }
        }
        2 => {
            // Sdg = diag(1, -i)
            let m = [
                C64::new(1.0, 0.0),
                C64::new(0.0, 0.0),
                C64::new(0.0, 0.0),
                C64::new(0.0, -1.0),
            ];
            for (_, vec) in branches.iter_mut() {
                apply_1q_inplace(vec, n, wire, &m, false);
            }
        }
        3 => {
            // Z = diag(1, -1)
            let m = [
                C64::new(1.0, 0.0),
                C64::new(0.0, 0.0),
                C64::new(0.0, 0.0),
                C64::new(-1.0, 0.0),
            ];
            for (_, vec) in branches.iter_mut() {
                apply_1q_inplace(vec, n, wire, &m, false);
            }
        }
        4 => {
            // Signed Z-basis projective channel D_Z(rho) = Pi_0 rho Pi_0 - Pi_1 rho Pi_1
            let dim = 1usize << n;
            let bit_mask = 1usize << (n - 1 - wire);
            let mut next_branches: Vec<(f64, Vec<C64>)> = Vec::with_capacity(branches.len() * 2);
            for (wt, vec) in branches.iter() {
                let mut prob0 = 0.0f64;
                let mut prob1 = 0.0f64;
                for idx in 0..dim {
                    let ns = vec[idx].norm_sq();
                    if (idx & bit_mask) == 0 {
                        prob0 += ns;
                    } else {
                        prob1 += ns;
                    }
                }
                if prob0 > 1e-30 {
                    let inv0 = 1.0 / prob0.sqrt();
                    let mut v0 = vec![C64::default(); dim];
                    for idx in 0..dim {
                        if (idx & bit_mask) == 0 {
                            v0[idx] = vec[idx].scale(inv0);
                        }
                    }
                    next_branches.push((*wt * prob0, v0));
                }
                if prob1 > 1e-30 {
                    let inv1 = 1.0 / prob1.sqrt();
                    let mut v1 = vec![C64::default(); dim];
                    for idx in 0..dim {
                        if (idx & bit_mask) != 0 {
                            v1[idx] = vec[idx].scale(inv1);
                        }
                    }
                    next_branches.push((-*wt * prob1, v1));
                }
            }
            *branches = next_branches;
        }
        _ => {}
    }
}

fn pauli_string_expval_c64(psi: &[C64], n: usize, qubits: &[u32], kinds: &[u8]) -> f64 {
    // Direct O(2^n) bit-flip & phase inner product <psi | P | psi> without allocating ket!
    let dim = 1usize << n;
    let mut flip_mask = 0usize;
    let mut z_mask = 0usize;
    let mut y_count = 0usize;

    for (&q, &k) in qubits.iter().zip(kinds.iter()) {
        let bit = 1usize << (n - 1 - (q as usize));
        match k {
            1 => {
                // X|b> = |b^1>
                flip_mask |= bit;
            }
            2 => {
                // Y|0> = +i|1>, Y|1> = -i|0> => i * (-1)^b |b^1>
                flip_mask |= bit;
                z_mask |= bit;
                y_count += 1;
            }
            3 => {
                // Z|b> = (-1)^b |b>
                z_mask |= bit;
            }
            _ => {}
        }
    }

    // i^{y_count}:
    let base_phase = match y_count & 3 {
        0 => C64::new(1.0, 0.0),
        1 => C64::new(0.0, 1.0),
        2 => C64::new(-1.0, 0.0),
        _ => C64::new(0.0, -1.0),
    };

    let mut real_sum = 0.0f64;
    for col in 0..dim {
        let row = col ^ flip_mask;
        let sgn = if ((col & z_mask).count_ones() & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        let amp = psi[col].mul(base_phase).scale(sgn);
        let bra = psi[row];
        // Re(conj(bra) * amp) = bra.re * amp.re + bra.im * amp.im
        real_sum += bra.re * amp.re + bra.im * amp.im;
    }
    real_sum
}

#[no_mangle]
pub extern "C" fn tqg_knit_evaluate_bipartite(
    n_a: usize,
    n_b: usize,
    num_cuts: usize,
    psi_a0_ptr: *const f64,
    psi_b0_ptr: *const f64,
    inst_kind_ptr: *const u8,
    inst_arity_ptr: *const u8,
    inst_q0_ptr: *const u32,
    inst_q1_ptr: *const u32,
    inst_cut_idx_ptr: *const u32,
    local_mats_ptr: *const f64,
    num_insts: usize,
    num_terms: usize,
    term_coeffs_ptr: *const f64,
    pa_offsets_ptr: *const usize,
    pa_qubits_ptr: *const u32,
    pa_kinds_ptr: *const u8,
    pb_offsets_ptr: *const usize,
    pb_qubits_ptr: *const u32,
    pb_kinds_ptr: *const u8,
    expval_out_ptr: *mut f64,
) -> i32 {
    let res = catch_unwind(|| -> i32 {
        let dim_a = 1usize << n_a;
        let dim_b = 1usize << n_b;
        let psi_a0 = unsafe { slice::from_raw_parts(psi_a0_ptr as *const C64, dim_a) };
        let psi_b0 = unsafe { slice::from_raw_parts(psi_b0_ptr as *const C64, dim_b) };

        let inst_kind = if num_insts == 0 { &[][..] } else { unsafe { slice::from_raw_parts(inst_kind_ptr, num_insts) } };
        let inst_arity = if num_insts == 0 { &[][..] } else { unsafe { slice::from_raw_parts(inst_arity_ptr, num_insts) } };
        let inst_q0 = if num_insts == 0 { &[][..] } else { unsafe { slice::from_raw_parts(inst_q0_ptr, num_insts) } };
        let inst_q1 = if num_insts == 0 { &[][..] } else { unsafe { slice::from_raw_parts(inst_q1_ptr, num_insts) } };
        let inst_cut_idx = if num_insts == 0 { &[][..] } else { unsafe { slice::from_raw_parts(inst_cut_idx_ptr, num_insts) } };
        let local_mats = if num_insts == 0 { &[][..] } else { unsafe { slice::from_raw_parts(local_mats_ptr as *const C64, num_insts * 16) } };

        let term_coeffs = if num_terms == 0 { &[][..] } else { unsafe { slice::from_raw_parts(term_coeffs_ptr, num_terms) } };
        let pa_offsets = unsafe { slice::from_raw_parts(pa_offsets_ptr, num_terms + 1) };
        let pb_offsets = unsafe { slice::from_raw_parts(pb_offsets_ptr, num_terms + 1) };
        let total_pa = pa_offsets[num_terms];
        let total_pb = pb_offsets[num_terms];
        let pa_qubits = if total_pa == 0 { &[][..] } else { unsafe { slice::from_raw_parts(pa_qubits_ptr, total_pa) } };
        let pa_kinds = if total_pa == 0 { &[][..] } else { unsafe { slice::from_raw_parts(pa_kinds_ptr, total_pa) } };
        let pb_qubits = if total_pb == 0 { &[][..] } else { unsafe { slice::from_raw_parts(pb_qubits_ptr, total_pb) } };
        let pb_kinds = if total_pb == 0 { &[][..] } else { unsafe { slice::from_raw_parts(pb_kinds_ptr, total_pb) } };

        let num_configs = 6usize.pow(num_cuts as u32);
        let workers = if num_configs >= 6 {
            num_workers().min(num_configs).max(1)
        } else {
            1
        };
        let chunk = (num_configs + workers - 1) / workers;
        let mut partial_sums = vec![0.0f64; workers];

        thread::scope(|sc| {
            for (t_id, sum_slot) in partial_sums.iter_mut().enumerate() {
                let start = t_id * chunk;
                let end = (start + chunk).min(num_configs);
                if start >= end {
                    continue;
                }
                sc.spawn(move || {
                    let mut choices = vec![0usize; num_cuts];
                    let mut branches_a: Vec<(f64, Vec<C64>)> = Vec::with_capacity(8);
                    let mut branches_b: Vec<(f64, Vec<C64>)> = Vec::with_capacity(8);
                    let mut local_total = 0.0f64;

                    for cfg_idx in start..end {
                        // Decode base-6 tuple matching itertools.product(range(6), repeat=num_cuts)
                        let mut rem = cfg_idx;
                        for pos in (0..num_cuts).rev() {
                            choices[pos] = rem % 6;
                            rem /= 6;
                        }

                        let mut coeff_prod = 1.0f64;
                        for &c_i in &choices {
                            coeff_prod *= KNIT_CHANNELS[c_i].0;
                        }

                        branches_a.clear();
                        branches_a.push((1.0, psi_a0.to_vec()));
                        branches_b.clear();
                        branches_b.push((1.0, psi_b0.to_vec()));

                        for idx in 0..num_insts {
                            match inst_kind[idx] {
                                0 => {
                                    // Local unitary on A
                                    let m_slice = &local_mats[idx * 16..(idx + 1) * 16];
                                    if inst_arity[idx] == 1 {
                                        let mut m4 = [C64::default(); 4];
                                        m4.copy_from_slice(&m_slice[0..4]);
                                        for (_, vec) in branches_a.iter_mut() {
                                            apply_1q_inplace(vec, n_a, inst_q0[idx] as usize, &m4, false);
                                        }
                                    } else {
                                        let mut m16 = [C64::default(); 16];
                                        m16.copy_from_slice(m_slice);
                                        for (_, vec) in branches_a.iter_mut() {
                                            apply_2q_inplace(
                                                vec,
                                                n_a,
                                                inst_q0[idx] as usize,
                                                inst_q1[idx] as usize,
                                                &m16,
                                                false,
                                            );
                                        }
                                    }
                                }
                                1 => {
                                    // Local unitary on B
                                    let m_slice = &local_mats[idx * 16..(idx + 1) * 16];
                                    if inst_arity[idx] == 1 {
                                        let mut m4 = [C64::default(); 4];
                                        m4.copy_from_slice(&m_slice[0..4]);
                                        for (_, vec) in branches_b.iter_mut() {
                                            apply_1q_inplace(vec, n_b, inst_q0[idx] as usize, &m4, false);
                                        }
                                    } else {
                                        let mut m16 = [C64::default(); 16];
                                        m16.copy_from_slice(m_slice);
                                        for (_, vec) in branches_b.iter_mut() {
                                            apply_2q_inplace(
                                                vec,
                                                n_b,
                                                inst_q0[idx] as usize,
                                                inst_q1[idx] as usize,
                                                &m16,
                                                false,
                                            );
                                        }
                                    }
                                }
                                2 => {
                                    // Cut CZ with q0 in A, q1 in B
                                    let ch = KNIT_CHANNELS[choices[inst_cut_idx[idx] as usize]];
                                    apply_channel_op_to_branches(&mut branches_a, n_a, inst_q0[idx] as usize, ch.1);
                                    apply_channel_op_to_branches(&mut branches_b, n_b, inst_q1[idx] as usize, ch.2);
                                }
                                3 => {
                                    // Cut CZ with q0 in B, q1 in A
                                    let ch = KNIT_CHANNELS[choices[inst_cut_idx[idx] as usize]];
                                    apply_channel_op_to_branches(&mut branches_b, n_b, inst_q0[idx] as usize, ch.1);
                                    apply_channel_op_to_branches(&mut branches_a, n_a, inst_q1[idx] as usize, ch.2);
                                }
                                _ => {}
                            }
                        }

                        for t_i in 0..num_terms {
                            let qa = &pa_qubits[pa_offsets[t_i]..pa_offsets[t_i + 1]];
                            let ka = &pa_kinds[pa_offsets[t_i]..pa_offsets[t_i + 1]];
                            let qb = &pb_qubits[pb_offsets[t_i]..pb_offsets[t_i + 1]];
                            let kb = &pb_kinds[pb_offsets[t_i]..pb_offsets[t_i + 1]];

                            let mut exp_a = 0.0f64;
                            for (wt, va) in &branches_a {
                                exp_a += *wt * pauli_string_expval_c64(va, n_a, qa, ka);
                            }
                            let mut exp_b = 0.0f64;
                            for (wt, vb) in &branches_b {
                                exp_b += *wt * pauli_string_expval_c64(vb, n_b, qb, kb);
                            }
                            local_total += coeff_prod * term_coeffs[t_i] * exp_a * exp_b;
                        }
                    }
                    *sum_slot = local_total;
                });
            }
        });

        unsafe {
            *expval_out_ptr = partial_sums.into_iter().sum();
        }
        0
    });
    res.unwrap_or(-99)
}
