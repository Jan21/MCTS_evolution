//! `delpi_simple` — DeLPI-style one-helper subgoal instances on 2-robot
//! Ricochet Robots boards. Implements delpi-work/SPEC.md §1–§7 (v1.1,
//! 2026-09-07); the CLI wrapper lives in `bin/datagen.rs`.
//!
//! Layout of this file:
//!   1. PRNG (SPEC §2) — the ONLY randomness in the engine (DESIGN §8
//!      amendment, documented at the end of DESIGN.md).
//!   2. `gen_walls` — port of `nn/gen_grids.py::gen_walls` (SPEC §2).
//!   3. [`Tables`] — the per-board joint transition table over u16 states
//!      `p1*ncells + p2` plus the reverse-adjacency CSR (SPEC §4).
//!   4. [`analyze`] — the optimal-DAG classifier with the 8 acceptance
//!      conditions of SPEC §3, plus the SPEC §3b clarity statistics
//!      [`alt_subgoals_dplus1`] / [`blind_candidates`].
//!   5. [`generate`] — per-board sampling and the global de-duplication pass
//!      (SPEC §5), JSONL + manifest output (SPEC §6).
//!
//! Determinism: every random draw comes from a per-board [`Rng`] seeded from
//! `(--seed, env_id)`, boards are generated independently and their output
//! lines are concatenated in `env_id` order, so the bytes of `boards.jsonl`
//! and `instances.jsonl` do not depend on `--threads`. The v1.1 global
//! de-duplication pass runs on the main thread over the collected boards in
//! `env_id` order, so it is thread-independent too (a board's kept subset
//! does now depend on the boards before it — see DESIGN §11).
//!
//! Robot-stop convention: an edge is a "robot stop" iff a walls-only slide
//! from the same cell in the same direction would have gone FURTHER (the
//! causal reading of SPEC §3). When a wall and the other robot coincide at
//! the same stop the wall wins and the edge is a wall stop — the mover would
//! have stopped there without the helper, so it is not a dependent slide.

use std::collections::VecDeque;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::Serialize;

use crate::physics::Walls;

// ---------------------------------------------------------------------------
// 1. PRNG (SPEC §2)
// ---------------------------------------------------------------------------

/// xoshiro256** seeded through SplitMix64, inline (no external crate).
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    /// SPEC §2: SplitMix64 state
    /// `seed * 0x9E3779B97F4A7C15 ^ (env_id + 1) * 0xD1B54A32D192ED03`
    /// (wrapping), four outputs become the xoshiro256** state.
    pub fn seeded(seed: u64, env_id: u64) -> Rng {
        let mut st = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ env_id.wrapping_add(1).wrapping_mul(0xD1B5_4A32_D192_ED03);
        let mut s = [0u64; 4];
        for slot in s.iter_mut() {
            *slot = splitmix64(&mut st);
        }
        if s == [0, 0, 0, 0] {
            s[0] = 1; // xoshiro degenerates on the all-zero state
        }
        Rng { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// SPEC §2: `(next_u64() >> 32) * k >> 32`; uniform up to a < 2^-32 bias.
    #[inline]
    pub fn below(&mut self, k: usize) -> usize {
        debug_assert!(k > 0 && k <= u32::MAX as usize);
        (((self.next_u64() >> 32) * k as u64) >> 32) as usize
    }
}

// ---------------------------------------------------------------------------
// 2. Board generation (SPEC §2 = nn/gen_grids.py::gen_walls)
// ---------------------------------------------------------------------------

/// Port of `nn/gen_grids.py::gen_walls`: border + `walls` mirrored interior
/// segments placed by rejection sampling. Returned strings are sorted
/// subsets of "ENSW", indexed by cell id `y*n + x`.
/// Defence in depth for [`gen_walls`]: a board of side `n` holds only
/// `2*n*(n-1)` interior segments, so a larger `walls` could never terminate.
/// [`generate`] rejects that up front (SPEC §7); the library entry point
/// clamps instead of hanging.
pub fn placeable_interior_segments(n: u16) -> usize {
    let nu = n as usize;
    2 * nu * nu.saturating_sub(1)
}

pub fn gen_walls(n: u16, walls: usize, rng: &mut Rng) -> Vec<String> {
    let nu = n as usize;
    // never spin forever: `walls` above the placeable cap is impossible, and
    // even at the cap the rejection sampler gets a (very generous) attempt
    // budget so a caller can never hang a whole Slurm job on this loop.
    let walls = walls.min(placeable_interior_segments(n));
    let mut attempts_left: u64 = 1_000_000 + 4_000 * walls as u64;
    let idx = |x: usize, y: usize| y * nu + x;
    let mut sides: Vec<[bool; 4]> = vec![[false; 4]; nu * nu]; // E N S W
    const E: usize = 0;
    const NN: usize = 1;
    const S: usize = 2;
    const W: usize = 3;

    for x in 0..nu {
        sides[idx(x, 0)][NN] = true;
        sides[idx(x, nu - 1)][S] = true;
    }
    for y in 0..nu {
        sides[idx(0, y)][W] = true;
        sides[idx(nu - 1, y)][E] = true;
    }

    let letters = [NN, S, E, W]; // "NSEW"
    let mut placed = 0usize;
    while placed < walls {
        if attempts_left == 0 {
            break; // unreachable given the clamp above; never hang
        }
        attempts_left -= 1;
        let x = rng.below(nu);
        let y = rng.below(nu);
        let d = letters[rng.below(4)];
        let (a, b, nx, ny) = match d {
            E if x + 1 < nu => (E, W, x + 1, y),
            W if x > 0 => (W, E, x - 1, y),
            S if y + 1 < nu => (S, NN, x, y + 1),
            NN if y > 0 => (NN, S, x, y - 1),
            _ => continue,
        };
        if sides[idx(x, y)][a] {
            continue;
        }
        sides[idx(x, y)][a] = true;
        sides[idx(nx, ny)][b] = true;
        placed += 1;
    }

    sides
        .iter()
        .map(|s| {
            // sorted "ENSW"
            let mut out = String::new();
            if s[E] {
                out.push('E');
            }
            if s[NN] {
                out.push('N');
            }
            if s[S] {
                out.push('S');
            }
            if s[W] {
                out.push('W');
            }
            out
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 3. Joint transition table + reverse CSR (SPEC §4)
// ---------------------------------------------------------------------------

const ILLEGAL: u32 = 1 << 31;
const ROBOT_STOP: u32 = 1 << 30;
/// `d_goal` sentinel for "unreachable" (SPEC §4: 255).
pub const UNREACHABLE: u8 = 255;
const MAX_DIST: u8 = 253;

/// Per-board joint transition table over states `s = p1*ncells + p2`
/// (`p1 != p2`; for `n = 16` this is exactly SPEC's `p1*256 + p2`, u16).
pub struct Tables {
    n: u16,
    ncells: usize,
    nstates: usize,
    /// `[s*8 + slot*4 + dir]`: bit31 illegal, bit30 robot stop, low 16 bits
    /// the successor state.
    edges: Vec<u32>,
    rev_start: Vec<u32>,
    rev_pred: Vec<u16>,
    /// `[cell*4 + dir]`: walls-only stop cell (no robots on the board).
    ray: Vec<u16>,
}

/// O(1) slide of `c` in `dir` with a single blocker `q`, given the walls-only
/// ray table. `robot_stop` is the CAUSAL rule of SPEC §3: true iff the
/// walls-only slide would have gone further.
#[inline]
fn slide_one_ray(ray: &[u16], nu: usize, c: usize, dir: usize, q: usize) -> (usize, bool) {
    let (cx, cy) = (c % nu, c / nu);
    let w = ray[c * 4 + dir] as usize;
    let (wx, wy) = (w % nu, w / nu);
    let (qx, qy) = (q % nu, q / nu);
    match dir {
        0 => {
            if qx == cx && qy < cy && qy >= wy {
                ((qy + 1) * nu + cx, true)
            } else {
                (w, false)
            }
        }
        1 => {
            if qx == cx && qy > cy && qy <= wy {
                ((qy - 1) * nu + cx, true)
            } else {
                (w, false)
            }
        }
        2 => {
            if qy == cy && qx < cx && qx >= wx {
                (cy * nu + qx + 1, true)
            } else {
                (w, false)
            }
        }
        _ => {
            if qy == cy && qx > cx && qx <= wx {
                (cy * nu + qx - 1, true)
            } else {
                (w, false)
            }
        }
    }
}

impl Tables {
    pub fn n(&self) -> u16 {
        self.n
    }
    pub fn ncells(&self) -> usize {
        self.ncells
    }
    pub fn nstates(&self) -> usize {
        self.nstates
    }
    #[inline]
    pub fn state(&self, p1: usize, p2: usize) -> usize {
        p1 * self.ncells + p2
    }
    #[inline]
    pub fn split_state(&self, s: usize) -> (usize, usize) {
        (s / self.ncells, s % self.ncells)
    }
    /// `(successor state, robot_stop)` or `None` when the move is a no-op.
    #[inline]
    pub fn edge(&self, s: usize, slot: usize, dir: usize) -> Option<(usize, bool)> {
        let e = self.edges[s * 8 + slot * 4 + dir];
        if e & ILLEGAL != 0 {
            None
        } else {
            Some(((e & 0xFFFF) as usize, e & ROBOT_STOP != 0))
        }
    }

    /// Walls-only stop cell of a slide from `c` in `dir` (no robots).
    #[inline]
    pub fn ray_stop(&self, c: usize, dir: usize) -> usize {
        self.ray[c * 4 + dir] as usize
    }
    /// Slide `c` in `dir` with a single static blocker on `q`:
    /// `(stop cell, robot_stop)` under the causal rule of SPEC §3. The stop
    /// equals `c` when the slide does not move (not a legal move).
    #[inline]
    pub fn slide_blocked(&self, c: usize, dir: usize, q: usize) -> (usize, bool) {
        slide_one_ray(&self.ray, self.n as usize, c, dir, q)
    }

    pub fn new(walls: &Walls) -> Tables {
        let n = walls.n();
        let nu = n as usize;
        let ncells = nu * nu;
        assert!(
            ncells <= 256,
            "delpi_simple packs joint states into u16; n*n must be <= 256 (n <= 16), got n = {n}"
        );
        let nstates = ncells * ncells;

        // walls-only ray stop cell per (cell, dir), built with the exact
        // `can_leave` rule of physics::slide.
        let mut ray = vec![0u16; ncells * 4];
        for x in 0..nu {
            for y in 0..nu {
                // up
                let c = y * nu + x;
                ray[c * 4] = if y > 0 && !walls.has_down(x as u16, (y - 1) as u16) {
                    ray[((y - 1) * nu + x) * 4]
                } else {
                    c as u16
                };
                // left
                ray[c * 4 + 2] = if x > 0 && !walls.has_right((x - 1) as u16, y as u16) {
                    ray[(y * nu + (x - 1)) * 4 + 2]
                } else {
                    c as u16
                };
            }
        }
        for x in 0..nu {
            for y in (0..nu).rev() {
                let c = y * nu + x;
                ray[c * 4 + 1] = if y + 1 < nu && !walls.has_down(x as u16, y as u16) {
                    ray[((y + 1) * nu + x) * 4 + 1]
                } else {
                    c as u16
                };
            }
        }
        for y in 0..nu {
            for x in (0..nu).rev() {
                let c = y * nu + x;
                ray[c * 4 + 3] = if x + 1 < nu && !walls.has_right(x as u16, y as u16) {
                    ray[(y * nu + (x + 1)) * 4 + 3]
                } else {
                    c as u16
                };
            }
        }

        let slide_one = |c: usize, dir: usize, q: usize| -> (usize, bool) {
            slide_one_ray(&ray, nu, c, dir, q)
        };

        let mut edges = vec![ILLEGAL; nstates * 8];
        for p1 in 0..ncells {
            for p2 in 0..ncells {
                if p1 == p2 {
                    continue; // stays ILLEGAL: invalid joint state
                }
                let s = p1 * ncells + p2;
                for dir in 0..4 {
                    // slot 0 = mover
                    let (stop, robot) = slide_one(p1, dir, p2);
                    if stop != p1 {
                        let ns = stop * ncells + p2;
                        edges[s * 8 + dir] =
                            ns as u32 | if robot { ROBOT_STOP } else { 0 };
                    }
                    // slot 1 = helper
                    let (stop, robot) = slide_one(p2, dir, p1);
                    if stop != p2 {
                        let ns = p1 * ncells + stop;
                        edges[s * 8 + 4 + dir] =
                            ns as u32 | if robot { ROBOT_STOP } else { 0 };
                    }
                }
            }
        }

        // reverse adjacency, CSR
        let mut rev_start = vec![0u32; nstates + 1];
        for e in edges.iter() {
            if e & ILLEGAL == 0 {
                rev_start[(e & 0xFFFF) as usize + 1] += 1;
            }
        }
        for i in 0..nstates {
            rev_start[i + 1] += rev_start[i];
        }
        let mut fill = rev_start.clone();
        let mut rev_pred = vec![0u16; rev_start[nstates] as usize];
        for s in 0..nstates {
            for k in 0..8 {
                let e = edges[s * 8 + k];
                if e & ILLEGAL == 0 {
                    let t = (e & 0xFFFF) as usize;
                    rev_pred[fill[t] as usize] = s as u16;
                    fill[t] += 1;
                }
            }
        }

        Tables {
            n,
            ncells,
            nstates,
            edges,
            rev_start,
            rev_pred,
            ray,
        }
    }

    /// SPEC §4: reverse BFS from the goal set `{ p1 == target }` over reversed
    /// transitions. `result[s]` = optimal move count from `s`, [`UNREACHABLE`]
    /// (255) when no optimal solution exists.
    pub fn goal_dist(&self, target: usize) -> Vec<u8> {
        let mut dist = vec![UNREACHABLE; self.nstates];
        let mut q: VecDeque<u32> = VecDeque::new();
        for p2 in 0..self.ncells {
            if p2 == target {
                continue;
            }
            let s = target * self.ncells + p2;
            dist[s] = 0;
            q.push_back(s as u32);
        }
        while let Some(s) = q.pop_front() {
            let d = dist[s as usize];
            if d >= MAX_DIST {
                continue;
            }
            let lo = self.rev_start[s as usize] as usize;
            let hi = self.rev_start[s as usize + 1] as usize;
            for &p in &self.rev_pred[lo..hi] {
                if dist[p as usize] == UNREACHABLE {
                    dist[p as usize] = d + 1;
                    q.push_back(p as u32);
                }
            }
        }
        dist
    }

    /// SPEC §3: canonical optimal sequence — at each node the optimal edge
    /// with the smallest key `(slot == 1 ? 0 : 1, dir)`.
    pub fn canonical_moves(&self, dgoal: &[u8], s0: usize) -> Vec<(u8, u8)> {
        let mut out = Vec::new();
        let mut s = s0;
        while dgoal[s] > 0 {
            let want = dgoal[s] - 1;
            let mut chosen = None;
            'outer: for &slot in &[1usize, 0usize] {
                for dir in 0..4usize {
                    if let Some((s2, _)) = self.edge(s, slot, dir) {
                        if dgoal[s2] == want {
                            chosen = Some((slot as u8, dir as u8, s2));
                            break 'outer;
                        }
                    }
                }
            }
            let (slot, dir, s2) = chosen.expect("an optimal edge must exist below d_goal > 0");
            out.push((slot, dir));
            s = s2;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 4. Optimal-DAG classifier (SPEC §3)
// ---------------------------------------------------------------------------

/// Tier / override caps (SPEC §3 condition 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Caps {
    pub helper_max: u8,
    pub pre_max: u8,
    pub post_min: u8,
    pub post_max: u8,
    pub dmin: u8,
    pub dmax: u8,
}

pub const TIER_SIMPLE: Caps = Caps {
    helper_max: 1,
    pre_max: 0,
    post_min: 1,
    post_max: 1,
    dmin: 3,
    dmax: 3,
};
pub const TIER_MULTI: Caps = Caps {
    helper_max: 3,
    pre_max: 2,
    post_min: 1,
    post_max: 2,
    dmin: 4,
    dmax: 8,
};

impl Caps {
    /// Candidate `d*` window actually worth enumerating: `d* = h + pre + 1 +
    /// post` bounds the reachable lengths from both sides.
    ///
    /// Both sums are computed in `u16` and saturated: a `u8` addition here
    /// wrapped silently in release builds and turned an impossible cap set
    /// into an EMPTY window (empty dataset, exit 0). `GenConfig::caps`
    /// additionally rejects cap sets whose sum is not representable and cap
    /// sets whose window is empty (SPEC §7).
    pub fn d_window(&self) -> (u8, u8) {
        let lo = self.dmin.max(self.post_min.saturating_add(1));
        let hi_cap = (self.helper_max as u16 + self.pre_max as u16 + 1 + self.post_max as u16)
            .min(u8::MAX as u16) as u8;
        let hi = self.dmax.min(hi_cap);
        (lo, hi)
    }
    /// `helper_max + pre_max + 1 + post_max` in `u16` (no wrap-around).
    pub fn d_star_ceiling(&self) -> u16 {
        self.helper_max as u16 + self.pre_max as u16 + 1 + self.post_max as u16
    }
    pub fn accepts(&self, a: &Analysis) -> bool {
        a.helper_slides <= self.helper_max
            && a.mover_pre <= self.pre_max
            && a.mover_post >= self.post_min
            && a.mover_post <= self.post_max
            && a.d_star >= self.dmin
            && a.d_star <= self.dmax
    }
    /// Loosest of several cap sets — used as the early-prune bound when one
    /// structural pass must serve several tiers (`--exhaustive`).
    pub fn loosest(sets: &[Caps]) -> Caps {
        let mut c = sets[0];
        for s in &sets[1..] {
            c.helper_max = c.helper_max.max(s.helper_max);
            c.pre_max = c.pre_max.max(s.pre_max);
            c.post_min = c.post_min.min(s.post_min);
            c.post_max = c.post_max.max(s.post_max);
            c.dmin = c.dmin.min(s.dmin);
            c.dmax = c.dmax.max(s.dmax);
        }
        c
    }
}

/// Why a candidate was rejected. Reported in detection order (see
/// [`analyze`]); an accepted instance trips none of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    /// `d_goal` is [`UNREACHABLE`] or outside the caps' `d` window.
    OutOfRange,
    /// SPEC §3 condition 2: an `H_robot` edge exists in the optimal DAG.
    HelperBounce,
    /// SPEC §3 condition 1, first half: some node has `dep_min != dep_max`.
    DepAmbiguous,
    /// SPEC §3 condition 1, second half: a goal node's `dep` is not 1
    /// (helper-free optima land here with `dep == 0`).
    DepNotOne,
    /// SPEC §3 condition 3: more than one distinct `(B, S)`.
    MultipleBottlenecks,
    /// SPEC §3 condition 4: `S == p2`, the helper never moves.
    SupportIsHelperStart,
    /// SPEC §3 condition 5: `B == T`.
    BottleneckIsTarget,
    /// SPEC §3 condition 6: `hafter_max > 0`.
    HelperAfterDep,
    /// SPEC §3 condition 7: leg counts differ between optimal paths.
    LegCountsVary,
    /// SPEC §3 condition 8: a tier cap is exceeded.
    CapsExceeded,
}

/// The structural verdict of an accepted candidate (conditions 1–7 hold).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Analysis {
    pub d_star: u8,
    pub helper_slides: u8,
    pub mover_pre: u8,
    pub mover_post: u8,
    /// Bottleneck cell id.
    pub bottleneck: usize,
    /// Support cell id (`B + step(dep_dir)`).
    pub support: usize,
    pub dep_dir: u8,
    pub n_optimal_paths: u64,
}

/// Reusable per-thread work arrays for [`analyze`].
pub struct Scratch {
    stamp: Vec<u32>,
    nidx: Vec<u32>,
    generation: u32,
    nodes: Vec<u32>,
    dep_min: Vec<u8>,
    dep_max: Vec<u8>,
    h_min: Vec<u8>,
    h_max: Vec<u8>,
    pre_min: Vec<u8>,
    pre_max: Vec<u8>,
    post_min: Vec<u8>,
    post_max: Vec<u8>,
    haf_max: Vec<u8>,
    npaths: Vec<u64>,
}

impl Scratch {
    pub fn new(nstates: usize) -> Scratch {
        Scratch {
            stamp: vec![0; nstates],
            nidx: vec![0; nstates],
            generation: 0,
            nodes: Vec::new(),
            dep_min: Vec::new(),
            dep_max: Vec::new(),
            h_min: Vec::new(),
            h_max: Vec::new(),
            pre_min: Vec::new(),
            pre_max: Vec::new(),
            post_min: Vec::new(),
            post_max: Vec::new(),
            haf_max: Vec::new(),
            npaths: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.generation += 1;
        if self.generation == 0 {
            // wrapped: clear stamps once so stale entries cannot alias
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.generation = 1;
        }
        self.nodes.clear();
        self.dep_min.clear();
        self.dep_max.clear();
        self.h_min.clear();
        self.h_max.clear();
        self.pre_min.clear();
        self.pre_max.clear();
        self.post_min.clear();
        self.post_max.clear();
        self.haf_max.clear();
        self.npaths.clear();
    }

    #[inline]
    fn node_of(&mut self, s: usize) -> usize {
        if self.stamp[s] == self.generation {
            return self.nidx[s] as usize;
        }
        let i = self.nodes.len();
        self.stamp[s] = self.generation;
        self.nidx[s] = i as u32;
        self.nodes.push(s as u32);
        self.dep_min.push(u8::MAX);
        self.dep_max.push(0);
        self.h_min.push(u8::MAX);
        self.h_max.push(0);
        self.pre_min.push(u8::MAX);
        self.pre_max.push(0);
        self.post_min.push(u8::MAX);
        self.post_max.push(0);
        self.haf_max.push(0);
        self.npaths.push(0);
        i
    }
}

#[inline]
fn step(dir: usize) -> (i32, i32) {
    match dir {
        0 => (0, -1),
        1 => (0, 1),
        2 => (-1, 0),
        _ => (1, 0),
    }
}

/// SPEC §3: build the optimal DAG of `(p1, p2)` for target `T`, classify every
/// edge, run the min/max DP and apply conditions 1–7. `prune` supplies the
/// caps used for early bail-out only; condition 8 is [`Caps::accepts`].
///
/// Pruning safety: every early bail is monotone — `dep` only grows along a
/// path, and a node whose `h_min`/`pre_min`/`post_min` already exceeds the
/// loosest cap can only sit on paths that break condition 7 or condition 8.
pub fn analyze(
    t: &Tables,
    dgoal: &[u8],
    target: usize,
    p1: usize,
    p2: usize,
    prune: &Caps,
    sc: &mut Scratch,
) -> std::result::Result<Analysis, Reject> {
    let ncells = t.ncells;
    let s0 = p1 * ncells + p2;
    let d_star = dgoal[s0];
    let (dlo, dhi) = prune.d_window();
    if d_star == UNREACHABLE || d_star < dlo || d_star > dhi {
        return Err(Reject::OutOfRange);
    }

    sc.reset();
    let root = sc.node_of(s0);
    sc.dep_min[root] = 0;
    sc.dep_max[root] = 0;
    sc.h_min[root] = 0;
    sc.h_max[root] = 0;
    sc.pre_min[root] = 0;
    sc.pre_max[root] = 0;
    sc.post_min[root] = 0;
    sc.post_max[root] = 0;
    sc.npaths[root] = 1;

    let mut bs: Option<(usize, usize, u8)> = None; // (B, S, dep_dir)
    let mut layer_start = 0usize;
    for layer in 0..d_star as usize {
        let layer_end = sc.nodes.len();
        // condition 1 (first half) must hold before `dep` can label an edge
        for i in layer_start..layer_end {
            if sc.dep_min[i] != sc.dep_max[i] {
                return Err(Reject::DepAmbiguous);
            }
            if sc.dep_max[i] > 1 {
                return Err(Reject::DepNotOne);
            }
            if sc.haf_max[i] > 0 {
                return Err(Reject::HelperAfterDep);
            }
            if sc.h_min[i] > prune.helper_max
                || sc.pre_min[i] > prune.pre_max
                || sc.post_min[i] > prune.post_max
            {
                return Err(Reject::CapsExceeded);
            }
        }
        let want = d_star - layer as u8 - 1;
        for i in layer_start..layer_end {
            let s = sc.nodes[i] as usize;
            let dep = sc.dep_min[i];
            let (h0, h1) = (sc.h_min[i], sc.h_max[i]);
            let (pr0, pr1) = (sc.pre_min[i], sc.pre_max[i]);
            let (po0, po1) = (sc.post_min[i], sc.post_max[i]);
            let hf = sc.haf_max[i];
            let np = sc.npaths[i];
            for slot in 0..2usize {
                for dir in 0..4usize {
                    let (s2, robot) = match t.edge(s, slot, dir) {
                        Some(e) => e,
                        None => continue,
                    };
                    if dgoal[s2] != want {
                        continue;
                    }
                    // classify (SPEC §3 table)
                    let (mut ddep, mut dh, mut dpre, mut dpost, mut dhaf) = (0u8, 0u8, 0u8, 0u8, 0u8);
                    if slot == 1 {
                        if robot {
                            return Err(Reject::HelperBounce); // condition 2
                        }
                        dh = 1;
                        if dep >= 1 {
                            dhaf = 1;
                        }
                    } else if robot {
                        ddep = 1;
                        let b = s2 / ncells; // mover's stop cell = bottleneck B
                        let (dx, dy) = step(dir);
                        let nn = t.n as usize;
                        let bx = (b % nn) as i32 + dx;
                        let by = (b / nn) as i32 + dy;
                        let supp = by as usize * nn + bx as usize; // S = B + step(dir)
                        debug_assert_eq!(supp, s2 % ncells, "support must be the helper's cell");
                        match bs {
                            None => bs = Some((b, supp, dir as u8)),
                            Some((ob, os, _)) => {
                                if ob != b || os != supp {
                                    return Err(Reject::MultipleBottlenecks); // condition 3
                                }
                            }
                        }
                    } else if dep == 0 {
                        dpre = 1;
                    } else {
                        dpost = 1;
                    }

                    let j = sc.node_of(s2);
                    sc.dep_min[j] = sc.dep_min[j].min(dep + ddep);
                    sc.dep_max[j] = sc.dep_max[j].max(dep + ddep);
                    sc.h_min[j] = sc.h_min[j].min(h0 + dh);
                    sc.h_max[j] = sc.h_max[j].max(h1 + dh);
                    sc.pre_min[j] = sc.pre_min[j].min(pr0 + dpre);
                    sc.pre_max[j] = sc.pre_max[j].max(pr1 + dpre);
                    sc.post_min[j] = sc.post_min[j].min(po0 + dpost);
                    sc.post_max[j] = sc.post_max[j].max(po1 + dpost);
                    sc.haf_max[j] = sc.haf_max[j].max(hf + dhaf);
                    sc.npaths[j] = sc.npaths[j].saturating_add(np);
                }
            }
        }
        layer_start = layer_end;
    }

    // goal layer
    let goal_lo = layer_start;
    let goal_hi = sc.nodes.len();
    debug_assert!(goal_hi > goal_lo);
    let mut h_lo = u8::MAX;
    let mut h_hi = 0u8;
    let mut pre_lo = u8::MAX;
    let mut pre_hi = 0u8;
    let mut post_lo = u8::MAX;
    let mut post_hi = 0u8;
    let mut n_paths = 0u64;
    for i in goal_lo..goal_hi {
        debug_assert_eq!(dgoal[sc.nodes[i] as usize], 0);
        if sc.dep_min[i] != sc.dep_max[i] {
            return Err(Reject::DepAmbiguous); // condition 1
        }
        if sc.dep_min[i] != 1 {
            return Err(Reject::DepNotOne); // condition 1
        }
        if sc.haf_max[i] > 0 {
            return Err(Reject::HelperAfterDep); // condition 6
        }
        h_lo = h_lo.min(sc.h_min[i]);
        h_hi = h_hi.max(sc.h_max[i]);
        pre_lo = pre_lo.min(sc.pre_min[i]);
        pre_hi = pre_hi.max(sc.pre_max[i]);
        post_lo = post_lo.min(sc.post_min[i]);
        post_hi = post_hi.max(sc.post_max[i]);
        n_paths = n_paths.saturating_add(sc.npaths[i]);
    }

    let (b, supp, dep_dir) = match bs {
        Some(v) => v,
        None => return Err(Reject::DepNotOne), // no M_dep edge at all
    };
    if supp == p2 {
        return Err(Reject::SupportIsHelperStart); // condition 4
    }
    if b == target {
        return Err(Reject::BottleneckIsTarget); // condition 5
    }
    if h_lo != h_hi || pre_lo != pre_hi || post_lo != post_hi {
        return Err(Reject::LegCountsVary); // condition 7
    }
    debug_assert_eq!(d_star, h_lo + pre_lo + 1 + post_lo);
    Ok(Analysis {
        d_star,
        helper_slides: h_lo,
        mover_pre: pre_lo,
        mover_post: post_lo,
        bottleneck: b,
        support: supp,
        dep_dir,
        n_optimal_paths: n_paths,
    })
}

/// [`analyze`] plus SPEC §3 condition 8 against `caps`.
pub fn classify(
    t: &Tables,
    dgoal: &[u8],
    target: usize,
    p1: usize,
    p2: usize,
    caps: &Caps,
    sc: &mut Scratch,
) -> std::result::Result<Analysis, Reject> {
    let a = analyze(t, dgoal, target, p1, p2, caps, sc)?;
    if caps.accepts(&a) {
        Ok(a)
    } else {
        Err(Reject::CapsExceeded)
    }
}

// ---------------------------------------------------------------------------
// 4b. Clarity statistics (SPEC §3b, v1.1)
// ---------------------------------------------------------------------------

/// SPEC §3b: the two per-instance "how clear is the subgoal" integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clarity {
    /// Distinct dependent pairs `(B', S') != (B, S)` reachable on a joint
    /// path of cost `<= d* + 1`.
    pub alt_subgoals_dplus1: u32,
    /// Helper-blind two-slide subgoal candidates; `None` (JSON null) unless
    /// the effective `pre_max == 0`.
    pub blind_candidates: Option<u32>,
}

/// Reusable arrays for [`alt_subgoals_dplus1`] (a stamped, depth-bounded
/// forward BFS over joint states — same trick as [`Scratch`]).
pub struct ClarityScratch {
    stamp: Vec<u32>,
    dist: Vec<u8>,
    generation: u32,
    queue: VecDeque<u32>,
    seen_order: Vec<u32>,
    pairs: Vec<(u16, u16)>,
}

impl ClarityScratch {
    pub fn new(nstates: usize) -> ClarityScratch {
        ClarityScratch {
            stamp: vec![0; nstates],
            dist: vec![0; nstates],
            generation: 0,
            queue: VecDeque::new(),
            seen_order: Vec::new(),
            pairs: Vec::new(),
        }
    }
    fn reset(&mut self) {
        self.generation += 1;
        if self.generation == 0 {
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.generation = 1;
        }
        self.queue.clear();
        self.seen_order.clear();
        self.pairs.clear();
    }
}

/// SPEC §3b: the number of distinct dependent pairs `(B', S') != (B, S)`
/// carried by an `M_dep` edge `u -> v` with `u` not a goal state and
/// `d_start(u) + 1 + d_goal(v) <= d* + 1` — i.e. an alternative subgoal that
/// is at most one move worse than the accepted one. `d_start` comes from a
/// forward BFS from `s0` bounded at `d* + 1`; `dgoal` is the reverse BFS the
/// caller already has.
pub fn alt_subgoals_dplus1(
    t: &Tables,
    dgoal: &[u8],
    target: usize,
    p1: usize,
    p2: usize,
    a: &Analysis,
    cs: &mut ClarityScratch,
) -> u32 {
    let ncells = t.ncells();
    let budget = a.d_star as u32 + 1;
    cs.reset();
    let s0 = p1 * ncells + p2;
    cs.stamp[s0] = cs.generation;
    cs.dist[s0] = 0;
    cs.queue.push_back(s0 as u32);
    cs.seen_order.push(s0 as u32);
    while let Some(u) = cs.queue.pop_front() {
        let du = cs.dist[u as usize] as u32;
        if du >= budget {
            continue; // nothing deeper can carry a qualifying edge
        }
        for slot in 0..2usize {
            for dir in 0..4usize {
                if let Some((v, _)) = t.edge(u as usize, slot, dir) {
                    if cs.stamp[v] != cs.generation {
                        cs.stamp[v] = cs.generation;
                        cs.dist[v] = (du + 1) as u8;
                        cs.queue.push_back(v as u32);
                        cs.seen_order.push(v as u32);
                    }
                }
            }
        }
    }
    for i in 0..cs.seen_order.len() {
        let u = cs.seen_order[i] as usize;
        let du = cs.dist[u] as u32;
        if du + 1 > budget {
            continue;
        }
        if u / ncells == target {
            continue; // SPEC §3b: `u` must not be a goal state
        }
        for dir in 0..4usize {
            let (v, robot) = match t.edge(u, 0, dir) {
                Some(e) => e,
                None => continue,
            };
            if !robot {
                continue; // only M_dep edges carry a (B, S)
            }
            let dv = dgoal[v];
            if dv == UNREACHABLE || du + 1 + dv as u32 > budget {
                continue;
            }
            let (b, s) = (v / ncells, v % ncells);
            if b == a.bottleneck && s == a.support {
                continue; // the accepted pair itself
            }
            cs.pairs.push((b as u16, s as u16));
        }
    }
    cs.pairs.sort_unstable();
    cs.pairs.dedup();
    cs.pairs.len() as u32
}

/// SPEC §3b: the subgoals a HELPER-BLIND solver would consider — distinct
/// `(B', S')` with `B' != T`, `S'` not in `{p1, T}`, such that the mover
/// alone with a static blocker on `S'` solves the instance in exactly two
/// slides: `p1 -> B'` causally stopped by the blocker (the walls-only slide
/// would go further, and `S' = B' + step(dir)`), then a WALL slide
/// `B' -> T` (the blocker is still on `S'` but must not be what stops it).
/// Depends only on the board, `p1` and `T` — never on the helper's start,
/// which is exactly the point of the statistic.
pub fn blind_candidates(t: &Tables, target: usize, p1: usize) -> u32 {
    let ncells = t.ncells();
    let mut out: Vec<(u16, u16)> = Vec::new();
    for sp in 0..ncells {
        if sp == p1 || sp == target {
            continue;
        }
        for d1 in 0..4usize {
            let (b, robot) = t.slide_blocked(p1, d1, sp);
            if !robot || b == p1 || b == target {
                continue; // no-op slide, wall stop, or B' == T
            }
            for d2 in 0..4usize {
                if t.slide_blocked(b, d2, sp) == (target, false) {
                    out.push((b as u16, sp as u16));
                    break;
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out.len() as u32
}

/// Both SPEC §3b statistics for one accepted candidate. `blind` is computed
/// only when the effective caps have `pre_max == 0` (else JSON null).
pub fn clarity(
    t: &Tables,
    dgoal: &[u8],
    target: usize,
    p1: usize,
    p2: usize,
    a: &Analysis,
    blind_applicable: bool,
    cs: &mut ClarityScratch,
) -> Clarity {
    Clarity {
        alt_subgoals_dplus1: alt_subgoals_dplus1(t, dgoal, target, p1, p2, a, cs),
        blind_candidates: blind_applicable.then(|| blind_candidates(t, target, p1)),
    }
}

// ---------------------------------------------------------------------------
// 5. Records, sampling and output (SPEC §5, §6)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct BoardRecord<'a> {
    env_id: u64,
    n: u16,
    grid_data: &'a [String],
    split: &'a str,
}

#[derive(Serialize)]
struct InstanceRecord<'a> {
    env_id: u64,
    robots: [[u16; 2]; 2],
    target: [u16; 2],
    d_star: u8,
    bottleneck: [u16; 2],
    support: [u16; 2],
    dep_dir: u8,
    helper_slides: u8,
    mover_pre: u8,
    mover_post: u8,
    n_optimal_paths: u64,
    moves: Vec<[u8; 2]>,
    cot: [u16; 6],
    /// SPEC §3b (v1.1).
    alt_subgoals_dplus1: u32,
    /// SPEC §3b (v1.1); `null` unless the effective `pre_max == 0`.
    blind_candidates: Option<u32>,
    split: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Simple,
    Multi,
}

impl Tier {
    pub fn caps(self) -> Caps {
        match self {
            Tier::Simple => TIER_SIMPLE,
            Tier::Multi => TIER_MULTI,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Tier::Simple => "simple",
            Tier::Multi => "multi",
        }
    }
}

/// One `name=lo-hi` env_id range of `--split`.
#[derive(Clone, Debug, Serialize)]
pub struct SplitRange {
    pub name: String,
    pub start: u64,
    pub end: u64,
}

/// Parse `--split train=0-17999,val=18000-18999,test=19000-19999` (SPEC §6).
/// Ranges are inclusive and must not overlap.
pub fn parse_split(spec: &str) -> Result<Vec<SplitRange>> {
    let mut out: Vec<SplitRange> = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (name, range) = part
            .split_once('=')
            .with_context(|| format!("--split part {part:?}: expected name=lo-hi"))?;
        let (lo, hi) = range
            .split_once('-')
            .with_context(|| format!("--split part {part:?}: expected name=lo-hi"))?;
        let start: u64 = lo
            .trim()
            .parse()
            .with_context(|| format!("--split part {part:?}: bad range start"))?;
        let end: u64 = hi
            .trim()
            .parse()
            .with_context(|| format!("--split part {part:?}: bad range end"))?;
        if end < start {
            bail!("--split part {part:?}: end < start");
        }
        if name.trim().is_empty() {
            bail!("--split part {part:?}: empty split name");
        }
        for o in &out {
            if start <= o.end && o.start <= end {
                bail!(
                    "--split ranges {}={}-{} and {}={}-{} overlap",
                    o.name,
                    o.start,
                    o.end,
                    name.trim(),
                    start,
                    end
                );
            }
        }
        out.push(SplitRange {
            name: name.trim().to_string(),
            start,
            end,
        });
    }
    if out.is_empty() {
        bail!("--split selected no boards");
    }
    Ok(out)
}

/// Everything the CLI passes down; echoed verbatim into `manifest.json`.
#[derive(Clone, Debug, Serialize)]
pub struct GenConfig {
    pub out_dir: PathBuf,
    pub seed: u64,
    pub n: u16,
    pub walls: usize,
    pub split: String,
    pub per_board: usize,
    pub tier: String,
    pub helper_max: Option<u8>,
    pub pre_max: Option<u8>,
    pub post_min: Option<u8>,
    pub post_max: Option<u8>,
    pub dmin: Option<u8>,
    pub dmax: Option<u8>,
    /// SPEC §3b: reject instances with more than `K` alternative subgoals at
    /// `d* + 1` (`None` = no filter).
    pub max_alt_subgoals: Option<u32>,
    /// SPEC §3b: require at least `K` helper-blind candidates. `1` (the
    /// default) is NO filter; `> 1` errors on tiers with `pre_max > 0`.
    pub min_blind_candidates: u32,
    /// SPEC §5: disable the global `(robots, target, cot)` de-duplication.
    pub no_dedup_marks: bool,
    pub exhaustive: bool,
    pub threads: usize,
    pub quiet: bool,
}

impl GenConfig {
    pub fn tier_enum(&self) -> Result<Tier> {
        match self.tier.as_str() {
            "simple" => Ok(Tier::Simple),
            "multi" => Ok(Tier::Multi),
            other => bail!("--tier {other:?}: expected 'simple' or 'multi'"),
        }
    }
    /// Tier preset with the explicit overrides applied (SPEC §7).
    pub fn caps(&self) -> Result<Caps> {
        let mut c = self.tier_enum()?.caps();
        if let Some(v) = self.helper_max {
            c.helper_max = v;
        }
        if let Some(v) = self.pre_max {
            c.pre_max = v;
        }
        if let Some(v) = self.post_min {
            c.post_min = v;
        }
        if let Some(v) = self.post_max {
            c.post_max = v;
        }
        if let Some(v) = self.dmin {
            c.dmin = v;
        }
        if let Some(v) = self.dmax {
            c.dmax = v;
        }
        if c.dmax < c.dmin {
            bail!("--dmax < --dmin");
        }
        if c.post_max < c.post_min {
            bail!("--post-max < --post-min");
        }
        // SPEC §7: impossible caps must exit nonzero, never emit an empty
        // dataset. `d* = h + pre + 1 + post` must be representable by the u8
        // distance table, and the resulting d window must be non-empty.
        let ceiling = c.d_star_ceiling();
        if ceiling > MAX_DIST as u16 {
            bail!(
                "caps helper_max + pre_max + 1 + post_max = {} exceed the largest \
                 representable d* ({MAX_DIST}); lower --helper-max / --pre-max / --post-max",
                ceiling
            );
        }
        let (lo, hi) = c.d_window();
        if lo > hi {
            bail!(
                "impossible caps: the d* window is empty (lo {lo} > hi {hi}) for \
                 helper_max {} pre_max {} post {}..{} dmin {} dmax {}",
                c.helper_max,
                c.pre_max,
                c.post_min,
                c.post_max,
                c.dmin,
                c.dmax
            );
        }
        Ok(c)
    }
}

#[derive(Serialize)]
struct SplitStat {
    name: String,
    start: u64,
    end: u64,
    boards: u64,
    instances: u64,
}

#[derive(Serialize)]
struct Manifest {
    subcommand: &'static str,
    spec: &'static str,
    args: GenConfig,
    caps: Caps,
    engine_git_commit: String,
    splits: Vec<SplitStat>,
    boards_total: u64,
    instances_total: u64,
    candidates_scanned: u64,
    candidates_accepted: u64,
    /// `--exhaustive` only: acceptance counts under the two built-in tiers.
    exhaustive_accepted_simple: Option<u64>,
    exhaustive_accepted_multi: Option<u64>,
    /// `instances_per_board[k]` = number of boards that yielded exactly `k`
    /// instances (SPEC §5: boards may yield fewer than `--per-board`).
    instances_per_board: Vec<u64>,
    boards_below_per_board: u64,
    /// SPEC §5: pool entries skipped by the global de-duplication pass
    /// because an identical `(robots, target, cot)` key was already kept.
    dedup_dropped: u64,
    wall_clock_s: f64,
    threads: usize,
}

/// SPEC §5 de-duplication key: `(robots, target, cot)` — cell ids, so it is
/// board-independent by construction.
type InstKey = (u16, u16, u16, [u16; 6]);

/// One accepted, fully rendered instance in the board's pool. The global
/// pass of SPEC §5 decides which pool entries survive.
struct PoolEntry {
    /// target cell id — the output order key within a board (SPEC §6).
    target: usize,
    key: InstKey,
    line: String,
}

struct BoardOut {
    board_line: String,
    /// Up to `4 * per_board` accepted instances (one per distinct target) in
    /// target-visit order; `per_board` of them when `--no-dedup-marks`.
    pool: Vec<PoolEntry>,
    split_idx: usize,
    scanned: u64,
    accepted: u64,
    accepted_simple: u64,
    accepted_multi: u64,
}

/// Generate one board and its sampled instances (SPEC §2, §5).
fn run_board(
    env_id: u64,
    split_name: &str,
    split_idx: usize,
    cfg: &GenConfig,
    caps: &Caps,
    exhaustive: bool,
) -> Result<BoardOut> {
    let n = cfg.n;
    let nu = n as usize;
    let ncells = nu * nu;
    let mut rng = Rng::seeded(cfg.seed, env_id);
    let grid_data = gen_walls(n, cfg.walls, &mut rng);
    let walls = Walls::from_grid_data(&grid_data, n);
    let tables = Tables::new(&walls);
    let mut sc = Scratch::new(tables.nstates());
    let mut cs = ClarityScratch::new(tables.nstates());

    // SPEC §3b: `blind_candidates` exists only for pre_max == 0 tiers; the
    // two filters are applied at acceptance time (before pooling), so they
    // must be evaluated for every accepted candidate when active. With the
    // defaults (no --max-alt-subgoals, --min-blind-candidates 1 = no filter)
    // the statistics are computed only for the instance actually kept.
    let blind_applicable = caps.pre_max == 0;
    let filter_at_acceptance =
        cfg.max_alt_subgoals.is_some() || cfg.min_blind_candidates > 1;

    // SPEC §5: collect a pool of up to 4 * per_board accepted instances and
    // let the global pass pick; with de-duplication off the pool is exactly
    // the pre-v1.1 selection (same targets, same picks, same bytes).
    let pool_cap = if cfg.no_dedup_marks {
        cfg.per_board
    } else {
        cfg.per_board.saturating_mul(4)
    };

    // Prune caps: with --exhaustive one structural pass must also serve the
    // two built-in tiers, so the bail-out bound is the loosest of the three.
    let prune = if exhaustive {
        Caps::loosest(&[*caps, TIER_SIMPLE, TIER_MULTI])
    } else {
        *caps
    };
    let (dlo, dhi) = prune.d_window();

    // seeded random target order (SPEC §5)
    let mut order: Vec<usize> = (0..ncells).collect();
    for i in (1..ncells).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }

    let mut scanned = 0u64;
    let mut accepted = 0u64;
    let mut accepted_simple = 0u64;
    let mut accepted_multi = 0u64;
    // (T, p1, p2, analysis, clarity, canonical moves)
    let mut kept: Vec<(usize, usize, usize, Analysis, Clarity, Vec<[u8; 2]>)> = Vec::new();

    for &target in &order {
        if !exhaustive && kept.len() >= pool_cap {
            break;
        }
        let dgoal = tables.goal_dist(target);
        let mut hits: Vec<(usize, usize, Analysis, Option<Clarity>)> = Vec::new();
        for p1 in 0..ncells {
            if p1 == target {
                continue;
            }
            let base = p1 * ncells;
            for p2 in 0..ncells {
                if p2 == p1 || p2 == target {
                    continue;
                }
                let d = dgoal[base + p2];
                if d == UNREACHABLE || d < dlo || d > dhi {
                    continue;
                }
                scanned += 1;
                let a = match analyze(&tables, &dgoal, target, p1, p2, &prune, &mut sc) {
                    Ok(a) => a,
                    Err(_) => continue,
                };
                if exhaustive {
                    if TIER_SIMPLE.accepts(&a) {
                        accepted_simple += 1;
                    }
                    if TIER_MULTI.accepts(&a) {
                        accepted_multi += 1;
                    }
                }
                if caps.accepts(&a) {
                    // SPEC §3b filters are acceptance criteria: applied here,
                    // before the per-target pick and before pooling.
                    let clar = if filter_at_acceptance {
                        let c = clarity(
                            &tables, &dgoal, target, p1, p2, &a, blind_applicable, &mut cs,
                        );
                        if let Some(k) = cfg.max_alt_subgoals {
                            if c.alt_subgoals_dplus1 > k {
                                continue;
                            }
                        }
                        if cfg.min_blind_candidates > 1
                            && c.blind_candidates.unwrap_or(0) < cfg.min_blind_candidates
                        {
                            continue;
                        }
                        Some(c)
                    } else {
                        None
                    };
                    accepted += 1;
                    hits.push((p1, p2, a, clar));
                }
            }
        }
        // SPEC §5: one uniformly chosen accepted start per target, and only
        // while the board still needs instances (so --exhaustive draws the
        // same picks in the same order as a plain run).
        if !hits.is_empty() && kept.len() < pool_cap {
            let pick = rng.below(hits.len());
            let (p1, p2, a, clar) = hits[pick].clone();
            // `dgoal` is still live here: the canonical sequence and the
            // clarity statistics are computed once, at acceptance time, so
            // the output loop never repeats the reverse BFS.
            let clar = clar.unwrap_or_else(|| {
                clarity(&tables, &dgoal, target, p1, p2, &a, blind_applicable, &mut cs)
            });
            let moves: Vec<[u8; 2]> = tables
                .canonical_moves(&dgoal, p1 * ncells + p2)
                .into_iter()
                .map(|(s, d)| [s, d])
                .collect();
            kept.push((target, p1, p2, a, clar, moves));
        }
    }

    let board_line = serde_json::to_string(&BoardRecord {
        env_id,
        n,
        grid_data: &grid_data,
        split: split_name,
    })?;

    let xy = |c: usize| -> [u16; 2] { [(c % nu) as u16, (c / nu) as u16] };
    let mut pool = Vec::with_capacity(kept.len());
    for (target, p1, p2, a, clar, moves) in kept.into_iter() {
        let cot = [
            p1 as u16,
            target as u16,
            p2 as u16,
            a.support as u16,
            p1 as u16,
            a.bottleneck as u16,
        ];
        let rec = InstanceRecord {
            env_id,
            robots: [xy(p1), xy(p2)],
            target: xy(target),
            d_star: a.d_star,
            bottleneck: xy(a.bottleneck),
            support: xy(a.support),
            dep_dir: a.dep_dir,
            helper_slides: a.helper_slides,
            mover_pre: a.mover_pre,
            mover_post: a.mover_post,
            n_optimal_paths: a.n_optimal_paths,
            moves,
            // SPEC §3: [p1, T, p2, S, p1, B]
            cot,
            alt_subgoals_dplus1: clar.alt_subgoals_dplus1,
            blind_candidates: clar.blind_candidates,
            split: split_name,
        };
        pool.push(PoolEntry {
            target,
            key: (p1 as u16, p2 as u16, target as u16, cot),
            line: serde_json::to_string(&rec)?,
        });
    }

    Ok(BoardOut {
        board_line,
        pool,
        split_idx,
        scanned,
        accepted,
        accepted_simple,
        accepted_multi,
    })
}

fn git_commit() -> String {
    let try_dir = |dir: &str| -> Option<String> {
        let out = std::process::Command::new("git")
            .args(["-C", dir, "rev-parse", "HEAD"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8(out.stdout).ok()?.trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    };
    let dirty = |dir: &str| -> bool {
        std::process::Command::new("git")
            .args(["-C", dir, "status", "--porcelain"])
            .output()
            .map(|o| o.status.success() && !o.stdout.is_empty())
            .unwrap_or(false)
    };
    // Provenance of the BUILT tree: the crate's own source directory first,
    // the working directory only as a fallback (SPEC §6).
    for dir in [env!("CARGO_MANIFEST_DIR"), "."] {
        if let Some(head) = try_dir(dir) {
            return if dirty(dir) {
                format!("{head}-dirty")
            } else {
                head
            };
        }
    }
    "unknown".to_string()
}

fn write_atomic(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let tmp = dir.join(format!("{name}.tmp"));
    {
        let f = std::fs::File::create(&tmp)
            .with_context(|| format!("creating {}", tmp.display()))?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        w.write_all(bytes)?;
        w.flush()?;
    }
    std::fs::rename(&tmp, dir.join(name))
        .with_context(|| format!("renaming {} -> {}", tmp.display(), name))?;
    Ok(())
}

/// SPEC §5–§7 driver: generate every board selected by `--split`, sample
/// instances, write `boards.jsonl` / `instances.jsonl` / `manifest.json`.
pub fn generate(cfg: &GenConfig) -> Result<()> {
    if cfg.n < 2 || (cfg.n as usize) * (cfg.n as usize) > 256 {
        bail!(
            "--n {}: delpi-simple needs n >= 2 and packs joint states into u16, \
             so n*n must be <= 256 (2 <= n <= 16)",
            cfg.n
        );
    }
    // SPEC §7: gen_walls rejection-samples distinct interior segments, so a
    // --walls above the placeable cap could never terminate.
    let seg_cap = placeable_interior_segments(cfg.n);
    if cfg.walls > seg_cap {
        bail!(
            "--walls {} exceeds the {} placeable interior segments of an n={} board",
            cfg.walls,
            seg_cap,
            cfg.n
        );
    }
    if cfg.per_board == 0 {
        bail!("--per-board must be >= 1");
    }
    let caps = cfg.caps()?;
    // SPEC §3b: the helper-blind statistic is defined only for pre_max == 0.
    if cfg.min_blind_candidates > 1 && caps.pre_max > 0 {
        bail!(
            "--min-blind-candidates {} needs a tier with pre_max == 0, but the \
             effective caps have pre_max = {} (SPEC §3b)",
            cfg.min_blind_candidates,
            caps.pre_max
        );
    }
    let ranges = parse_split(&cfg.split)?;
    let mut jobs: Vec<(u64, usize)> = Vec::new(); // (env_id, split_idx)
    for (i, r) in ranges.iter().enumerate() {
        for env_id in r.start..=r.end {
            jobs.push((env_id, i));
        }
    }
    jobs.sort_by_key(|j| j.0);
    std::fs::create_dir_all(&cfg.out_dir)
        .with_context(|| format!("creating --out-dir {}", cfg.out_dir.display()))?;

    let t0 = Instant::now();
    let done = AtomicUsize::new(0);
    let last = AtomicU64::new(0);
    let total = jobs.len();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.threads.max(1))
        .build()
        .context("building rayon pool")?;

    let results: Vec<Result<BoardOut>> = pool.install(|| {
        jobs.par_iter()
            .map(|&(env_id, si)| {
                let r = run_board(
                    env_id,
                    &ranges[si].name,
                    si,
                    cfg,
                    &caps,
                    cfg.exhaustive,
                );
                let k = done.fetch_add(1, Ordering::Relaxed) + 1;
                if !cfg.quiet {
                    let ms = t0.elapsed().as_millis() as u64;
                    let prev = last.load(Ordering::Relaxed);
                    if ms >= prev + 5000
                        && last
                            .compare_exchange(prev, ms, Ordering::Relaxed, Ordering::Relaxed)
                            .is_ok()
                    {
                        eprintln!(
                            "[delpi-simple] {k}/{total} boards, {:.1}s elapsed",
                            ms as f64 / 1000.0
                        );
                    }
                }
                r
            })
            .collect()
    });

    let mut boards_buf: Vec<u8> = Vec::new();
    let mut inst_buf: Vec<u8> = Vec::new();
    let mut stats: Vec<SplitStat> = ranges
        .iter()
        .map(|r| SplitStat {
            name: r.name.clone(),
            start: r.start,
            end: r.end,
            boards: 0,
            instances: 0,
        })
        .collect();
    let mut hist = vec![0u64; cfg.per_board + 1];
    let (mut scanned, mut acc, mut acc_s, mut acc_m) = (0u64, 0u64, 0u64, 0u64);
    // SPEC §5: one sequential, env_id-ordered de-duplication pass over the
    // per-board pools. Sequential on the main thread => --threads cannot
    // change which instances survive (only lookups, never iteration, touch
    // the hash set, so its order never reaches the output either).
    let mut seen: std::collections::HashSet<InstKey> = std::collections::HashSet::new();
    let mut dedup_dropped = 0u64;
    for r in results {
        let b = r?;
        boards_buf.extend_from_slice(b.board_line.as_bytes());
        boards_buf.push(b'\n');
        let mut chosen: Vec<(usize, String)> = Vec::with_capacity(cfg.per_board);
        if cfg.no_dedup_marks {
            // pool_cap == per_board in this mode: the pre-v1.1 selection.
            for e in b.pool {
                chosen.push((e.target, e.line));
            }
        } else {
            for e in b.pool {
                if chosen.len() >= cfg.per_board {
                    break;
                }
                if seen.insert(e.key) {
                    chosen.push((e.target, e.line));
                } else {
                    dedup_dropped += 1;
                }
            }
        }
        // SPEC §6: instances in target-id order within the board.
        chosen.sort_by_key(|c| c.0);
        for (_, l) in &chosen {
            inst_buf.extend_from_slice(l.as_bytes());
            inst_buf.push(b'\n');
        }
        let n_instances = chosen.len();
        stats[b.split_idx].boards += 1;
        stats[b.split_idx].instances += n_instances as u64;
        hist[n_instances.min(cfg.per_board)] += 1;
        scanned += b.scanned;
        acc += b.accepted;
        acc_s += b.accepted_simple;
        acc_m += b.accepted_multi;
    }
    let boards_total: u64 = stats.iter().map(|s| s.boards).sum();
    let instances_total: u64 = stats.iter().map(|s| s.instances).sum();
    let below: u64 = hist[..cfg.per_board].iter().sum();

    write_atomic(&cfg.out_dir, "boards.jsonl", &boards_buf)?;
    write_atomic(&cfg.out_dir, "instances.jsonl", &inst_buf)?;

    let manifest = Manifest {
        subcommand: "delpi-simple",
        spec: "delpi-work/SPEC.md v1.1 (2026-09-07)",
        args: cfg.clone(),
        caps,
        engine_git_commit: git_commit(),
        splits: stats,
        boards_total,
        instances_total,
        candidates_scanned: scanned,
        candidates_accepted: acc,
        exhaustive_accepted_simple: cfg.exhaustive.then_some(acc_s),
        exhaustive_accepted_multi: cfg.exhaustive.then_some(acc_m),
        instances_per_board: hist,
        boards_below_per_board: below,
        dedup_dropped,
        wall_clock_s: t0.elapsed().as_secs_f64(),
        threads: cfg.threads.max(1),
    };
    let mut mbytes = serde_json::to_vec_pretty(&manifest)?;
    mbytes.push(b'\n');
    write_atomic(&cfg.out_dir, "manifest.json", &mbytes)?;

    if !cfg.quiet {
        eprintln!(
            "[delpi-simple] done: {boards_total} boards, {instances_total} instances, \
             {scanned} candidates scanned, {acc} accepted, {dedup_dropped} \
             de-duplicated, {:.1}s",
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
