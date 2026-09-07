//! `delpi-simple` (delpi-work/SPEC.md §1-§7) — hermetic integration tests.
//!
//! Nothing here touches the network, an absolute path, or the golden
//! selftest corpus. The CLI test drives the real binary through
//! `CARGO_BIN_EXE_datagen` into `std::env::temp_dir()`.

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use rust_datagen::delpi_simple::*;
use rust_datagen::move_oracle::{relaxed_target_dist, solve};
use rust_datagen::physics::{slide, successors, Walls};
use rust_datagen::types::{Cell, Dir, ORACLE_INF, DIRECTIONS};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn cell(n: u16, id: usize) -> Cell {
    ((id % n as usize) as u16, (id / n as usize) as u16)
}

fn id_of(n: u16, c: Cell) -> usize {
    c.1 as usize * n as usize + c.0 as usize
}

/// Border-only board of side `n` (no interior segments).
fn border_only(n: u16) -> Vec<String> {
    let nu = n as usize;
    let mut g = vec![String::new(); nu * nu];
    for y in 0..nu {
        for x in 0..nu {
            let mut s = String::new();
            if x == nu - 1 {
                s.push('E');
            }
            if y == 0 {
                s.push('N');
            }
            if y == nu - 1 {
                s.push('S');
            }
            if x == 0 {
                s.push('W');
            }
            g[y * nu + x] = s;
        }
    }
    g
}

/// Add one letter to a cell, keeping the string sorted ("ENSW" order).
fn add_letter(g: &mut [String], n: u16, c: Cell, ch: char) {
    let i = id_of(n, c);
    if g[i].contains(ch) {
        return;
    }
    let mut chars: Vec<char> = g[i].chars().collect();
    chars.push(ch);
    chars.sort_unstable();
    g[i] = chars.into_iter().collect();
}

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "delpi_simple_test_{tag}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

// ---------------------------------------------------------------------------
// brute-force references for the SPEC §3b clarity statistics
// ---------------------------------------------------------------------------

/// Causal robot stop (SPEC §3), computed from `physics::slide` alone: the
/// slide with the other robot present stops earlier than the walls-only one.
fn causal_robot_stop(from: Cell, dir: Dir, other: Cell, w: &Walls) -> (Cell, bool) {
    let with = slide(from, dir, &[other], w);
    let bare = slide(from, dir, &[], w);
    (with, with != bare)
}

/// EXPLICIT enumeration of every joint move sequence of cost `<= budget`
/// that ends the first time the mover stands on `target`, collecting the
/// `(B', S')` of every `M_dep` edge lying on such a sequence. This is the
/// definition of SPEC §3b `alt_subgoals_dplus1` before the accepted `(B, S)`
/// is removed — no BFS, no DP, no `Tables`.
///
/// Stopping at the FIRST goal is equivalent to SPEC's "`u` not a goal state":
/// a path that leaves a goal and comes back costs at least `d* + 2`, so it
/// can never carry a qualifying edge inside the `d* + 1` budget.
fn bf_dep_pairs_within(
    n: u16,
    w: &Walls,
    target: Cell,
    p1: Cell,
    p2: Cell,
    budget: usize,
) -> BTreeSet<(usize, usize)> {
    fn walk(
        n: u16,
        w: &Walls,
        target: Cell,
        pos: [Cell; 2],
        left: usize,
        trail: &mut Vec<(usize, usize)>,
        out: &mut BTreeSet<(usize, usize)>,
    ) {
        if pos[0] == target {
            for p in trail.iter() {
                out.insert(*p);
            }
            return;
        }
        if left == 0 {
            return;
        }
        for (slot, dir, np) in successors(&pos, w) {
            let dep = slot == 0 && causal_robot_stop(pos[0], dir, pos[1], w).1;
            if dep {
                trail.push((id_of(n, np[0]), id_of(n, np[1])));
            }
            walk(n, w, target, [np[0], np[1]], left - 1, trail, out);
            if dep {
                trail.pop();
            }
        }
    }
    let mut out = BTreeSet::new();
    let mut trail = Vec::new();
    walk(n, w, target, [p1, p2], budget, &mut trail, &mut out);
    out
}

/// EXPLICIT enumeration of SPEC §3b `blind_candidates`: every static blocker
/// cell `S'` and every pair of mover directions, judged with
/// `physics::slide` only.
fn bf_blind_pairs(n: u16, w: &Walls, target: Cell, p1: Cell) -> BTreeSet<(usize, usize)> {
    let nu = n as usize;
    let mut out = BTreeSet::new();
    for sid in 0..nu * nu {
        let sp = cell(n, sid);
        if sp == p1 || sp == target {
            continue;
        }
        for d1 in DIRECTIONS {
            let (b, causal) = causal_robot_stop(p1, d1, sp, w);
            if !causal || b == p1 || b == target {
                continue;
            }
            for d2 in DIRECTIONS {
                let (t2, robot) = causal_robot_stop(b, d2, sp, w);
                if t2 == target && !robot {
                    out.insert((id_of(n, b), id_of(n, sp)));
                    break;
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// (1) gen_walls — SPEC §2 (port of nn/gen_grids.py::gen_walls)
// ---------------------------------------------------------------------------

#[test]
fn gen_walls_shape_border_mirroring_and_determinism() {
    let n = 16u16;
    let nu = n as usize;
    for &walls in &[16usize, 48, 96] {
        for env_id in 0..6u64 {
            let mut rng = Rng::seeded(7, env_id);
            let g = gen_walls(n, walls, &mut rng);
            assert_eq!(g.len(), nu * nu);

            // strings sorted, only ENSW letters, no duplicates
            for s in &g {
                let v: Vec<char> = s.chars().collect();
                assert!(v.windows(2).all(|w| w[0] < w[1]), "unsorted cell {s:?}");
                assert!(v.iter().all(|c| "ENSW".contains(*c)));
            }

            // full border
            for k in 0..nu {
                assert!(g[k].contains('N'), "row 0 cell {k} missing N");
                assert!(g[(nu - 1) * nu + k].contains('S'));
                assert!(g[k * nu].contains('W'));
                assert!(g[k * nu + nu - 1].contains('E'));
            }

            // every letter with a neighbour is mirrored there
            let mut interior_letters = 0usize;
            for y in 0..nu {
                for x in 0..nu {
                    let s = &g[y * nu + x];
                    for (ch, mirror, nx, ny) in [
                        ('E', 'W', x as i64 + 1, y as i64),
                        ('W', 'E', x as i64 - 1, y as i64),
                        ('S', 'N', x as i64, y as i64 + 1),
                        ('N', 'S', x as i64, y as i64 - 1),
                    ] {
                        if !s.contains(ch) {
                            continue;
                        }
                        if nx < 0 || ny < 0 || nx >= nu as i64 || ny >= nu as i64 {
                            continue; // border letter
                        }
                        interior_letters += 1;
                        assert!(
                            g[ny as usize * nu + nx as usize].contains(mirror),
                            "({x},{y}) has {ch} but neighbour has no {mirror}"
                        );
                    }
                }
            }
            // every interior segment contributes exactly two letters
            assert_eq!(
                interior_letters, 2 * walls,
                "env {env_id}: expected exactly {walls} interior segments"
            );
        }
    }

    // deterministic for equal (seed, env_id); different across env_ids
    let a = gen_walls(16, 48, &mut Rng::seeded(7, 3));
    let b = gen_walls(16, 48, &mut Rng::seeded(7, 3));
    assert_eq!(a, b);
    let c = gen_walls(16, 48, &mut Rng::seeded(7, 4));
    assert_ne!(a, c);
}

// ---------------------------------------------------------------------------
// (2) joint transition table vs physics::successors — SPEC §4
// ---------------------------------------------------------------------------

#[test]
fn transition_table_matches_physics_successors() {
    let n = 16u16;
    let nu = n as usize;
    let ncells = nu * nu;
    let mut probe = Rng::seeded(0xBEEF, 99);
    let mut checked = 0usize;
    for env_id in 0..20u64 {
        let g = gen_walls(n, 48, &mut Rng::seeded(11, env_id));
        let w = Walls::from_grid_data(&g, n);
        let t = Tables::new(&w);
        for _ in 0..200 {
            let p1 = probe.below(ncells);
            let mut p2 = probe.below(ncells);
            if p2 == p1 {
                p2 = (p2 + 1) % ncells;
            }
            let s = t.state(p1, p2);
            let positions = [cell(n, p1), cell(n, p2)];

            // reference
            let mut want: BTreeSet<(usize, usize, usize, usize)> = BTreeSet::new();
            for (slot, dir, np) in successors(&positions, &w) {
                want.insert((slot, dir as usize, id_of(n, np[0]), id_of(n, np[1])));
            }
            // table
            let mut got: BTreeSet<(usize, usize, usize, usize)> = BTreeSet::new();
            for slot in 0..2usize {
                for dir in 0..4usize {
                    if let Some((s2, _)) = t.edge(s, slot, dir) {
                        let (a, b) = t.split_state(s2);
                        got.insert((slot, dir, a, b));
                    }
                }
            }
            assert_eq!(got, want, "env {env_id} state {s} ({p1},{p2})");
            checked += 1;
        }
    }
    assert_eq!(checked, 20 * 200);
}

// ---------------------------------------------------------------------------
// (3) reverse-BFS d_goal vs move_oracle::solve — SPEC §4 internal gate
// ---------------------------------------------------------------------------

#[test]
fn goal_dist_matches_move_oracle_solve() {
    let n = 16u16;
    let nu = n as usize;
    let ncells = nu * nu;
    let mut probe = Rng::seeded(0xF00D, 5);
    let mut n_probes = 0usize;
    let mut n_unreachable = 0usize;
    for env_id in 0..12u64 {
        let g = gen_walls(n, 48, &mut Rng::seeded(23, env_id));
        let w = Walls::from_grid_data(&g, n);
        let t = Tables::new(&w);
        for _ in 0..3 {
            let target = probe.below(ncells);
            let dg = t.goal_dist(target);
            let hdist = relaxed_target_dist(cell(n, target), &w);

            // 8 random probes ...
            let mut states: Vec<usize> = Vec::new();
            while states.len() < 8 {
                let p1 = probe.below(ncells);
                let p2 = probe.below(ncells);
                if p1 == p2 || p1 == target || p2 == target {
                    continue;
                }
                states.push(t.state(p1, p2));
            }
            // ... plus up to 2 states the BFS calls unreachable, so the
            // None <=> 255 direction is exercised too.
            let mut extra = 0usize;
            for p1 in 0..ncells {
                if extra >= 2 {
                    break;
                }
                for p2 in 0..ncells {
                    if p1 == p2 || p1 == target || p2 == target {
                        continue;
                    }
                    let s = t.state(p1, p2);
                    if dg[s] == UNREACHABLE {
                        states.push(s);
                        extra += 1;
                        break;
                    }
                }
            }

            for s in states {
                let (p1, p2) = t.split_state(s);
                let positions = [cell(n, p1), cell(n, p2)];
                let want = solve(
                    &positions,
                    0,
                    cell(n, target),
                    &w,
                    &hdist,
                    1_000_000_000,
                    ORACLE_INF,
                );
                let got = dg[s];
                match want {
                    None => {
                        assert_eq!(
                            got, UNREACHABLE,
                            "env {env_id} T={target} state {s}: oracle None, bfs {got}"
                        );
                        n_unreachable += 1;
                    }
                    Some(d) => assert_eq!(
                        got as i64, d,
                        "env {env_id} T={target} state {s}: oracle {d}, bfs {got}"
                    ),
                }
                n_probes += 1;
            }
        }
    }
    assert!(n_probes >= 300, "only {n_probes} probes");
    assert!(n_unreachable >= 1, "no unreachable probe exercised");
}

// ---------------------------------------------------------------------------
// (4) the SPEC §1/§6 worked example
// ---------------------------------------------------------------------------

/// SPEC's example record, rebuilt from the bare 16x16 board it describes:
/// border only, plus a wall right of (7,8) ('E' on (7,8) mirrored 'W' on
/// (8,8)) and a wall left of (2,9) ('W' on (2,9) mirrored 'E' on (1,9)).
/// No extra walls were needed: those two segments already pin the optimum.
///   H (13,9) --left--> stops at (2,9) (wall left of it)   = S
///   M (2,5)  --down--> stops at (2,8), blocked by H       = B
///   M (2,8)  --right-> stops at (7,8) (wall right of it)  = T
/// The mover cannot stop anywhere in row 8 without the helper (the board has
/// no horizontal interior wall), so no helper-free optimum of any length
/// exists and this is the unique optimal sequence.
#[test]
fn spec_worked_example() {
    let n = 16u16;
    let mut g = border_only(n);
    add_letter(&mut g, n, (7, 8), 'E');
    add_letter(&mut g, n, (8, 8), 'W');
    add_letter(&mut g, n, (2, 9), 'W');
    add_letter(&mut g, n, (1, 9), 'E');

    let w = Walls::from_grid_data(&g, n);
    let t = Tables::new(&w);
    let mut sc = Scratch::new(t.nstates());

    let target = id_of(n, (7, 8));
    let p1 = id_of(n, (2, 5));
    let p2 = id_of(n, (13, 9));
    let dg = t.goal_dist(target);
    let s0 = t.state(p1, p2);
    assert_eq!(dg[s0], 3, "d* must be 3");

    let a = classify(&t, &dg, target, p1, p2, &TIER_SIMPLE, &mut sc)
        .expect("the SPEC example must be accepted in tier simple");
    assert_eq!(a.d_star, 3);
    assert_eq!(cell(n, a.bottleneck), (2, 8));
    assert_eq!(cell(n, a.support), (2, 9));
    assert_eq!(a.dep_dir, 1); // down
    assert_eq!(a.helper_slides, 1);
    assert_eq!(a.mover_pre, 0);
    assert_eq!(a.mover_post, 1);
    assert_eq!(a.n_optimal_paths, 1);

    let moves: Vec<[u8; 2]> = t
        .canonical_moves(&dg, s0)
        .into_iter()
        .map(|(s, d)| [s, d])
        .collect();
    assert_eq!(moves, vec![[1, 2], [0, 1], [0, 3]]);

    // SPEC §3 CoT layout: [p1, T, p2, S, p1, B]
    let cot = [
        p1 as u16,
        target as u16,
        p2 as u16,
        a.support as u16,
        p1 as u16,
        a.bottleneck as u16,
    ];
    assert_eq!(cot, [82, 135, 157, 146, 82, 130]);

    // ---- SPEC §3b clarity statistics (v1.1) -----------------------------
    // blind_candidates = 1, and the single candidate is the accepted
    // (B, S) = ((2,8), (2,9)) itself. Why 1 (the mover starts on (2,5),
    // T = (7,8), and the only interior segments are E of (7,8) and W of
    // (2,9)):
    //   * blocker on column 2 BELOW the mover: the mover slides down and
    //     stops on the cell above it, i.e. B' = (2,b) for a blocker on
    //     (2,b+1). The second leg must be a WALL slide onto (7,8): from
    //     (2,b) the only interior wall it can meet is E of (7,8), which
    //     stops a rightward slide at (7,8) only when b == 8 -- so only the
    //     blocker on (2,9) works, which is exactly (B, S).
    //   * blocker on column 2 ABOVE the mover: B' = (2,b) with b <= 4, and
    //     the rightward slide out of row b != 8 runs to (15,b).
    //   * blocker on row 5 (either side): B' = (x,5); column x has no
    //     interior horizontal wall, so up/down run to (x,0)/(x,15) and the
    //     row-5 slides run to (0,5)/(15,5). Never (7,8).
    //   * the mover cannot even be stopped in any other line: a causal stop
    //     needs the blocker on the mover's own column/row.
    // So the helper's mark is NOT needed to identify this subgoal -- this
    // example is one of the ~98.6% of the v1 simple tier (SPEC §3b).
    //
    // alt_subgoals_dplus1 = 0: with d* = 3 the budget is 4 moves. From s0
    // there is no dependent edge at all (H (13,9) shares neither column 2
    // nor row 5 with M). After one H move H is on (13,0), (13,15), (2,9) or
    // (15,9) and only (2,9) can stop the mover -- that is the accepted pair.
    // After one mover wall slide M is on (2,0), (2,15), (0,5) or (15,5),
    // none of which lies in H's column 13 or row 9. Two-move prefixes leave
    // only one move for the mover after the dependent stop, and the reachable
    // dependent landings then are ((2,8),(2,9)) again, ((2,14),(2,15)) and
    // ((15,8),(15,9)), whose mover cells are still >= 2 moves from (7,8)
    // (row 14 and row 8-from-the-right are both blocked by the W of (8,8)
    // segment). Nothing else is within one move of optimal.
    let mut cs = ClarityScratch::new(t.nstates());
    let alt = alt_subgoals_dplus1(&t, &dg, target, p1, p2, &a, &mut cs);
    let blind = blind_candidates(&t, target, p1);
    assert_eq!(alt, 0, "no alternative subgoal within d* + 1");
    assert_eq!(blind, 1, "only (B, S) itself is helper-blind reachable");
    assert_eq!(
        clarity(&t, &dg, target, p1, p2, &a, true, &mut cs),
        Clarity { alt_subgoals_dplus1: 0, blind_candidates: Some(1) }
    );
    // pre_max > 0 tiers report null instead
    assert_eq!(
        clarity(&t, &dg, target, p1, p2, &a, false, &mut cs).blind_candidates,
        None
    );

    // ... and the same two numbers from an explicit enumeration
    let mut bf_alt = bf_dep_pairs_within(n, &w, (7, 8), (2, 5), (13, 9), a.d_star as usize + 1);
    assert!(bf_alt.remove(&(a.bottleneck, a.support)), "the accepted pair must be enumerated");
    assert!(bf_alt.is_empty(), "brute force found alternatives: {bf_alt:?}");
    let bf_blind = bf_blind_pairs(n, &w, (7, 8), (2, 5));
    assert_eq!(
        bf_blind.into_iter().collect::<Vec<_>>(),
        vec![(a.bottleneck, a.support)]
    );

    // and the canonical sequence really is playable to the target
    let mut pos = vec![cell(n, p1), cell(n, p2)];
    for m in &moves {
        let d = [
            rust_datagen::types::Dir::Up,
            rust_datagen::types::Dir::Down,
            rust_datagen::types::Dir::Left,
            rust_datagen::types::Dir::Right,
        ][m[1] as usize];
        pos = rust_datagen::physics::apply_move(&pos, m[0] as usize, d, &w).expect("legal");
    }
    assert_eq!(pos[0], (7, 8));
}

// ---------------------------------------------------------------------------
// (5) rejection cases on a hand-built 6x6 border-only board
// ---------------------------------------------------------------------------

/// All fixtures live on the bare 6x6 border-only board (no interior walls);
/// each was hand-checked against the canonical optimal sequence printed by
/// `Tables::canonical_moves`, quoted in each comment.
#[test]
fn rejection_cases_on_a_bare_6x6() {
    let n = 6u16;
    let g = border_only(n);
    let w = Walls::from_grid_data(&g, n);
    let t = Tables::new(&w);
    let mut sc = Scratch::new(t.nstates());
    // deliberately loose, so only the structural conditions can fire
    let loose = Caps {
        helper_max: 4,
        pre_max: 4,
        post_min: 0,
        post_max: 4,
        dmin: 1,
        dmax: 12,
    };

    let verdict = |sc: &mut Scratch, tg: Cell, m: Cell, h: Cell, caps: &Caps| {
        let tgi = id_of(n, tg);
        let dg = t.goal_dist(tgi);
        classify(&t, &dg, tgi, id_of(n, m), id_of(n, h), caps, sc)
    };

    // B == T. d* = 3: M (0,0) right -> (5,0); H (0,1) up -> (0,0);
    // M (5,0) left -> stopped by H at (1,0) = T. The dependent stop IS the
    // target, so SPEC §3 condition 5 rejects it...
    assert_eq!(
        verdict(&mut sc, (1, 0), (0, 0), (0, 1), &loose),
        Err(Reject::BottleneckIsTarget)
    );
    // ... equivalently post = 0, which the simple tier's post_min = 1 also
    // forbids. (Under TIER_SIMPLE the early cap bail fires first -- this
    // start also needs a mover wall-slide before B, and pre_max = 0 -- so
    // only the rejection itself is asserted here.)
    assert!(verdict(&mut sc, (1, 0), (0, 0), (0, 1), &TIER_SIMPLE).is_err());
    let post1 = Caps { post_min: 1, ..loose };
    assert_eq!(
        verdict(&mut sc, (1, 0), (0, 0), (0, 1), &post1),
        Err(Reject::BottleneckIsTarget)
    );

    // helper bounce. d* = 5, canonical [H left, H down, M right, H up,
    // M left]: H (4,0) sliding left is stopped by M at (0,0) and lands on
    // (1,0) -- an H_robot edge on an optimal path (SPEC §3 condition 2).
    assert_eq!(
        verdict(&mut sc, (2, 0), (0, 0), (4, 0), &loose),
        Err(Reject::HelperBounce)
    );

    // two distinct (B, S) pairs over the optimal DAG (condition 3); one of
    // the d* = 3 optima is [H left, H up, M left].
    assert_eq!(
        verdict(&mut sc, (1, 0), (2, 0), (2, 1), &loose),
        Err(Reject::MultipleBottlenecks)
    );

    // helper-free optimum: M (1,0) simply slides left onto T = (0,0), d* = 1,
    // no dependent slide anywhere in the DAG (condition 1: goal dep != 1).
    assert_eq!(
        verdict(&mut sc, (0, 0), (1, 0), (2, 0), &loose),
        Err(Reject::DepNotOne)
    );

    // the helper never moves: M (0,0) slides right and is stopped by the
    // helper standing at (2,0), so S == p2 (condition 4).
    assert_eq!(
        verdict(&mut sc, (1, 0), (0, 0), (2, 0), &loose),
        Err(Reject::SupportIsHelperStart)
    );

    // the helper moves again after the dependent slide (condition 6); d* = 5,
    // canonical [H down, H left, M right, H up, M left].
    assert_eq!(
        verdict(&mut sc, (1, 0), (0, 0), (3, 0), &loose),
        Err(Reject::HelperAfterDep)
    );

    // and a clean acceptance on the same bare board, for contrast.
    let ok = verdict(&mut sc, (1, 0), (2, 1), (1, 1), &TIER_SIMPLE).expect("accepted");
    assert_eq!((ok.d_star, ok.helper_slides, ok.mover_pre, ok.mover_post), (3, 1, 0, 1));
    assert_eq!(cell(n, ok.bottleneck), (1, 1));
    assert_eq!(cell(n, ok.support), (0, 1));
}

// ---------------------------------------------------------------------------
// (6) CLI determinism — SPEC §6 "output bytes must not depend on --threads"
// ---------------------------------------------------------------------------

#[test]
fn cli_output_is_deterministic_across_threads() {
    let bin = env!("CARGO_BIN_EXE_datagen");
    let split = "train=0-3,val=4-4,test=5-5";
    let run = |dir: &PathBuf, threads: &str| {
        let st = Command::new(bin)
            .args([
                "delpi-simple",
                "--out-dir",
                dir.to_str().unwrap(),
                "--seed",
                "3",
                "--split",
                split,
                "--per-board",
                "4",
                "--tier",
                "simple",
                "--threads",
                threads,
                "--quiet",
            ])
            .status()
            .expect("spawning datagen");
        assert!(st.success(), "datagen delpi-simple failed: {st:?}");
    };

    let a = tmp_dir("cli_a");
    let b = tmp_dir("cli_b");
    let c = tmp_dir("cli_c");
    run(&a, "1");
    run(&b, "1");
    run(&c, "4");

    for name in ["boards.jsonl", "instances.jsonl"] {
        let ba = fs::read(a.join(name)).unwrap();
        let bb = fs::read(b.join(name)).unwrap();
        let bc = fs::read(c.join(name)).unwrap();
        assert!(!ba.is_empty(), "{name} is empty");
        assert_eq!(ba, bb, "{name} differs between two --threads 1 runs");
        assert_eq!(ba, bc, "{name} differs between --threads 1 and --threads 4");
    }

    // boards.jsonl is in env_id order, one line per selected board
    let boards = fs::read_to_string(a.join("boards.jsonl")).unwrap();
    let ids: Vec<u64> = boards
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()["env_id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids, vec![0, 1, 2, 3, 4, 5]);

    // instances.jsonl is in (env_id, target id) order
    let insts = fs::read_to_string(a.join("instances.jsonl")).unwrap();
    let mut key: Vec<(u64, u64)> = Vec::new();
    for l in insts.lines() {
        let v: serde_json::Value = serde_json::from_str(l).unwrap();
        let tgt = v["target"].as_array().unwrap();
        let (x, y) = (tgt[0].as_u64().unwrap(), tgt[1].as_u64().unwrap());
        key.push((v["env_id"].as_u64().unwrap(), y * 16 + x));
    }
    let mut sorted = key.clone();
    sorted.sort();
    assert_eq!(key, sorted, "instances are not in (env_id, target id) order");

    let man: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(a.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(man["subcommand"], "delpi-simple");
    assert_eq!(man["boards_total"].as_u64().unwrap(), 6);
    assert_eq!(man["args"]["split"], split);
    let splits = man["splits"].as_array().unwrap();
    assert_eq!(splits.len(), 3);
    assert_eq!(splits[0]["name"], "train");
    assert_eq!(splits[0]["boards"].as_u64().unwrap(), 4);
    assert_eq!(splits[1]["boards"].as_u64().unwrap(), 1);
    assert_eq!(splits[2]["boards"].as_u64().unwrap(), 1);
    let per_split: u64 = splits.iter().map(|s| s["instances"].as_u64().unwrap()).sum();
    assert_eq!(per_split, man["instances_total"].as_u64().unwrap());
    assert_eq!(per_split, insts.lines().count() as u64);

    for d in [a, b, c] {
        let _ = fs::remove_dir_all(d);
    }
}

// ---------------------------------------------------------------------------
// (7) SPEC §5 de-duplication: determinism, and --no-dedup-marks == v1
// ---------------------------------------------------------------------------

/// Re-implementation of the PRE-v1.1 (SPEC v1) per-board sampler, straight
/// from SPEC §5: seeded board, seeded target order, one uniformly chosen
/// accepted start per target, stop at `per_board`, emit in target-id order.
/// The v1.1 generator must still produce exactly this under
/// `--no-dedup-marks` (its pool cap is `per_board` in that mode).
fn v1_selection(
    n: u16,
    walls: usize,
    seed: u64,
    env_id: u64,
    per_board: usize,
    caps: &Caps,
) -> Vec<(usize, usize, usize)> {
    let ncells = (n as usize) * (n as usize);
    let mut rng = Rng::seeded(seed, env_id);
    let grid = gen_walls(n, walls, &mut rng);
    let w = Walls::from_grid_data(&grid, n);
    let t = Tables::new(&w);
    let mut sc = Scratch::new(t.nstates());
    let mut order: Vec<usize> = (0..ncells).collect();
    for i in (1..ncells).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
    let (dlo, dhi) = caps.d_window();
    let mut kept: Vec<(usize, usize, usize)> = Vec::new();
    for &target in &order {
        if kept.len() >= per_board {
            break;
        }
        let dgoal = t.goal_dist(target);
        let mut hits: Vec<(usize, usize)> = Vec::new();
        for p1 in 0..ncells {
            if p1 == target {
                continue;
            }
            for p2 in 0..ncells {
                if p2 == p1 || p2 == target {
                    continue;
                }
                let d = dgoal[p1 * ncells + p2];
                if d == UNREACHABLE || d < dlo || d > dhi {
                    continue;
                }
                if classify(&t, &dgoal, target, p1, p2, caps, &mut sc).is_ok() {
                    hits.push((p1, p2));
                }
            }
        }
        if !hits.is_empty() && kept.len() < per_board {
            let pick = rng.below(hits.len());
            kept.push((target, hits[pick].0, hits[pick].1));
        }
    }
    kept.sort_by_key(|k| k.0);
    kept
}

fn run_cli(dir: &PathBuf, extra: &[&str]) {
    let bin = env!("CARGO_BIN_EXE_datagen");
    let mut cmd = Command::new(bin);
    cmd.args(["delpi-simple", "--out-dir", dir.to_str().unwrap(), "--quiet"]);
    cmd.args(extra);
    let st = cmd.status().expect("spawning datagen");
    assert!(st.success(), "datagen delpi-simple {extra:?} failed: {st:?}");
}

/// `(env_id, [p1 id, p2 id], target id)` of every emitted instance.
fn instance_triples(path: &PathBuf, n: u16) -> Vec<(u64, usize, usize, usize)> {
    let txt = fs::read_to_string(path).unwrap();
    txt.lines()
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            let g = |a: &serde_json::Value| -> usize {
                let c = a.as_array().unwrap();
                id_of(n, (c[0].as_u64().unwrap() as u16, c[1].as_u64().unwrap() as u16))
            };
            let r = v["robots"].as_array().unwrap();
            (
                v["env_id"].as_u64().unwrap(),
                g(&r[0]),
                g(&r[1]),
                g(&v["target"]),
            )
        })
        .collect()
}

#[test]
fn dedup_is_thread_independent_and_no_dedup_matches_v1() {
    let seed = "5";
    let split = "train=0-11";
    let per_board = 4usize;
    let base = [
        "--seed", seed, "--split", split, "--per-board", "4", "--tier", "simple",
    ];

    let dirs: Vec<PathBuf> = ["dd1", "dd4", "nd1", "nd4"]
        .iter()
        .map(|t| tmp_dir(t))
        .collect();
    let mut a1 = base.to_vec();
    a1.extend_from_slice(&["--threads", "1"]);
    let mut a4 = base.to_vec();
    a4.extend_from_slice(&["--threads", "4"]);
    let mut n1 = a1.clone();
    n1.push("--no-dedup-marks");
    let mut n4 = a4.clone();
    n4.push("--no-dedup-marks");
    run_cli(&dirs[0], &a1);
    run_cli(&dirs[1], &a4);
    run_cli(&dirs[2], &n1);
    run_cli(&dirs[3], &n4);

    // SPEC §6: output bytes must not depend on --threads, in either mode
    for name in ["boards.jsonl", "instances.jsonl"] {
        let dd1 = fs::read(dirs[0].join(name)).unwrap();
        assert!(!dd1.is_empty(), "{name} is empty");
        assert_eq!(dd1, fs::read(dirs[1].join(name)).unwrap(), "{name}: dedup --threads 1 vs 4");
        let nd1 = fs::read(dirs[2].join(name)).unwrap();
        assert_eq!(nd1, fs::read(dirs[3].join(name)).unwrap(), "{name}: --no-dedup-marks --threads 1 vs 4");
        assert_eq!(dd1, fs::read(dirs[0].join(name)).unwrap());
    }
    // boards never depend on the instance selection at all
    assert_eq!(
        fs::read(dirs[0].join("boards.jsonl")).unwrap(),
        fs::read(dirs[2].join("boards.jsonl")).unwrap()
    );

    // --no-dedup-marks reproduces the pre-v1.1 selection board for board
    let got = instance_triples(&dirs[2].join("instances.jsonl"), 16);
    let mut want: Vec<(u64, usize, usize, usize)> = Vec::new();
    for env_id in 0..12u64 {
        for (target, p1, p2) in v1_selection(16, 48, 5, env_id, per_board, &TIER_SIMPLE) {
            want.push((env_id, p1, p2, target));
        }
    }
    assert_eq!(got, want, "--no-dedup-marks is not the pre-v1.1 selection");
    assert!(want.len() >= 40, "only {} instances", want.len());

    // the new fields are present on every record and self-consistent
    for l in fs::read_to_string(dirs[0].join("instances.jsonl")).unwrap().lines() {
        let v: serde_json::Value = serde_json::from_str(l).unwrap();
        assert!(v["alt_subgoals_dplus1"].is_u64(), "missing alt_subgoals_dplus1");
        // tier simple has pre_max == 0, so blind_candidates is never null
        assert!(v["blind_candidates"].as_u64().unwrap() >= 1);
        // field order: ... "cot", "alt_subgoals_dplus1", "blind_candidates", "split"
        let pos = |k: &str| l.find(k).unwrap();
        assert!(pos("\"cot\"") < pos("\"alt_subgoals_dplus1\""));
        assert!(pos("\"alt_subgoals_dplus1\"") < pos("\"blind_candidates\""));
        assert!(pos("\"blind_candidates\"") < pos("\"split\""));
    }
    let man: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dirs[0].join("manifest.json")).unwrap()).unwrap();
    assert_eq!(man["args"]["no_dedup_marks"], serde_json::json!(false));
    assert_eq!(man["args"]["min_blind_candidates"], serde_json::json!(1));
    assert_eq!(man["args"]["max_alt_subgoals"], serde_json::Value::Null);
    assert!(man["dedup_dropped"].is_u64(), "manifest lacks dedup_dropped");
    assert!(man["boards_below_per_board"].is_u64());

    for d in dirs {
        let _ = fs::remove_dir_all(d);
    }
}

// ---------------------------------------------------------------------------
// (8) SPEC §5: duplicate (robots, target, cot) marks really are dropped
// ---------------------------------------------------------------------------

#[test]
fn dedup_drops_repeated_marks_across_boards() {
    let d = tmp_dir("dedup200");
    run_cli(
        &d,
        &[
            "--seed", "0", "--split", "train=0-199", "--per-board", "8", "--tier", "simple",
            "--threads", "4",
        ],
    );
    let man: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(d.join("manifest.json")).unwrap()).unwrap();
    let dropped = man["dedup_dropped"].as_u64().unwrap();
    assert!(dropped > 0, "no duplicate marks were dropped over 200 boards");

    let txt = fs::read_to_string(d.join("instances.jsonl")).unwrap();
    let mut keys: HashSet<String> = HashSet::new();
    let mut lines = 0u64;
    for l in txt.lines() {
        let v: serde_json::Value = serde_json::from_str(l).unwrap();
        let key = format!("{}|{}|{}", v["robots"], v["target"], v["cot"]);
        assert!(keys.insert(key), "duplicate (robots, target, cot) survived: {l}");
        lines += 1;
    }
    assert_eq!(lines, man["instances_total"].as_u64().unwrap());
    // every board still filled its quota here, so the drops came out of the
    // 4 * per_board pool rather than shrinking the dataset
    assert_eq!(lines, 200 * 8, "expected a full 8 instances on every board");
    assert_eq!(man["boards_below_per_board"].as_u64().unwrap(), 0);
    let _ = fs::remove_dir_all(d);
}

// ---------------------------------------------------------------------------
// (9) SPEC §7 error paths — all must exit nonzero, none may hang
// ---------------------------------------------------------------------------

#[test]
fn impossible_arguments_exit_nonzero() {
    let bin = env!("CARGO_BIN_EXE_datagen");
    let d = tmp_dir("errs");
    // every one of these must FAIL FAST: the v1 --walls bug hung forever, so
    // the elapsed time is asserted as well (a hang would otherwise only show
    // up as a CI timeout).
    let fails = |extra: &[&str]| {
        let t0 = std::time::Instant::now();
        let out = Command::new(bin)
            .args(["delpi-simple", "--out-dir", d.to_str().unwrap(), "--quiet"])
            .args(extra)
            .output()
            .expect("spawning datagen");
        let dt = t0.elapsed();
        assert!(
            !out.status.success(),
            "expected a nonzero exit for {extra:?}, got {:?}",
            out.status
        );
        assert!(dt.as_secs() < 20, "{extra:?} took {dt:?} — it must fail up front");
        assert!(
            !d.join("instances.jsonl").exists(),
            "{extra:?} wrote an output file before failing"
        );
        String::from_utf8_lossy(&out.stderr).to_string()
    };

    // --walls above the 2*n*(n-1) placeable interior segments: the v1
    // rejection sampler looped forever here (no output, no exit).
    let e = fails(&["--n", "6", "--walls", "200", "--split", "train=0-0", "--per-board", "1"]);
    assert!(e.contains("placeable interior segments"), "stderr: {e}");
    // n < 2 has no interior segment at all
    let e = fails(&["--n", "1", "--split", "train=0-0", "--per-board", "1"]);
    assert!(e.contains("--n 1"), "stderr: {e}");

    // caps whose d* ceiling overflows the u8 leg counters: v1 wrapped
    // silently and wrote an EMPTY dataset with exit 0.
    let e = fails(&["--helper-max", "253", "--split", "train=0-4", "--per-board", "4"]);
    assert!(e.contains("representable d*"), "stderr: {e}");
    let e = fails(&[
        "--tier", "multi", "--helper-max", "253", "--split", "train=0-4", "--per-board", "4",
    ]);
    assert!(e.contains("representable d*"), "stderr: {e}");
    // an empty d* window
    let e = fails(&[
        "--post-min", "5", "--post-max", "5", "--split", "train=0-0", "--per-board", "1",
    ]);
    assert!(e.contains("d* window is empty"), "stderr: {e}");

    // SPEC §3b: the helper-blind filter is undefined when pre_max > 0
    let e = fails(&[
        "--tier", "multi", "--min-blind-candidates", "2", "--split", "train=0-0", "--per-board", "1",
    ]);
    assert!(e.contains("pre_max"), "stderr: {e}");
    let _ = fs::remove_dir_all(d);
}

// ---------------------------------------------------------------------------
// (10) SPEC §3b vs explicit enumeration on small boards
// ---------------------------------------------------------------------------

#[test]
fn clarity_statistics_match_brute_force() {
    let mut checked_simple = 0usize;
    let mut alt_nonzero = 0usize;
    let mut blind_gt1 = 0usize;
    let mut alt_hist = [0usize; 8];

    // tier simple (d* = 3): budget 4, so the explicit walk enumerates every
    // joint move sequence of at most 4 moves.
    'outer: for &(n, walls) in &[(6u16, 0usize), (6, 3), (6, 8), (8, 6), (8, 20)] {
        let nu = n as usize;
        let ncells = nu * nu;
        for env_id in 0..8u64 {
            let g = gen_walls(n, walls, &mut Rng::seeded(1234, env_id));
            let w = Walls::from_grid_data(&g, n);
            let t = Tables::new(&w);
            let mut sc = Scratch::new(t.nstates());
            let mut cs = ClarityScratch::new(t.nstates());
            for target in 0..ncells {
                let dgoal = t.goal_dist(target);
                for p1 in 0..ncells {
                    if p1 == target {
                        continue;
                    }
                    for p2 in 0..ncells {
                        if p2 == p1 || p2 == target {
                            continue;
                        }
                        let a = match classify(
                            &t, &dgoal, target, p1, p2, &TIER_SIMPLE, &mut sc,
                        ) {
                            Ok(a) => a,
                            Err(_) => continue,
                        };
                        let c = clarity(&t, &dgoal, target, p1, p2, &a, true, &mut cs);

                        let mut bf = bf_dep_pairs_within(
                            n,
                            &w,
                            cell(n, target),
                            cell(n, p1),
                            cell(n, p2),
                            a.d_star as usize + 1,
                        );
                        assert!(
                            bf.remove(&(a.bottleneck, a.support)),
                            "n={n} w={walls} env={env_id} T={target} p1={p1} p2={p2}: the \
                             accepted (B,S) is not on any optimal path"
                        );
                        assert_eq!(
                            c.alt_subgoals_dplus1 as usize,
                            bf.len(),
                            "alt mismatch n={n} w={walls} env={env_id} T={target} \
                             p1={p1} p2={p2}: engine {} vs brute force {bf:?}",
                            c.alt_subgoals_dplus1
                        );
                        let bfb = bf_blind_pairs(n, &w, cell(n, target), cell(n, p1));
                        assert_eq!(
                            c.blind_candidates.unwrap() as usize,
                            bfb.len(),
                            "blind mismatch n={n} w={walls} env={env_id} T={target} p1={p1}"
                        );
                        assert!(
                            bfb.contains(&(a.bottleneck, a.support)),
                            "the accepted (B,S) must itself be helper-blind reachable"
                        );

                        alt_hist[(c.alt_subgoals_dplus1 as usize).min(7)] += 1;
                        if c.alt_subgoals_dplus1 > 0 {
                            alt_nonzero += 1;
                        }
                        if c.blind_candidates.unwrap() > 1 {
                            blind_gt1 += 1;
                        }
                        checked_simple += 1;
                        if checked_simple >= 900 {
                            break 'outer;
                        }
                    }
                }
            }
        }
    }
    assert!(checked_simple >= 500, "only {checked_simple} accepted instances checked");
    // the statistic must have teeth: the value varies over the corpus
    assert!(alt_nonzero > 0, "alt_subgoals_dplus1 was always 0: {alt_hist:?}");

    // A 16x16 fixture where the helper mark IS needed: two distinct
    // helper-blind subgoals (found in a --seed 0 --tier simple run, board 8).
    // Small boards never produced blind_candidates > 1 in the sweep above,
    // so this pins the > 1 branch against the same explicit enumeration.
    {
        let n = 16u16;
        let g = gen_walls(n, 48, &mut Rng::seeded(0, 8));
        let w = Walls::from_grid_data(&g, n);
        let t = Tables::new(&w);
        let mut sc = Scratch::new(t.nstates());
        let mut cs = ClarityScratch::new(t.nstates());
        let (target, p1, p2) = (id_of(n, (2, 4)), id_of(n, (5, 12)), id_of(n, (10, 3)));
        let dgoal = t.goal_dist(target);
        let a = classify(&t, &dgoal, target, p1, p2, &TIER_SIMPLE, &mut sc).expect("accepted");
        assert_eq!((cell(n, a.bottleneck), cell(n, a.support)), ((5, 4), (5, 3)));
        let c = clarity(&t, &dgoal, target, p1, p2, &a, true, &mut cs);
        assert_eq!(c.blind_candidates, Some(2));
        assert_eq!(c.alt_subgoals_dplus1, 0);
        let bfb = bf_blind_pairs(n, &w, cell(n, target), cell(n, p1));
        assert_eq!(bfb.len(), 2, "brute force: {bfb:?}");
        assert!(bfb.contains(&(a.bottleneck, a.support)));
        let mut bf = bf_dep_pairs_within(
            n, &w, cell(n, target), cell(n, p1), cell(n, p2), a.d_star as usize + 1,
        );
        assert!(bf.remove(&(a.bottleneck, a.support)));
        assert!(bf.is_empty(), "brute force alt: {bf:?}");
        blind_gt1 += 1;
    }
    assert!(blind_gt1 > 0, "the blind_candidates > 1 branch was never exercised");

    // tier multi (pre_max > 0 => blind is null); d* <= 4 keeps the explicit
    // walk at <= 8^5 sequences per instance.
    let caps4 = Caps { dmax: 4, ..TIER_MULTI };
    let mut checked_multi = 0usize;
    'multi: for &(n, walls) in &[(6u16, 3usize), (6, 8)] {
        let nu = n as usize;
        let ncells = nu * nu;
        for env_id in 0..6u64 {
            let g = gen_walls(n, walls, &mut Rng::seeded(77, env_id));
            let w = Walls::from_grid_data(&g, n);
            let t = Tables::new(&w);
            let mut sc = Scratch::new(t.nstates());
            let mut cs = ClarityScratch::new(t.nstates());
            for target in 0..ncells {
                let dgoal = t.goal_dist(target);
                for p1 in 0..ncells {
                    if p1 == target {
                        continue;
                    }
                    for p2 in 0..ncells {
                        if p2 == p1 || p2 == target {
                            continue;
                        }
                        let a = match classify(&t, &dgoal, target, p1, p2, &caps4, &mut sc) {
                            Ok(a) => a,
                            Err(_) => continue,
                        };
                        let c = clarity(&t, &dgoal, target, p1, p2, &a, false, &mut cs);
                        assert_eq!(c.blind_candidates, None, "pre_max > 0 must report null");
                        let mut bf = bf_dep_pairs_within(
                            n,
                            &w,
                            cell(n, target),
                            cell(n, p1),
                            cell(n, p2),
                            a.d_star as usize + 1,
                        );
                        bf.remove(&(a.bottleneck, a.support));
                        assert_eq!(
                            c.alt_subgoals_dplus1 as usize,
                            bf.len(),
                            "multi alt mismatch n={n} env={env_id} T={target} p1={p1} p2={p2}"
                        );
                        checked_multi += 1;
                        if checked_multi >= 150 {
                            break 'multi;
                        }
                    }
                }
            }
        }
    }
    assert!(checked_multi >= 100, "only {checked_multi} multi instances checked");
    println!(
        "clarity brute force: {checked_simple} simple + {checked_multi} multi instances, \
         alt histogram {alt_hist:?}, blind > 1 on {blind_gt1}"
    );
}

// ---------------------------------------------------------------------------
// (11) SPEC §3b filters are applied at acceptance time
// ---------------------------------------------------------------------------

#[test]
fn clarity_filters_change_the_accepted_set() {
    let base = [
        "--seed", "9", "--split", "train=0-9", "--per-board", "4", "--tier", "simple",
        "--threads", "2",
    ];
    let plain = tmp_dir("filter_plain");
    let filtered = tmp_dir("filter_alt0");
    let blind2 = tmp_dir("filter_blind2");
    run_cli(&plain, &base);
    let mut a = base.to_vec();
    a.extend_from_slice(&["--max-alt-subgoals", "0"]);
    run_cli(&filtered, &a);
    let mut b = base.to_vec();
    b.extend_from_slice(&["--min-blind-candidates", "2"]);
    run_cli(&blind2, &b);

    let alts = |d: &PathBuf| -> Vec<u64> {
        fs::read_to_string(d.join("instances.jsonl"))
            .unwrap()
            .lines()
            .map(|l| {
                serde_json::from_str::<serde_json::Value>(l).unwrap()["alt_subgoals_dplus1"]
                    .as_u64()
                    .unwrap()
            })
            .collect()
    };
    let blinds = |d: &PathBuf| -> Vec<u64> {
        fs::read_to_string(d.join("instances.jsonl"))
            .unwrap()
            .lines()
            .map(|l| {
                serde_json::from_str::<serde_json::Value>(l).unwrap()["blind_candidates"]
                    .as_u64()
                    .unwrap()
            })
            .collect()
    };
    assert!(alts(&plain).iter().any(|&v| v > 0), "no unfiltered instance had alt > 0");
    assert!(alts(&filtered).iter().all(|&v| v == 0), "--max-alt-subgoals 0 leaked");
    assert!(!alts(&filtered).is_empty());
    assert!(blinds(&plain).iter().any(|&v| v == 1));
    assert!(blinds(&blind2).iter().all(|&v| v >= 2), "--min-blind-candidates 2 leaked");
    let man: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(filtered.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(man["args"]["max_alt_subgoals"], serde_json::json!(0));
    for d in [plain, filtered, blind2] {
        let _ = fs::remove_dir_all(d);
    }
}

// ---------------------------------------------------------------------------
// (12) SPEC §5: --exhaustive still emits exactly the plain run's sample
// ---------------------------------------------------------------------------

/// The v1.1 pool (`4 * per_board` accepted instances instead of `per_board`)
/// changed how many targets the scan visits, so the SPEC §5 promise that
/// `--exhaustive` "emits the same `per_board` sample, byte-identical to a
/// plain run" is re-pinned here on top of the de-duplication pass.
#[test]
fn exhaustive_emits_the_same_sample_as_a_plain_run() {
    let base = [
        "--seed", "3", "--n", "8", "--walls", "20", "--split", "train=0-5", "--per-board", "3",
        "--tier", "simple",
    ];
    let plain = tmp_dir("exh_plain");
    let exh = tmp_dir("exh_full");
    let mut a = base.to_vec();
    a.extend_from_slice(&["--threads", "2"]);
    run_cli(&plain, &a);
    let mut b = base.to_vec();
    b.extend_from_slice(&["--threads", "1", "--exhaustive"]);
    run_cli(&exh, &b);
    for name in ["boards.jsonl", "instances.jsonl"] {
        let p = fs::read(plain.join(name)).unwrap();
        assert!(!p.is_empty(), "{name} is empty");
        assert_eq!(p, fs::read(exh.join(name)).unwrap(), "{name}: --exhaustive changed the sample");
    }
    let mp: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(plain.join("manifest.json")).unwrap()).unwrap();
    let me: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(exh.join("manifest.json")).unwrap()).unwrap();
    // statistics only: the tier counters appear, the emitted totals do not move
    assert_eq!(mp["instances_total"], me["instances_total"]);
    assert_eq!(mp["exhaustive_accepted_simple"], serde_json::Value::Null);
    assert_eq!(me["exhaustive_accepted_simple"], me["candidates_accepted"]);
    assert!(me["exhaustive_accepted_multi"].as_u64().unwrap() > 0);
    assert!(
        me["candidates_scanned"].as_u64().unwrap() > mp["candidates_scanned"].as_u64().unwrap()
    );
    for d in [plain, exh] {
        let _ = fs::remove_dir_all(d);
    }
}

// ---------------------------------------------------------------------------
// extra: --split parsing and the n <= 16 packing guard
// ---------------------------------------------------------------------------

#[test]
fn split_parsing() {
    let r = parse_split("train=0-2,val=3-3").unwrap();
    assert_eq!(r.len(), 2);
    assert_eq!((r[0].start, r[0].end), (0, 2));
    assert_eq!(r[1].name, "val");
    assert!(parse_split("train=0-2,val=2-3").is_err(), "overlap must fail");
    assert!(parse_split("train=5-1").is_err());
    assert!(parse_split("nonsense").is_err());
}
