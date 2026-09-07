//! `delpi-simple` (delpi-work/SPEC.md §1-§7) — hermetic integration tests.
//!
//! Nothing here touches the network, an absolute path, or the golden
//! selftest corpus. The CLI test drives the real binary through
//! `CARGO_BIN_EXE_datagen` into `std::env::temp_dir()`.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use rust_datagen::delpi_simple::*;
use rust_datagen::move_oracle::{relaxed_target_dist, solve};
use rust_datagen::physics::{successors, Walls};
use rust_datagen::types::{Cell, ORACLE_INF};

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
