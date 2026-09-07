//! datagen — JSONL work-item CLI over the rust_datagen engine (DESIGN §7).
//!
//! ```text
//! datagen run    --work items.jsonl --out results.jsonl --threads 16
//! datagen replay --work decisions.jsonl --out replayed.jsonl --threads 16
//! datagen boards --work boards.jsonl --out manifests.jsonl --sidecar-dir DIR
//! datagen selftest
//! ```
//!
//! `--work -` reads work items from stdin (streamed; used by the Python
//! bridge as a co-process) and `--out -` writes results to stdout (flushed
//! per line). Progress goes to stderr every ~5 s. Exit is nonzero on any
//! malformed work item (DESIGN §7).

use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use rust_datagen::delpi_simple::{generate as delpi_generate, GenConfig};
use rust_datagen::io::{run_work, selftest, EngineOpts, Mode};

#[derive(Parser)]
#[command(name = "datagen", about = "Ricochet Robots datagen engine (JSONL work items)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args)]
struct IoArgs {
    /// Work-item JSONL file, or '-' for stdin (streamed line-by-line).
    #[arg(long)]
    work: String,
    /// Result JSONL file, or '-' for stdout (flushed per line).
    #[arg(long)]
    out: String,
    /// Worker threads (1 = sequential + results in work order; shared box,
    /// be considerate).
    #[arg(long, default_value_t = 16)]
    threads: usize,
    /// Base directory for relative sidecar paths.
    #[arg(long)]
    sidecar_dir: Option<PathBuf>,
    /// Suppress the ~5 s progress lines on stderr.
    #[arg(long)]
    quiet: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Process any work-item task (board / forward_instance /
    /// backward_rollout / replay_*).
    Run(IoArgs),
    /// Replay-only mode: accepts replay_backward_decision /
    /// replay_forward_state items (pyref dumps).
    Replay(IoArgs),
    /// Board precompute: accepts "board" items only; writes sidecars via
    /// sidecar_out (resolved under --sidecar-dir) and manifest result lines.
    Boards(IoArgs),
    /// Generate the delpi_simple dataset (delpi-work/SPEC.md §1-§7):
    /// boards.jsonl + instances.jsonl + manifest.json under --out-dir.
    DelpiSimple(DelpiSimpleArgs),
    /// Run the embedded golden mini-corpus end-to-end and verify results +
    /// the determinism contract.
    Selftest {
        /// Threads for the multi-threaded leg of the check.
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
}

/// `datagen delpi-simple` (delpi-work/SPEC.md §7). All flags are echoed into
/// `manifest.json`; the tier presets are overridden by any explicit cap flag.
#[derive(Args)]
struct DelpiSimpleArgs {
    /// Output directory (boards.jsonl, instances.jsonl, manifest.json).
    #[arg(long)]
    out_dir: PathBuf,
    /// Master seed; the per-board PRNG is seeded from (seed, env_id).
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Board side length (n*n must be <= 256).
    #[arg(long, default_value_t = 16)]
    n: u16,
    /// Interior wall segments per board (gen_grids density).
    #[arg(long, default_value_t = 48)]
    walls: usize,
    /// env_id ranges, `name=lo-hi` comma separated; boards outside every
    /// range are not generated.
    #[arg(long, default_value = "train=0-17999,val=18000-18999,test=19000-19999")]
    split: String,
    /// Maximum kept instances per board (one per target).
    #[arg(long, default_value_t = 8)]
    per_board: usize,
    /// Cap preset: `simple` (h1/pre0/post1, d*=3) or `multi`.
    #[arg(long, default_value = "simple")]
    tier: String,
    /// Override the tier's helper-slide cap.
    #[arg(long)]
    helper_max: Option<u8>,
    /// Override the tier's mover-wall-slides-before-B cap.
    #[arg(long)]
    pre_max: Option<u8>,
    /// Override the tier's minimum mover wall slides after B.
    #[arg(long)]
    post_min: Option<u8>,
    /// Override the tier's maximum mover wall slides after B.
    #[arg(long)]
    post_max: Option<u8>,
    /// Override the tier's minimum d*.
    #[arg(long)]
    dmin: Option<u8>,
    /// Override the tier's maximum d*.
    #[arg(long)]
    dmax: Option<u8>,
    /// SPEC §3b: reject instances with more than K alternative (B', S')
    /// subgoals on a path of cost <= d* + 1 (default: no filter).
    #[arg(long)]
    max_alt_subgoals: Option<u32>,
    /// SPEC §3b: keep only instances with at least K helper-blind two-slide
    /// subgoal candidates. 1 (the default) is no filter; > 1 requires a tier
    /// with pre_max == 0.
    #[arg(long, default_value_t = 1)]
    min_blind_candidates: u32,
    /// SPEC §5: disable the global de-duplication of identical
    /// (robots, target, cot) keys across boards and splits.
    #[arg(long)]
    no_dedup_marks: bool,
    /// Scan every target fully and report per-tier candidate statistics
    /// (emits the same sample as a plain run).
    #[arg(long)]
    exhaustive: bool,
    /// Worker threads (output bytes do not depend on this).
    #[arg(long, default_value_t = 16)]
    threads: usize,
    /// Suppress progress on stderr.
    #[arg(long)]
    quiet: bool,
}

impl DelpiSimpleArgs {
    fn to_config(&self) -> GenConfig {
        GenConfig {
            out_dir: self.out_dir.clone(),
            seed: self.seed,
            n: self.n,
            walls: self.walls,
            split: self.split.clone(),
            per_board: self.per_board,
            tier: self.tier.clone(),
            helper_max: self.helper_max,
            pre_max: self.pre_max,
            post_min: self.post_min,
            post_max: self.post_max,
            dmin: self.dmin,
            dmax: self.dmax,
            max_alt_subgoals: self.max_alt_subgoals,
            min_blind_candidates: self.min_blind_candidates,
            no_dedup_marks: self.no_dedup_marks,
            exhaustive: self.exhaustive,
            threads: self.threads,
            quiet: self.quiet,
        }
    }
}

/// Count newline bytes for the progress ETA (file inputs only; the work
/// stream itself is still consumed line-by-line).
fn count_lines(path: &str) -> Option<u64> {
    let f = File::open(path).ok()?;
    let mut r = BufReader::with_capacity(1 << 20, f);
    let mut total = 0u64;
    let mut saw_any = false;
    let mut last: u8 = b'\n';
    loop {
        let buf = r.fill_buf().ok()?;
        if buf.is_empty() {
            break;
        }
        total += buf.iter().filter(|&&b| b == b'\n').count() as u64;
        last = *buf.last().unwrap();
        saw_any = true;
        let len = buf.len();
        r.consume(len);
    }
    if saw_any && last != b'\n' {
        total += 1; // unterminated final line
    }
    Some(total)
}

fn run_io(args: &IoArgs, mode: Mode) -> anyhow::Result<()> {
    let total_hint = if args.work == "-" { None } else { count_lines(&args.work) };
    let input: Box<dyn BufRead + Send> = if args.work == "-" {
        Box::new(BufReader::new(std::io::stdin()))
    } else {
        Box::new(BufReader::with_capacity(
            1 << 20,
            File::open(&args.work).map_err(|e| anyhow::anyhow!("--work {}: {e}", args.work))?,
        ))
    };
    let to_stdout = args.out == "-";
    let output: Box<dyn Write + Send> = if to_stdout {
        Box::new(std::io::stdout())
    } else {
        Box::new(File::create(&args.out).map_err(|e| anyhow::anyhow!("--out {}: {e}", args.out))?)
    };
    let opts = EngineOpts {
        threads: args.threads.max(1),
        mode,
        sidecar_dir: args.sidecar_dir.clone(),
        progress: !args.quiet,
        flush_each: to_stdout,
        total_hint,
    };
    let stats = run_work(input, output, &opts)?;
    if !args.quiet {
        eprintln!("[datagen] done: {} items", stats.items);
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match &cli.cmd {
        Cmd::Run(a) => run_io(a, Mode::Run),
        Cmd::Replay(a) => run_io(a, Mode::Replay),
        Cmd::Boards(a) => run_io(a, Mode::Boards),
        Cmd::DelpiSimple(a) => delpi_generate(&a.to_config()),
        Cmd::Selftest { threads } => selftest(*threads),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("datagen: error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
