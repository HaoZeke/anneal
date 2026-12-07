//! Persistent ASE / xtb-cli helper. No Cap'n Proto.

#![allow(dead_code)]

use ndarray::{Array1, ArrayView1};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};

/// One child process, many charged evaluations.
pub(crate) struct PipeEngine {
    child: Child,
    reader: BufReader<std::process::ChildStdout>,
    symbols: Vec<String>,
    cell: Option<[f64; 9]>,
    pub failures: usize,
}

impl Drop for PipeEngine {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}

impl PipeEngine {
    pub(crate) fn start(engine: &str, symbols: Vec<String>, cell: Option<[f64; 9]>) -> Self {
        let helper = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/ase_objective.py");
        let omp = std::env::var("OMP_NUM_THREADS").unwrap_or_else(|_| "1".into());
        let python = std::env::var("ASE_PYTHON").unwrap_or_else(|_| "python3".into());
        let mut command = Command::new(python);
        command
            .arg(helper)
            .env("ASE_ENGINE", engine)
            .env("PYTHONUNBUFFERED", "1")
            .env("OMP_NUM_THREADS", omp);
        Self::start_command(command, symbols, cell)
    }

    pub(crate) fn start_command(
        mut command: Command,
        symbols: Vec<String>,
        cell: Option<[f64; 9]>,
    ) -> Self {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("failed to start the ASE helper");
        let stdout = child.stdout.take().expect("helper stdout");
        Self {
            child,
            reader: BufReader::new(stdout),
            symbols,
            cell,
            failures: 0,
        }
    }

    pub(crate) fn eval(&mut self, x: ArrayView1<f64>) -> Option<(f64, Array1<f64>)> {
        if x.len() != 3 * self.symbols.len() {
            self.failures += 1;
            return None;
        }
        let n = self.symbols.len();
        let Some(stdin) = self.child.stdin.as_mut() else {
            self.failures += 1;
            return None;
        };
        let mut msg = format!("{n}\n");
        for i in 0..n {
            msg.push_str(&format!(
                "{} {:.10} {:.10} {:.10}\n",
                self.symbols[i],
                x[3 * i],
                x[3 * i + 1],
                x[3 * i + 2]
            ));
        }
        if let Some(c) = self.cell {
            msg.push_str(&format!(
                "CELL {:.10} {:.10} {:.10} {:.10} {:.10} {:.10} {:.10} {:.10} {:.10}\n",
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]
            ));
        }
        msg.push_str("EVAL\n");
        if stdin.write_all(msg.as_bytes()).is_err() || stdin.flush().is_err() {
            self.failures += 1;
            return None;
        }
        match parse_eval_response(&mut self.reader, n) {
            Some(result) => Some(result),
            None => {
                self.failures += 1;
                None
            }
        }
    }
}

fn parse_force_line(line: &str) -> Option<[f64; 3]> {
    let mut parts = line.split_whitespace();
    let fx: f64 = parts.next()?.parse().ok()?;
    let fy: f64 = parts.next()?.parse().ok()?;
    let fz: f64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    if !(fx.is_finite() && fy.is_finite() && fz.is_finite()) {
        return None;
    }
    Some([fx, fy, fz])
}

pub(crate) fn parse_eval_response<R: BufRead>(
    reader: &mut R,
    n: usize,
) -> Option<(f64, Array1<f64>)> {
    let mut line = String::new();
    let nread = reader.read_line(&mut line).ok()?;
    if nread == 0 {
        return None;
    }
    let trimmed = line.trim();
    let mut invalid = trimmed == "FAIL" || trimmed.starts_with("FAIL ");
    let energy: f64 = if invalid {
        f64::INFINITY
    } else {
        let rest = trimmed.strip_prefix("E ")?;
        let mut parts = rest.split_whitespace();
        match (parts.next(), parts.next()) {
            (Some(tok), None) => match tok.parse::<f64>() {
                Ok(val) if val.is_finite() => val,
                _ => {
                    invalid = true;
                    f64::NAN
                }
            },
            _ => {
                invalid = true;
                f64::NAN
            }
        }
    };

    let mut g = Array1::zeros(3 * n);
    for i in 0..n {
        let mut fl = String::new();
        let nread = reader.read_line(&mut fl).ok()?;
        if nread == 0 {
            return None;
        }
        if !invalid {
            match parse_force_line(&fl) {
                Some([fx, fy, fz]) => {
                    g[3 * i] = -fx;
                    g[3 * i + 1] = -fy;
                    g[3 * i + 2] = -fz;
                }
                None => {
                    invalid = true;
                }
            }
        }
    }

    let mut done = String::new();
    let nread = reader.read_line(&mut done).ok()?;
    if nread == 0 || done.trim() != "DONE" {
        return None;
    }
    if invalid {
        return None;
    }
    Some((energy, g))
}

pub(crate) fn symbol(z: u32) -> &'static str {
    match z {
        1 => "H",
        6 => "C",
        7 => "N",
        8 => "O",
        29 => "Cu",
        79 => "Au",
        _ => "X",
    }
}
