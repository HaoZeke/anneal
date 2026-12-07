#[path = "../examples/common/pipe_engine.rs"]
mod pipe_engine;

use ndarray::array;
use pipe_engine::{PipeEngine, parse_eval_response};
use std::io::Cursor;
use std::process::Command;

#[test]
fn valid_response_negates_forces_into_gradients() {
    let raw = b"E -12.5\n1.5 -2.0 0.25\n-0.5 0.0 4.0\nDONE\n";
    let mut cursor = Cursor::new(&raw[..]);
    let (energy, grad) = parse_eval_response(&mut cursor, 2).expect("valid response");
    assert_eq!(energy, -12.5);
    assert_eq!(grad, array![-1.5, 2.0, -0.25, 0.5, 0.0, -4.0]);
}

#[test]
fn malformed_force_line_is_rejected_not_zero_filled() {
    for bad in [
        "E -1.0\n1.0 bad 3.0\nDONE\n",
        "E -1.0\n1.0 2.0\nDONE\n",
        "E -1.0\n1.0\nDONE\n",
        "E -1.0\n\nDONE\n",
        "E -1.0\n1.0 2.0 3.0 4.0\nDONE\n",
    ] {
        let mut cursor = Cursor::new(bad.as_bytes());
        assert!(
            parse_eval_response(&mut cursor, 1).is_none(),
            "expected malformed response to be rejected: {bad:?}"
        );
    }
}

#[test]
fn non_finite_energy_or_force_is_rejected() {
    for bad in [
        "E NaN\n1.0 2.0 3.0\nDONE\n",
        "E inf\n1.0 2.0 3.0\nDONE\n",
        "E -inf\n1.0 2.0 3.0\nDONE\n",
        "E -1.0\n1.0 NaN 3.0\nDONE\n",
        "E -1.0\n1.0 inf 3.0\nDONE\n",
        "E -1.0\n-inf 2.0 3.0\nDONE\n",
    ] {
        let mut cursor = Cursor::new(bad.as_bytes());
        assert!(
            parse_eval_response(&mut cursor, 1).is_none(),
            "expected non-finite response to be rejected: {bad:?}"
        );
    }
}

#[test]
fn truncated_responses_and_missing_done_are_rejected() {
    for bad in [
        "",
        "E -1.0\n",
        "E -1.0\n1.0 2.0 3.0\n",
        "E -1.0\n1.0 2.0 3.0\nNOT_DONE\n",
    ] {
        let mut cursor = Cursor::new(bad.as_bytes());
        assert!(
            parse_eval_response(&mut cursor, 1).is_none(),
            "expected truncated response to be rejected: {bad:?}"
        );
    }
    let mut short_two_atom = Cursor::new(b"E -1.0\n1.0 2.0 3.0\nDONE\n".as_slice());
    assert!(parse_eval_response(&mut short_two_atom, 2).is_none());
}

#[test]
fn malformed_frame_drains_cleanly_before_next_valid_frame() {
    let stream = concat!(
        "E -1.0\n1.0 bad 3.0\n0.1 0.2 0.3\nDONE\n",
        "FAIL SCFError\n0 0 0\n0 0 0\nDONE\n",
        "E -3.25\n0.5 -1.5 2.0\n-0.25 0.75 -1.0\nDONE\n",
    );
    let mut cursor = Cursor::new(stream.as_bytes());
    assert!(parse_eval_response(&mut cursor, 2).is_none());
    assert!(parse_eval_response(&mut cursor, 2).is_none());
    let (energy, grad) = parse_eval_response(&mut cursor, 2).expect("subsequent valid frame");
    assert_eq!(energy, -3.25);
    assert_eq!(grad, array![-0.5, 1.5, -2.0, 0.25, -0.75, 1.0]);
}

#[test]
fn persistent_pipe_engine_records_failures_for_malformed_and_recovers() {
    let script = r#"
import sys
replies = [
    "E -1.0\n1.0 2.0\nDONE\n",
    "E -1.0\n1.0 nan 3.0\nDONE\n",
    "E -1.0\n1.0 bad 3.0\nDONE\n",
    "E -2.5\n0.25 -0.5 1.0\nDONE\n",
    "E -3.0\n",
]
for reply in replies:
    header = sys.stdin.readline()
    if not header:
        break
    n = int(header.strip())
    for _ in range(n):
        sys.stdin.readline()
    tag = sys.stdin.readline().strip()
    if tag.startswith("CELL"):
        tag = sys.stdin.readline().strip()
    assert tag == "EVAL"
    sys.stdout.write(reply)
    sys.stdout.flush()
"#;
    let python = std::env::var("ASE_PYTHON").unwrap_or_else(|_| "python3".into());
    let mut command = Command::new(python);
    command.arg("-u").arg("-c").arg(script);

    let mut engine = PipeEngine::start_command(command, vec!["H".into()], None);
    let x = array![0.0, 0.0, 0.0];

    assert!(engine.eval(x.view()).is_none());
    assert_eq!(engine.failures, 1);

    assert!(engine.eval(x.view()).is_none());
    assert_eq!(engine.failures, 2);

    assert!(engine.eval(x.view()).is_none());
    assert_eq!(engine.failures, 3);

    let (energy, grad) = engine
        .eval(x.view())
        .expect("valid evaluation after malformed frames");
    assert_eq!(energy, -2.5);
    assert_eq!(grad, array![-0.25, 0.5, -1.0]);
    assert_eq!(engine.failures, 3);

    // Final truncated response records a failure and returns None.
    assert!(engine.eval(x.view()).is_none());
    assert_eq!(engine.failures, 4);
}
