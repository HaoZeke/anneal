// The maturin feature list has one definition, `[tool.maturin] features`
// in pyproject.toml. maturin ignores that list when the command line
// passes `--features`, so pixi, CI and the release workflow must not.

use serde_yaml_ng::Value;
use std::path::PathBuf;

// Unset, the checks read this crate. `ANNEAL_CONTRACT_ROOT` points the
// same checks at another checkout, which is how the develop tree is shown
// to fail.
fn root() -> PathBuf {
    std::env::var_os("ANNEAL_CONTRACT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

fn read_rel(name: &str) -> String {
    let path = root().join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()))
}

fn maturin_features(pyproject: &str) -> &str {
    pyproject
        .split("\n[tool.maturin]\n")
        .nth(1)
        .expect("[tool.maturin] table")
        .split("\n[")
        .next()
        .unwrap_or_default()
        .lines()
        .find_map(|line| line.trim().strip_prefix("features"))
        .and_then(|rest| rest.trim_start().strip_prefix('='))
        .expect("[tool.maturin] features")
        .trim()
}

fn pixi_maturin_overrides(pixi: &str) -> Vec<String> {
    pixi.lines()
        .enumerate()
        .filter_map(|(index, line)| {
            let code = line.split('#').next().unwrap_or("");
            if code.contains("maturin") && code.contains("--features") {
                Some(format!("pixi.toml:{}: {}", index + 1, line.trim()))
            } else {
                None
            }
        })
        .collect()
}

fn workflow_maturin_overrides(name: &str, workflow: &Value) -> Vec<String> {
    let mut hits = Vec::new();
    let Some(jobs) = workflow.get("jobs").and_then(Value::as_mapping) else {
        return hits;
    };
    for (job_name, job) in jobs {
        let job_name = job_name.as_str().unwrap_or("?");
        let Some(steps) = job.get("steps").and_then(Value::as_sequence) else {
            continue;
        };
        for step in steps {
            let label = step
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("(unnamed)");
            if let Some(run) = step.get("run").and_then(Value::as_str) {
                if run.contains("maturin") && run.contains("--features") {
                    hits.push(format!(
                        "{name} job {job_name} step {label} passes --features"
                    ));
                }
            }
            let uses = step.get("uses").and_then(Value::as_str).unwrap_or("");
            if uses.contains("maturin-action") {
                let args = step
                    .get("with")
                    .and_then(|with| with.get("args"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if args.contains("--features") {
                    hits.push(format!(
                        "{name} job {job_name} step {label} passes --features: {args}"
                    ));
                }
            }
        }
    }
    hits
}

#[test]
fn maturin_features_have_one_definition() {
    let pyproject = read_rel("pyproject.toml");
    let features = maturin_features(&pyproject);
    assert!(
        features.contains("\"python\""),
        "pyproject maturin features omit python: {features}"
    );
    assert!(
        features.contains("\"graphkey\""),
        "pyproject maturin features omit graphkey: {features}"
    );

    let ci: Value = serde_yaml_ng::from_str(&read_rel(".github/workflows/ci.yml"))
        .expect("ci.yml parses as YAML");
    let release: Value = serde_yaml_ng::from_str(&read_rel(".github/workflows/release.yml"))
        .expect("release.yml parses as YAML");
    let mut hits = pixi_maturin_overrides(&read_rel("pixi.toml"));
    hits.extend(workflow_maturin_overrides("ci.yml", &ci));
    hits.extend(workflow_maturin_overrides("release.yml", &release));
    assert!(
        hits.is_empty(),
        "a maturin --features flag replaces [tool.maturin] features:\n{}",
        hits.join("\n")
    );
}
