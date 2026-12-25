#![cfg(all(feature = "bank-rpc", unix))]

//! Sockets and threads that remain after a catalog endpoint is dropped.
//!
//! The descriptor count covers a whole process, so each test measures in a
//! child process that runs nothing else.

use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anneal_core::catalog_rpc::CatalogIdentity;
use anneal_core::catalog_rpc::client::{CatalogClient, ClientConfig};
use anneal_core::catalog_rpc::server::{CatalogServer, ServerConfig};
use anneal_core::cooperative_search::CooperativeRun;
use anneal_core::nng_rpc;

const CHILD: &str = "ANNEAL_TRANSPORT_SHUTDOWN_CHILD";
const MEASURED: &str = "transport shutdown measured";
const DIGEST: [u8; 32] = [0x5a; 32];
const CYCLES: usize = 12;
const SILENT_REPLICAS: u32 = 8;
/// Above the grace period of one close, below that of eight in a row.
const SILENT_DROP_LIMIT: Duration = Duration::from_secs(10);

fn in_child(name: &str) -> bool {
    if std::env::var(CHILD).as_deref() == Ok(name) {
        return true;
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"])
        .env(CHILD, name)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let started = Instant::now();
    let finished = loop {
        if child.try_wait().unwrap().is_some() {
            break true;
        }
        if started.elapsed() >= Duration::from_secs(180) {
            child.kill().unwrap();
            break false;
        }
        thread::sleep(Duration::from_millis(20));
    };
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    eprintln!("{stderr}");
    assert!(
        finished && output.status.success() && stderr.contains(MEASURED),
        "{name}: finished={finished}, {}\n{stdout}",
        output.status
    );
    false
}

fn open_descriptors() -> usize {
    std::fs::read_dir("/dev/fd")
        .expect("the descriptor directory is readable")
        .fold(0, |open, entry| {
            entry.expect("every descriptor is listed");
            open + 1
        })
}

/// The nng reaper closes a connection shortly after its socket.
/// Wait for a steady count, which a leaked descriptor stays part of.
fn settled_descriptors() -> usize {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut open = open_descriptors();
    let mut steady = 0;
    while steady < 20 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
        let now = open_descriptors();
        steady = if now == open { steady + 1 } else { 0 };
        open = now;
    }
    open
}

/// Threads of this process that serve a catalog transport.
/// Linux keeps the first 15 bytes of a thread name.
#[cfg(target_os = "linux")]
fn transport_threads() -> Vec<String> {
    const NAMES: [&str; 4] = [
        "anneal-nng-pump",
        "catalog-io",
        "catalog-nng-acc",
        "catalog-rpc",
    ];
    std::fs::read_dir("/proc/self/task")
        .expect("the thread directory is readable")
        .filter_map(|task| std::fs::read_to_string(task.ok()?.path().join("comm")).ok())
        .map(|name| name.trim().to_owned())
        .filter(|name| NAMES.iter().any(|known| name.starts_with(known)))
        .collect()
}

/// Elsewhere a live pump shows through the descriptors that it holds.
#[cfg(not(target_os = "linux"))]
fn transport_threads() -> Vec<String> {
    Vec::new()
}

/// The kernel can list a joined thread for a moment longer.
fn remaining_threads() -> Vec<String> {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let threads = transport_threads();
        if threads.is_empty() || Instant::now() >= deadline {
            return threads;
        }
        thread::sleep(Duration::from_millis(5));
    }
}

fn server() -> CatalogServer {
    let config = ServerConfig::new("shutdown", "ensemble", DIGEST, [0, 1]).unwrap();
    CatalogServer::start("127.0.0.1:0", config).unwrap()
}

fn client(addr: std::net::SocketAddr, replica: u32) -> CatalogClient {
    let identity = CatalogIdentity {
        campaign: "shutdown".into(),
        ensemble: "ensemble".into(),
        replica,
        signature_digest: DIGEST,
    };
    CatalogClient::connect(addr, identity, ClientConfig::default()).unwrap()
}

fn attached_clients(server: &CatalogServer) -> [CatalogClient; 2] {
    [0, 1].map(|replica| {
        let mut client = client(server.addr(), replica);
        client.snapshot(1).unwrap();
        client
    })
}

/// Time to drop both ends of a connection, and the pumps still alive when
/// the second drop returned.
fn timed_drops<A, B>(first: A, second: B) -> (Duration, usize) {
    let started = Instant::now();
    drop(first);
    drop(second);
    let elapsed = started.elapsed();
    (elapsed, transport_threads().len())
}

fn clients_close_first() -> (Duration, usize) {
    let server = server();
    let clients = attached_clients(&server);
    timed_drops(clients, server)
}

fn server_closes_first() -> (Duration, usize) {
    let server = server();
    let clients = attached_clients(&server);
    timed_drops(server, clients)
}

fn cooperative_run() -> (Duration, usize) {
    let server = server();
    let mut run = CooperativeRun::new([0, 1], 400).unwrap();
    for replica in [0, 1] {
        run.attach_client(replica, client(server.addr(), replica))
            .unwrap();
        run.flush(replica).unwrap();
    }
    timed_drops(run, server)
}

fn public_readiness_descriptor() -> (Duration, usize) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let _reactor = runtime.enter();
    let socket = nng::Socket::new(nng::Protocol::Pair0).unwrap();
    match nng_rpc::recv_fd(&socket) {
        Ok(descriptor) => timed_drops(descriptor, socket),
        Err(error) => {
            assert_eq!(error.kind(), std::io::ErrorKind::Unsupported, "{error}");
            timed_drops((), socket)
        }
    }
}

#[test]
fn dropped_transports_release_their_descriptors_and_threads() {
    if !in_child("dropped_transports_release_their_descriptors_and_threads") {
        return;
    }
    type Lifetime = fn() -> (Duration, usize);
    let lifetimes: [(&str, Lifetime); 4] = [
        ("clients close first", clients_close_first),
        ("server closes first", server_closes_first),
        ("cooperative run", cooperative_run),
        ("public recv_fd", public_readiness_descriptor),
    ];
    // nng starts its process-wide threads and pollers on first use.
    for (_, lifetime) in lifetimes {
        lifetime();
    }
    let mut failures = Vec::new();
    for (name, lifetime) in lifetimes {
        let before = settled_descriptors();
        let mut slowest = Duration::ZERO;
        let mut unfinished = 0;
        for cycle in 0..CYCLES {
            let (elapsed, alive) = lifetime();
            slowest = slowest.max(elapsed);
            unfinished += usize::from(alive > 0);
            let threads = remaining_threads();
            if !threads.is_empty() {
                failures.push(format!("{name}, cycle {cycle}: {threads:?} still run"));
            }
        }
        let after = settled_descriptors();
        eprintln!(
            "{name}: {before} -> {after} descriptors in {CYCLES} cycles, \
             slowest drop {slowest:?}, threads listed at return in {unfinished} cycles"
        );
        if after > before {
            failures.push(format!("{name}: {before} descriptors grew to {after}"));
        }
    }
    eprintln!("{MEASURED}");
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Coordinator that completes each connection and then never answers.
struct SilentCoordinator {
    addr: std::net::SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl SilentCoordinator {
    fn start() -> Self {
        let bound = nng_rpc::listen(nng::Protocol::Rep0, "127.0.0.1:0").unwrap();
        let addr = bound.addr.unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let thread = thread::spawn(move || {
            let mut pairs = Vec::new();
            while !stopped.load(Ordering::Acquire) {
                match nng_rpc::try_accept_pair(&bound.socket).unwrap() {
                    Some(pair) => pairs.push(pair),
                    None => thread::sleep(Duration::from_millis(2)),
                }
            }
        });
        Self {
            addr,
            stop,
            thread: Some(thread),
        }
    }
}

impl Drop for SilentCoordinator {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.thread.take().unwrap().join().unwrap();
    }
}

#[test]
fn a_silent_peer_does_not_outlast_the_close_grace() {
    if !in_child("a_silent_peer_does_not_outlast_the_close_grace") {
        return;
    }
    clients_close_first();
    let mut failures = Vec::new();
    let mut check = |name: &str, elapsed: Duration| {
        let threads = remaining_threads();
        eprintln!(
            "{name}: drop took {elapsed:?}, {} threads remain",
            threads.len()
        );
        if elapsed >= SILENT_DROP_LIMIT {
            failures.push(format!("{name}: drop took {elapsed:?}"));
        }
        if !threads.is_empty() {
            failures.push(format!("{name}: {threads:?} still run"));
        }
    };

    let silent = SilentCoordinator::start();
    let one = client(silent.addr, 0);
    let started = Instant::now();
    drop(one);
    check("client of a silent server", started.elapsed());

    let mut run = CooperativeRun::new(0..SILENT_REPLICAS, 400).unwrap();
    for replica in 0..SILENT_REPLICAS {
        run.attach_client(replica, client(silent.addr, replica))
            .unwrap();
    }
    let started = Instant::now();
    drop(run);
    check("cooperative run of a silent server", started.elapsed());
    drop(silent);

    let server = server();
    let _peer = nng_rpc::dial_pair(&server.addr().to_string(), Duration::from_secs(2)).unwrap();
    // The server starts the stream of an accepted pair on its own thread.
    thread::sleep(Duration::from_millis(300));
    let started = Instant::now();
    drop(server);
    check("server of a silent client", started.elapsed());

    eprintln!("{MEASURED}");
    assert!(failures.is_empty(), "{failures:#?}");
}
