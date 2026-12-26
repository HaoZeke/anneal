//! Downstream probe for the Pair0 readiness descriptor.
//!
//! This binary is not the in-tree regression.
//! A driver copies it next to a generated manifest.
//! The manifest depends on anneal-core and on nng.

use anneal_core::nng_rpc::{listen, recv_fd};
use nng::options::{Options, RecvFd};
use nng::{Protocol, Socket};
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::AsRawFd;
use std::time::Duration;

const CYCLES: usize = 12;
const DEADLINE: Duration = Duration::from_secs(10);

fn counts() -> io::Result<(usize, usize)> {
    let mut fds = 0usize;
    let mut pipes = 0usize;
    for entry in fs::read_dir("/proc/self/fd")? {
        let entry = entry?;
        fds += 1;
        if let Ok(target) = fs::read_link(entry.path()) {
            if target.as_os_str().as_bytes().starts_with(b"pipe:") {
                pipes += 1;
            }
        }
    }
    Ok((fds, pipes))
}

fn one_cycle(check_owner: bool) {
    let socket = Socket::new(Protocol::Pair0).unwrap();
    let ready = recv_fd(&socket).unwrap();
    if check_owner {
        let fd = ready.as_raw_fd();
        socket.close();
        assert!(
            fs::read_link(format!("/proc/self/fd/{fd}")).is_ok(),
            "the registered descriptor must stay open after the socket closes"
        );
    }
    drop(ready);
    drop(socket);
}

async fn contract() {
    let bound = listen(Protocol::Pair0, "127.0.0.1:0").unwrap();
    let peer = Socket::new(Protocol::Pair0).unwrap();
    peer.dial(&bound.url).unwrap();

    let ready = recv_fd(&bound.socket).unwrap();
    assert_ne!(
        ready.as_raw_fd(),
        bound.socket.get_opt::<RecvFd>().unwrap(),
        "the registration must not borrow the socket's descriptor"
    );

    peer.send(&b"ready"[..])
        .map_err(|(_, error)| error)
        .unwrap();
    let guard = tokio::time::timeout(DEADLINE, ready.readable())
        .await
        .expect("a message makes the descriptor readable")
        .unwrap();
    drop(guard);
    assert_eq!(&bound.socket.recv().unwrap()[..], b"ready");

    let fd = ready.as_raw_fd();
    bound.socket.clone().close();
    assert!(
        fs::read_link(format!("/proc/self/fd/{fd}")).is_ok(),
        "the registered descriptor must stay open after the socket closes"
    );
    drop(ready);
    drop(peer);
    drop(bound);
}

fn main() {
    if fs::read_dir("/proc/self/fd").is_err() {
        eprintln!("recv_fd_count needs /proc/self/fd");
        std::process::exit(2);
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        contract().await;
        println!("contract=ok");
        one_cycle(false);
        let before = counts().expect("read /proc/self/fd");
        for index in 0..CYCLES {
            one_cycle(index + 1 == CYCLES);
        }
        let after = counts().expect("read /proc/self/fd");
        let delta_fds = after.0 as isize - before.0 as isize;
        let delta_pipes = after.1 as isize - before.1 as isize;
        println!(
            "recv_fd_cycles={CYCLES} before_fds={} before_pipes={} after_fds={} after_pipes={} delta_fds={delta_fds} delta_pipes={delta_pipes}",
            before.0, before.1, after.0, after.1
        );
        assert_eq!(
            delta_fds, 0,
            "descriptor count moved by {delta_fds} over {CYCLES} recv_fd cycles"
        );
        assert_eq!(
            delta_pipes, 0,
            "pipe count moved by {delta_pipes} over {CYCLES} recv_fd cycles"
        );
    });
}
