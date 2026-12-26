#![cfg(feature = "bank-rpc")]
#![cfg(target_os = "linux")]

use anneal_core::nng_rpc::recv_fd;
use nng::{Protocol, Socket};
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::AsRawFd;

const CYCLES: usize = 12;

fn counts() -> (usize, usize) {
    let mut fds = 0usize;
    let mut pipes = 0usize;
    for entry in fs::read_dir("/proc/self/fd").expect("read /proc/self/fd") {
        let entry = entry.expect("fd entry");
        fds += 1;
        if let Ok(target) = fs::read_link(entry.path())
            && target.as_os_str().as_bytes().starts_with(b"pipe:")
        {
            pipes += 1;
        }
    }
    (fds, pipes)
}

/// `recv_fd` asks nng for the Pair0 readiness descriptor and duplicates
/// it.
/// The duplicate stays open after the socket closes.
/// The pipe nng opened is gone once that duplicate is dropped.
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

#[test]
fn repeated_recv_fd_and_close_leave_the_descriptor_count_unchanged() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        // The first socket pays for nng's poller.
        // Later cycles are the leak.
        one_cycle(false);
        let before = counts();
        for index in 0..CYCLES {
            one_cycle(index + 1 == CYCLES);
        }
        let after = counts();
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
