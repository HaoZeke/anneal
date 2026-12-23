#![cfg(feature = "bank-rpc")]

use anneal_core::nng_rpc::{listen, recv_fd};
use nng::options::{Options, RecvFd};
use nng::{Protocol, Socket};
use std::os::unix::io::AsRawFd;
use std::time::Duration;

const DEADLINE: Duration = Duration::from_secs(10);

/// Another handle may close the socket while its descriptor is registered with
/// the runtime. nng then closes its own descriptor, and the registered one has
/// to stay open.
#[test]
fn the_registered_descriptor_wakes_and_outlives_its_socket() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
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

        bound.socket.clone().close();
        // SAFETY: F_GETFD reads the flags of a descriptor and fails with EBADF
        // when it is not open.
        let flags = unsafe { libc::fcntl(ready.as_raw_fd(), libc::F_GETFD) };
        assert_ne!(flags, -1, "{}", std::io::Error::last_os_error());
    });
}
