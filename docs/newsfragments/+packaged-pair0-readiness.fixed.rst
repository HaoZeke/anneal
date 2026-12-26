A crates.io build of ``anneal-core`` links the nng sources shipped in
this crate.
``pair0_sock_fini`` releases the readable and the writable readiness
descriptors.
``nng_rpc::recv_fd`` followed by a socket close no longer leaves that
pipe open.
On Windows that build also links ws2_32, mswsock and advapi32.
