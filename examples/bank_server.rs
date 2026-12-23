//! Shared CSA bank + packing superbasin over Cap'n Proto (nng Req/Rep).
//!
//! Usage: bank_server [host:port] [capacity]
//!
//! The bank has no authentication. Without an address it serves this host
//! only; name one of the host's addresses to serve others.

fn main() {
    anneal_core::install_rgpot_kernels!();
    let mut args = std::env::args().skip(1);
    let addr = args.next().unwrap_or_else(|| "127.0.0.1:7424".into());
    let capacity = args.next().and_then(|s| s.parse().ok()).unwrap_or(30);
    anneal_core::bank_rpc::serve(addr, capacity).expect("bank server");
}
