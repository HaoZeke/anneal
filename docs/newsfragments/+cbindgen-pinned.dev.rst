CI and the release workflow install ``cbindgen@0.29.4`` through the
SHA-pinned install-action. A new cbindgen can no longer change
``anneal-core.h`` between two tags. A contract test requires that one
exact version in every workflow.
