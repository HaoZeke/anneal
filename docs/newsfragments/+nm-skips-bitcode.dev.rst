The check for readcon symbols passes ``--no-llvm-bc`` to the ``nm`` of Xcode, which cannot read the bitcode of a newer LLVM in the Rust standard library.
