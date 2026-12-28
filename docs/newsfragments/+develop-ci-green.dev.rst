The compile-contract probe builds against the repository's ``Cargo.lock``, so a new release of a dependency no longer changes its result.
The release contract tests follow the shared release action, skip jobs that call a reusable workflow and pass inside the packaged crate.
The Linux test job builds the ``profile`` feature, and the release workflow pins ``setup-python`` by commit.
