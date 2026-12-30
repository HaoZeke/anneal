#!/usr/bin/env bash
# Copyright (c) anneal developers
# Use the workspace minimum for benchmark builds, including the patch number.
set -euo pipefail
manifest=$(dirname "${BASH_SOURCE[0]}")/../Cargo.toml
version=$(awk -F'"' '/^rust-version[[:space:]]*=/ { print $2 }' "$manifest")
if [[ $version =~ ^[0-9]+\.[0-9]+$ ]]; then
    version+=.0
fi
if [[ ! $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Expected one rust-version in $manifest" >&2
    exit 1
fi
printf '%s\n' "$version"
