# Builds the Rust red-line builder and puts it where the engine imports it: <app>\redlines_rs\
# (the engine falls back to redlines.py when that folder is missing). Needs Rust: https://rustup.rs
$ErrorActionPreference = "Stop"
cargo build --release --manifest-path (Join-Path $PSScriptRoot "Cargo.toml")
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
$dst = Join-Path $PSScriptRoot "..\..\redlines_rs"
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item (Join-Path $PSScriptRoot "python\redlines_rs\__init__.py") $dst
Copy-Item (Join-Path $PSScriptRoot "target\release\redlines_rs.dll") (Join-Path $dst "_native.pyd")
