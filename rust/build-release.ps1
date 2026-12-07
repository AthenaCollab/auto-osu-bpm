# Builds the Rust parts of the engine and puts them where it imports them (the engine falls back to
# Python / librosa for any that is missing). Needs Rust: https://rustup.rs
#   redlines-rs -> <app>\redlines_rs\   (red-line builder)
#   onset-rs    -> <app>\onset_rs.pyd   (onset strength, attack envelope, time stretch, beat clean-up and
#                                        snapping, red-line fixes; builds redlines-rs in for its steady_fit)
$ErrorActionPreference = "Stop"
$app = Split-Path $PSScriptRoot
foreach ($crate in "redlines-rs", "onset-rs") {
    cargo build --release --manifest-path (Join-Path $PSScriptRoot "$crate\Cargo.toml")
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed: $crate" }
}
$dst = Join-Path $app "redlines_rs"
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item (Join-Path $PSScriptRoot "redlines-rs\python\redlines_rs\__init__.py") $dst
Copy-Item (Join-Path $PSScriptRoot "redlines-rs\target\release\redlines_rs.dll") (Join-Path $dst "_native.pyd")
Copy-Item (Join-Path $PSScriptRoot "onset-rs\target\release\onset_rs.dll") (Join-Path $app "onset_rs.pyd")
