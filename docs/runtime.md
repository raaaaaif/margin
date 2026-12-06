# Runtime Commissioning & Platform Pin (Elodin v0.22.0)

## Pinned Execution Baseline
- **Elodin release**: `v0.22.0` (upstream commit `8fd736a923e5697ba86418220bebf1914a26f9ed`)
- **Host commissioned**: macOS 27.2 (`Darwin-27.2.0`), Apple Silicon (`arm64`), `ffmpeg 8.1.2_1`
- **Python**: `3.13.13` locked via `uv.lock`
- **Backend**: `cranelift` (unexpected `ELODIN_BACKEND` overrides are rejected with exit code 3)

## Release Asset Verification (SHA-256)
All three macOS ARM64 release assets were downloaded from GitHub release `v0.22.0` and verified against the published release digests:
- `elodin-0.22.0-cp310-abi3-macosx_11_0_arm64.whl`: `6f536c2cfa5a3851d3e8f632c53e53ee6bd14c618058dfa76d222e1dda45bc2e` (matches PyPI wheel digest identically)
- `elodin-aarch64-apple-darwin.tar.gz` (`elodin 0.22.0+8fd736a`): `2cd01158fa97e9b9a92bca8b43c85b89c8af878c32e0bc93227aca813c6baea7`
- `elodin-db-aarch64-apple-darwin.tar.gz` (`elodin-db 0.22.0+8fd736a`): `5ef314d27a3ec824ff3e32a55557cfeec2f25d2e8a35e1ee2af004e912234ae3`

## Verified Native Runtime Semantics
1. **Canonical State Alignment (`tests/test_native_probe.py`)**: With `interactive=False`, `max_ticks=2`, and `simulation_rate == telemetry_rate == 500.0` matching `six_dof(time_step=0.002)`:
   - `drone.world_pos` has shape `(7,)` `float64` `[qx, qy, qz, qw, x, y, z]`.
   - `drone.world_vel` has shape `(6,)` `float64` `[wx, wy, wz, vx, vy, vz]`.
   - `pre_step(k, ctx)` sees `x[k]`; `post_step(k, ctx)` sees `x[k+1]`.
   - Native `ctx.timestamp` duplicates the initial timestamp across `pre_step(0)` and `post_step(0)`; application canonical times are explicitly assigned `(0, 0)` followed by `(k+1, (k+1)*dt_us)`.
2. **Callback Exception Safety**: Unhandled callback exceptions in Elodin only log warnings; callbacks are wrapped in a `try/except` that records a fatal flag, halts stepping via `is_canceled`, and forbids finalizing `complete=true` evidence.
3. **In-Process Port Isolation**: Direct `World.run` calls pass a fresh 4-port loopback block (`127.0.0.1:<base>`) so the embedded asset HTTP/gRPC listeners never collide across sequential runs.
4. **Native Campaign Planning (`tests/test_native_planning.py`)**: `ELODIN_MONTE_CARLO_PLANNING=1` and the `plan` subcommand emit the base recipe using built-in nominal constants without touching `monte_carlo.params().meta["case_file"]`, without finalizing `margin/`, and without calling `monte_carlo.result()`. Execution resolves `params().meta["case_file"]` (dictionary property) and `ELODIN_MONTE_CARLO_RUN_DIR`, and `margin/` evidence survives `keep_run_db = "never"`.
