`qwen4exp: enable peer-mode execution for MXFP8 packs`

## Summary
- Add MXFP8 (`type 46`) to `DM_GU_FMTS`, `DM_D_FMTS`, and `DM_PAIRS` in `src/models/qwen4exp/kernels/dec_moe.cuh` so the persistent decode MoE peer kernel (`dec_moe_peer_*`) and fused VRAM tail execute `(46, 46)` experts across Blackwell (`sm_120`) and Ada (`sm_89`) peer GPUs using existing `Split<46>` (`__nv_cvt_fp8x2_to_halfraw2` + `ue8m0_scale_dev`).
- Remove the `!has_peer`-only special case for `(46, 46, 2048, 512)` in `src/models/qwen4exp/kernels/dec_moe_host.cuh` (`dec_moe_formats_ok` now covers both `has_peer == false` and `true`).
- Allow `--gpu-mode peer` (while still refusing layer split) for `f.gu_type == 46` in `src/models/qwen4exp/load/engine_run.cpp`.
- Fix `mmq_plan()` in `src/models/qwen4exp/prefill/layout.cpp` to read dimensions from `active_shape()` and `expert_layout()` rather than relying on `sync_dims(g)` having already run, preventing `Prefill::peer_bytes` during peer cache sizing from freezing `N`/`FF` to `kFlash` (`2560/640`) for `kA3b` (`2048/512`) packs and forcing MXFP8 prefill fallback.
- Allow `Prefill::set_peer` in `src/models/qwen4exp/prefill/peer.cpp` to return cleanly when `!mmq_plan().any && mmq_plan().mx8_any` (since MXFP8 prefill stays on CUDA0 via `expert_mx8.cpp`).
- Add synthetic `--a3b-mxfp8` test coverage in `tests/models/qwen4exp/kernels/dec_moe_parity.cpp` and register `dec_moe_parity_a3b_mxfp8` in `CMakeLists.txt`.
- Update `docs/model-file/qwen4-35b-a3b.md` to reflect peer-mode support.

## Verification
Checked open PRs and issues on `jesdga95/basalt` (no duplicate MXFP8 peer-mode PR; issue `#775` covers separate `sm_86` software FP8 emulation on Ampere).

### Parity & Kernel Compile Timing
- `dec_moe_parity --a3b-mxfp8 --bench` (RTX 5080 `device 0` + RTX 4080 `device 1`, exit 0) and `CUDA_VISIBLE_DEVICES=0,2 dec_moe_parity --a3b-mxfp8` (RTX 5080 + RTX 4070 Ti SUPER, exit 0):
  - `peer math (device 0)` & `peer math (device 1)`: **0 of 79872 differ** (bitwise equal across 5080, 4080, and 4070 Ti SUPER)
  - `peer math vs CPU double`: `max abs 8.058e+01`, `worst row rel 8.026e-03 ok`
  - All `route`, `split route`, `tail`, `combine`, `route peers`, `fused VRAM`, `VRAM kind 2/3`, `tail width-invariance` (`T=1..32`), and `window peer rows` checks: **bitwise equal (0 differ)**.
  - Note: Existing `dec_moe_parity --nvfp4` / `--a3b` hit a pre-existing failure at `dec_moe_vram: formats 40 / 40` on `kind 1` TMA occupancy (`SHARED:49152` on CUDA 13.3 `sm_120`, unrelated to MXFP8).
- `nvcc --time=-` on `src/models/qwen4exp/kernels/dec_moe_peer_q0_m0.cu` (`sm_120` + `sm_89`): 54 s total (`cicc sm_120` 9.74 s, `ptxas sm_120` 10.91 s, `cicc sm_89` 12.10 s, `ptxas sm_89` 15.23 s).

### Greedy Identity & End-to-End Benchmarks (`Qwen4-35B-A3B-MXFP8.basalt`)
- Greedy 128-token match (`--temperature 0 --max-new 128 --tokens-file data/bench/struct.ids`): identical 128 tokens across baseline `v0.7.2` (`--gpu 0`), rebuilt `--gpu 0`, `--gpu 0,1 --gpu-mode peer`, and `--gpu 0,1,2 --gpu-mode peer`.
- Cold interleaved ABBA + 3-GPU runs via `basalt-bench -p 16384 -t conv,struct,prose --seed 1 --kv int8 --drafter dflash2 --ple-io direct --resident-experts` (Windows, CUDA 13.3, RTX 5080 @ 448 W, RTX 4080 @ 320 W, RTX 4070 Ti SUPER @ 285 W):
  - **1 GPU baseline (`v0.7.2 --gpu 0`):** A1 weighted decode `321.0 tok/s` (`conv 163.8`, `struct 447.0`, `prose 184.6`, `pp16384 9347.5`), A2 weighted decode `310.9 tok/s` (`conv 155.2`, `struct 432.6`, `prose 175.5`, `pp16384 10383.6`); mean **316.0 tok/s** decode, **9865.6 tok/s** prefill (9.5 GiB VRAM + 21.5 GiB RAM).
  - **2 GPUs peer (`--gpu 0,1 --gpu-mode peer --peer-exclusive`):** B1 weighted decode `411.1 tok/s` (`conv 238.8`, `struct 557.1`, `prose 221.4`, `pp16384 7618.1`), B2 weighted decode `407.1 tok/s` (`conv 236.5`, `struct 551.9`, `prose 215.8`, `pp16384 7646.0`); mean **409.1 tok/s** decode (**+29.5%**), **7632.1 tok/s** prefill (`9.5 GiB` 5080 + `14.8 GiB` 4080 + `~7.0 GiB` RAM).
  - **3 GPUs peer (`--gpu 0,1,2 --gpu-mode peer`):** C1 weighted decode `402.8 tok/s`, C2 weighted decode `402.6 tok/s`; mean **402.7 tok/s** decode (**+27.4%**), **7790.9 tok/s** prefill, holding **100% of all 10,240 experts in VRAM (`0.0 GiB RAM`)** (`9.5 GiB` 5080 + `10.7 GiB` 4080 + `10.7 GiB` 4070 Ti SUPER).
  - Wikitext KLD gate (`--kld`) / `--quality` suite was not run locally because no local KLD baseline or reference `.safetensors` file is present.
