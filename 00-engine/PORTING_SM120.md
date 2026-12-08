# NVIDIA Blackwell (`sm120` / RTX 5090, PCI `10de:2b85`) Linux-Static Port

Validated on an NVIDIA GeForce RTX 5090 (`GB202`, 32 GB, driver `620.73.04` open kernel module, Ubuntu 26.04 kernel `7.0.0-30`) with zero `libc`, zero `libcuda.so`, zero `nvcc` and zero `ptxas` at build or run time. `nvdisasm` and `ptxas` from CUDA `13.1` were used offline only, to check encodings and to read reference schedules.

Scope: `bin/asm-llm-gpu` (dense Qwen3 engine, Q8_0 and Q4_K_M) and the `q4k/test_q4k_bench` kernel suite. `qwen35`, `multi-arch` and the bare-metal UEFI driver are not ported.

Unlike Ada, Blackwell is not binary compatible with the SM86 pack. The pack keeps one source and is re-encoded at build time:

```sh
make TARGET=nvidia-gb20x          # passes SASS_DEFINES=-DSASS_SM120 to kernels/sm86/dense
```

A build for one ISA refuses to run on the other. `nvrm.asm` is shared by every Linux binary, so `gpu_init` attaches only the compute and copy classes its build runs on: `0xCEC0`/`0xCAB5` with `-DSASS_SM120`, `0xC9C0` or `0xC7C0` with `0xC7B5` without it. Any other GPU fails at that step, before anything is submitted, with a message naming the `make` line to use. `qwen35` and `multi-arch` never get `-DSASS_SM120`, so they fail the same way on a 5090, and `make TARGET=nvidia-gb20x` does not build them.

---

## 1. Hardware & Driver Delta (`sm86` -> `sm120`)

| Component | Ampere (`sm86` / GA10x) | Blackwell (`sm120` / GB20x) | Where |
|---|---|---|---|
| Compute class | `0xC7C0` `AMPERE_COMPUTE_B` | **`0xCEC0` `BLACKWELL_COMPUTE_B`** (`0xCD97` is the 3D class; `0xCDC0` is GB10x) | `nvrm.asm`: `0xCEC0` only with `-DSASS_SM120`, else `0xC9C0`, `0xC7C0` |
| Copy class | `0xC7B5` | **`0xCAB5` `BLACKWELL_DMA_COPY_B`** | `nvrm.asm` |
| GPFIFO / usermode class | `0xC56F` / `0xC461` | unchanged (RM still accepts them on GB202) | - |
| QMD | v03_00, 256 B | **v05_00, 384 B** (every field moved; several shifted) | `gpu_qmd_to_v5` |
| QMD `SASS_VERSION` | `0x86` | **`0xA4`** (RM `sm_version` `0xa04`) | `nvrm_consts.inc` |
| Per-thread register reserve | 0 | **2** (see §3.3) | `gpu_qmd_to_v5` |
| SASS encoding | SM86 | Re-encoded by `-DSASS_SM120` (§2) | `sass_sm86.inc` |

---

## 2. SASS Encoding Delta (`-DSASS_SM120`)

Every macro keeps its SM86 operands, so no kernel source changes for encoding. `nvdisasm -b SM120` decodes the whole pack (16,864 slots, 269,824 B) with 0 errors.

| Instruction / field | SM86 | SM120 |
|---|---|---|
| Uniform register field (LDG/STG `desc[UR]`) | 6 bits, `URZ` = `0x3f` | 8 bits, `URZ` = `0xff` (`S_URZ`) |
| `BRA` offset | byte offset, `lo[63:32]` + `hi[17:0]` | 4-byte units, `lo[23:16]` + `[81:34]` |
| `S_END_KERNEL` self-branch | `0xfffffff000007947` | `0xfffffffc00fc7947` |
| `MOV Rd, c[0x0][off]` | ALU op with `c[]` operand | no `c[]` form: `LDC` on scoreboard 5 + `NOP` waiting on it, so callers keep fixed latency |
| `IMNMX` (`S_IMIN/IMAX_S32_I`) | opcode `0x817` | `VIMNMX.S32`, opcode `0x848` |
| `I2IP.S8.S32.SAT` | `.SAT` at `hi[12]` | `.SAT` at `hi[10]` |

---

## 3. Scheduling Delta

The pack is hand scheduled for SM86, so each SM120 latency change shows up as a wrong result, not as a fault. 3.1 and 3.2 produced run-to-run nondeterminism in batched prefill before they were fixed. 3.4 to 3.6 cover a second, rarer failure that only `Qwen3-4B-Q4_K_M` prefill of a few hundred tokens shows.

### 3.1 Scoreboard set needs stall >= 2

An instruction that sets a read or write scoreboard must stall at least 2 cycles before a later instruction may wait on it. `SASS_STALL` raises the stall of any scoreboard-setting instruction to 2 on SM120. SM86 bytes are unchanged.

### 3.2 ALU-pipe dependent-issue latency is 5

Read from `ptxas 13.1 -arch=sm_120` schedules of dependent chains (ptxas packs a chain at its minimum legal distance):

| Producer -> consumer | `sm_86` | `sm_120` |
|---|---|---|
| FMA pipe -> FMA pipe (`FFMA`, `FMUL`, `FADD`, `IMAD`, `HFMA2`, ...) | 4 | 4 |
| FMA pipe <-> ALU pipe | 5 | 5 |
| ALU pipe -> ALU pipe (`IADD3`, `LOP3`, `SHF`, `ISETP`, `FMNMX`, `VIMNMX`, `F2FP`, `LEA`, ...) | 4 | **5** |
| `IMAD.WIDE` -> `LDG`/`STG` address | - | 5 |

The SM86 pack places a few dependent pairs closer than SM120 allows. `PAD120(st, n)` adds `n` stall cycles to the producer on SM120 only:

| Site | Pair | Pad |
|---|---|---|
| `kernels_prefill_sm86.asm` `k_causal_gqa_batch*` (vec4 loop, all four variants) | `FMUL R7` -> `FMNMX` (online-softmax max) | +1 |
| `kernels_prefill_sm86.asm` outf16 epilogue | `FMUL R23` -> `F2FP` | +1 |
| `kernels_prefill_sm86.asm` `k_rmsnorm_batch_outf16` | `IMAD.WIDE R22` -> `LDG` address | +3 |
| `q4k/kernels_q4k_sm86.asm` (10 sites) | `SHF`/`LOP3`/`IADD3`/`FFMA` -> ALU consumer | +1 |
| `q4k/kernels_q4k_dp4a_sm86.asm` (4 sites) | `IADD3` loop counters | +1 |
| `q4k/kernels_q4k_imma_sm86.inc` (bench-only `k_gemm_q4_k_imma_sm86`) | `LOP3` -> `IMMA.16832` A operand (ptxas: 7) | +1 |

The softmax pair was the root cause of nondeterminism: when `FMNMX` read the stale `R7`, the running max `m` changed, and the output moved by 1 ulp depending on timing. After padding, all 28 per-layer K/V cache hashes are bit-identical over 8 runs.

The sites came from a scratch checker that walks every fixed-latency RAW pair in `nvdisasm -b SM120` output, including branch edges, against the table above. The last 10 flags it reports are `IMAD.WIDE` pairs under mutually exclusive predicates (`P2`/`P3`, `P5`/`!P5`), which are false positives.

### 3.3 Two registers per thread are reserved

A kernel that uses `R0..R(n-1)` needs `REGISTER_COUNT >= n + 2` on SM120, or its top two registers read as zero. ptxas agrees: the `hello` kernel uses up to `R7` and ptxas sets `REG:10`. `gpu_qmd_to_v5` adds 2 to every v05 `REGISTER_COUNT` (capped at 255), so kernel sources keep their SM86 register counts.

### 3.4 `BAR.SYNC` needs `DEFER_BLOCKING`

ptxas 13.1 emits `bar.sync 0` as `BAR.SYNC.DEFER_BLOCKING 0x0` for both `sm_86` and `sm_120`: the pack's encoding plus high-word bit 16. The pack used the plain form, which `nvdisasm` decodes as `BAR.SYNC 0x0`. SM86 runs it correctly. On SM120, greedy 64-token runs of `Qwen3-4B-Q4_K_M` on a 25-sentence prompt (about 300 tokens) gave the wrong stream or Xid 13 in about 20% of runs. With the bit set it drops to about 5%. `S_BAR_SYNC` sets the bit on SM120 only.

### 3.5 HMMA operands need the HMMA's read scoreboard

On SM120 the K-quant `HMMA` tiles set read barrier 3, and the first operand reload of each group waits on it. This came from reading NVIDIA's SM100 register tables, as shipped in Mesa NAK (`src/nouveau/compiler/latencies/sm100/reg_war.csv`), as requiring it. That reading was wrong. Rows are writers and columns are readers (the `imad_wide_read_*` rows are all `none`), and the `hmma` reader column is `1` for every writer. The `1 & sb` cells sit under the `branch`, `dmma`, `decoupled` and `decoupled_agu` reader columns, which is the rule in 3.8. The waits stay. They did not change the failure rate in 3.4.

Checked and not a problem, all against ptxas sm_120 output:
- `ISETP` -> `@P BRA` at 13 cycles (ptxas uses as few as 8).
- `F2FP` -> `HMMA` operand at 7 or more cycles, and `LOP3` -> `IMMA` at 7 (the pad in 3.2 covers the one site below 7).
- No fixed-latency write lands on an `HMMA` operand within 36 cycles of the read.

### 3.6 The chained kernel's L1 invalidate lands after its first loads

What was left after 3.4 came from the Q6_K 64x64 GEMM (`k_gemm_q6_k_hmma_sm86`) reading stale L1 lines. Every QMD sets `INVALIDATE_SHADER_DATA_CACHE`. On SM120 that invalidate does not finish before a `DEPENDENT_QMD0` child's first CTAs issue loads. The GEMM's activation input `X` (`packed_f16_va`) is one buffer that the layer's GEMMs read with different contents: `rmsnorm` output for Q/K/V and gate/up, attention output for O, `swiglu` output for down. In `Qwen3-4B-Q4_K_M`, `attn_v` and `ffn_down` are Q6_K in half the layers. When the down GEMM starts, L1 can still hold `X` lines from the earlier GEMMs. The Q6_K tile loads `X` in its prologue, so it can hit those lines before the invalidate lands. One wrong token row then spreads through attention to every later token.

Repro: layer 0's FFN (`swiglu` + down GEMM, the down GEMM is Q6_K) re-run 40 times inside one prefill, PX hashed per 64x64 tile, 40 runs each:

| Variant | Bad runs |
|---|---|
| Unchanged (two 64x64 CTAs per SM possible) | 23/40 |
| `INVALIDATE_SHADER_DATA_CACHE` cleared on every QMD | 39/40 |
| `CCTL.IVALL` at the Q6_K kernel's entry | 1/40 |
| `NANOSLEEP 20 us` at the Q6_K kernel's entry | 1/40 |
| `X` loads `.STRONG.GPU` (skip L1) in the Q6_K tile only | 3/40 |
| `X` loads `.STRONG.GPU` in the Q4_K tile only | 19/40 |
| 64 KiB shared memory requested (one CTA per SM, the previous workaround) | 0/40 |
| **`CCTL.IVALL` at every K-quant prefill GEMM's entry (this fix)** | **0/40** |

Ruled out on the same repro: `DEPENDENT_QMD0_ACTION` `INVALIDATE_COPY_SCHEDULE` (24/40), `DEPENDENT_QMD0_PREFETCH` off (23/40), `CWD_MEMBAR_TASK_CHASING_ENABLE` (24/40), `LATCH_ACQUIRE_INVALIDATE_*` (16/40), `MEMBAR.SC.GPU` before the `swiglu` exit (17/40), and a 20 us sleep at the `swiglu` entry (19/40, so the child does not start before its parent ends). Also the QMD settings CUDA 13.1 itself writes for chained CUDA-graph nodes on this GPU (captured from its pushbuffer): all four `INVALIDATE_TEXTURE_*`/`SHADER_DATA` bits (18/40), plus `REQUIRE_SCHEDULING_PCAS` (21/40), plus `CWD_MEMBAR_TASK_CHASING_ENABLE` and `SELF_COPY_ON_COMPLETION` (23/40), each without the fix below. 20 and 32 KiB of shared memory with two CTAs per SM still fail (16/40, 21/40), so this is not a shared-memory overrun. Earlier, on the 160-run test: `QMD_GROUP_ID` `0x1f`, `CWD_MEMBAR_TYPE` `L1_SYSMEMBAR`, `HOLD_CTA_LAUNCH_UNTIL_PARENT_LATCH_ACQUIRE_AND_CTA_COMPLETE`, `REGISTER_COUNT`, `BARRIER_COUNT`, and the static latency and scoreboard checks. Why the 64 KiB request also hid it is not proven. A likely reason is that a CTA needing most of the SM's shared memory launches later, after the invalidate.

Fix (SM120 builds only): `EMIT_GEMM_64x64_COMMON_SETUP` starts with `CCTL.IVALL`, the instruction ptxas and Mesa NAK emit for a gpu-scope acquire. The PTX ISA leaves this invalidate to the driver ("The driver must invalidate global L1 cache lines between dependent grids", `ld` cache operators). It covers the Q4_K and Q6_K 64x64 and 64x128 tiles. The one-CTA-per-SM request is gone. pp512 costs about 1% (same session, two runs each: `Qwen3-0.6B-Q4_K_M` 54.2k vs 54.9k, `Qwen3-4B-Q4_K_M` 17.12k vs 17.27k tok/s), likely because each new CTA also drops the L1 lines a co-resident CTA is using. tg128 does not change. Other kernels that read a reused buffer early could hit the same race; none has shown it.

The Xid 13s all reported the same `ESR_PC` words (`0x1c81fb60`, `0x1174`), which are not a code address. None occurred with the fix in 480 runs.

### 3.7 Stores read their registers after `BAR.SYNC` lets the warp go

With 3.6 in place, `Qwen3-4B-Q4_K_M` still raised a rare Xid 13 (`Out Of Range Address`, `SM Global Exception` / `Warp Exception`): about 1 in 150 prefills of a one-chunk 429-token prompt, and 1 in 780 of the two-chunk 55-sentence prompt. The `0x728`/`0x72c` words dmesg prints are report masks, not a PC: `test_hello` with a forced fault prints the same values. The fault PC came from an RM debugger object (class `0x83de`, allocated under the device with the compute channel as target, the same path tinygrad's `ops_nv.py` uses). With it present GSP holds the faulting context instead of recovering it, and `NV83DE_CTRL_CMD_DEBUG_READ_SINGLE_SM_ERROR_STATE` returns each SM's warp ESR, ESR address and PC. Every fault was a shared-memory `STS` in `EMIT_GEMM_64x64_EPILOGUE`, its address register holding the low half of `state_va`.

The epilogue issues 32 `STS [R12..R15 + off], R6x..R9x` without a read scoreboard, then `BAR.SYNC`, then `S_MOV_C0` loads `Y_va` and `state_va` into `R12..R15`. On SM86 an `STS` has read its operands by the time the barrier releases. On SM120 a store reads its address and data registers when the memory pipe serves it, which can be after the barrier and after the `LDC` that overwrites them. The same rule is behind 3.5: an operand read needs the reader's read scoreboard, not a fixed stall.

Repro: one-chunk 429-token prompt, one prefill per turn, 1,000 turns per process, 4-6 processes, Xid counted from dmesg:

| Variant | Faults / prefills |
|---|---|
| Unchanged | ~1/150 |
| Stall floor 6 on the whole kernel | 2/2,591 |
| Stall floor 11 on the whole kernel | 0/4,000 |
| Stall floor 11 on the main loop only | 4/986 |
| Stall floor 11 on the setup only | 4/970 |
| Stall floor 11 on the epilogue only | 3/2,415 |
| **`STS` set read scoreboard 4, `BAR.SYNC` waits on it (this fix)** | **0/6,000** |

A fixed stall does not bound when the memory pipe serves a store. The whole-kernel floor likely passes because it slows issue enough to keep the pipe's queue short; not proven.

Fix (SM120 builds only): the 32 epilogue `STS` set read scoreboard 4 (`CTRL_RD`) and the following `BAR.SYNC` waits on it. It covers the Q4_K and Q6_K 64x64 and 64x128 tiles. The SM86 `.rodata` is byte-identical before and after. On the two-chunk 779-token prompt (55 sentences) it gives 0 faults in 8,000 prefills, all the same token, where about 10 were expected before. The section 5 suite passes unchanged, with the same benchmarks.

The same pattern elsewhere is 3.8.


### 3.8 Every decoupled read needs its barrier before the register is reused

3.7 is one case of a rule in `reg_war.csv`: any writer that overwrites a register a decoupled instruction still reads must first wait on that instruction's read scoreboard, or on its write scoreboard for a load. Decoupled means what Mesa's `sm120_instr_latencies.rs` classes as decoupled: loads and stores, `SHFL`, `MUFU`, the `F2F`/`F2I`/`I2F` conversions, `LDC`, `ATOM` and a few more. The same wait covers a write to a register a pending load will write. `audit_sass.py --sm120` now checks this over every path of every kernel, including loop back edges. On `ff77aaf`, before the 3.7 fix, it flags 35 of the 62 dense-pack kernels and prints 2,748 reader, writer and register triples, including all 32 epilogue `STS` of each K-quant GEMM. The common shapes:

- `STS` then `BAR.SYNC`, then a reload of the address or data register: the block reductions in `k_rmsnorm*`, the fused RMSNorm prologue, `k_argmax_p1`, the 4-warp matvec tails, `k_sample_candidates`, and the KV tile stores in `k_causal_gqa_batch*`.
- `STS` or `STG` data reused by the next block of work: the `k_causal_gqa_hmma_batch*` Q8_0 quantizer, warp 1's K/V stores in `k_fused_qk_rope_gqa*`, `k_rmsnorm_q8_1`'s `out_xb` store.
- A load address reused before the load is waited: the `pos`/`cos` loads in `k_fused_qk_rope_gqa*` and the `cos`/`sin` loads in `k_qk_norm_rope_kv_batch*`.
- A pending load's destination overwritten: `R14` in `k_matvec_q4_k_indexed` and `k_matvec_q6_k_indexed`, which the index load writes and the constant load after it overwrites.

Each site now sets a read barrier on the reader and waits on it at the first write, usually the `BAR.SYNC` that already follows. `sass_sm86.inc` adds `RB120(bar)` and `WB120(mask)`, which are the barrier and the wait on SM120 and expand to "no barrier" (7) and "no wait" (0) on SM86, so the SM86 dense and q4k packs stay byte-identical. Where the checker flagged a pair that a predicate rules out (a predicated prefetch whose loop exits on the same predicate, the fast and general paths of `k_rmsnorm`), the fix is a wait on a barrier that is idle on that path, so the audit needs no allowlist. Six write-after-write pairs in the Q8_0 `IMMA` kernels are left: two predicated loads into one register under `P2` (`tid < 64`) and `P3` (`128 <= tid < 192`), which never both hold. The audit does not check that class.

None of these sites is tied to a fault seen here. With the changes, `Qwen3-4B-Q4_K_M` gives 0 faults in 4,000 prefills of the 429-token prompt and 4,000 of the 779-token prompt, one token throughout, and the section 5 suite gives the same output hashes as before on every determinism and repeat prompt. pp512 and tg128 do not change (three interleaved rounds, all within 0.2%).

---

## 4. QMD v05_00 Design

- `tools/qmd/gen_qmd_v5_table.py` generates `qmd_v5_table.inc` from NVIDIA `open-gpu-doc` `clc6c0qmd.h` (v03_00) and `clcec0qmd.h` (v05_00). Each row moves one field, with its shift (program address `>>4`, cbuf address `>>6`, shared memory `>>7`, local memory `>>4`).
- Callers keep authoring v03_00. `gpu_qmd_to_v5(src, dst, delta)` writes a 384 B v05 shadow, sets `QMD_MAJOR_VERSION=5`, `QMD_TYPE=GRID_CTA` and the register reserve. It adds `delta` to `DEPENDENT_QMD0_POINTER` so a v03 chain maps onto a shadow chain.
- `gpu_model.asm` keeps a v05 shadow of every packed chain at a 512 B stride (`GMOD_CHAIN5_VA`). `chain_to_v5` rewrites it after each bake, and `build_pushbuf*` launch the shadow root. Off Blackwell both are no-ops.
- `test_hello` and `q4k/test_q4k_bench` convert their own launches the same way.
- Dependent-QMD chaining matches tinygrad's Blackwell path (`DEPENDENT_QMD0` with `SCHEDULE` + prefetch). The `CWD_MEMBAR` enums are identical in v03 and v05.

---

## 5. Build & Verification Commands

```sh
cd 00-engine
make TARGET=nvidia-gb20x                      # asm-llm-gpu-os fails on NASM 3.01, see below
make -C kernels/sm86/dense test-hello SASS_DEFINES=-DSASS_SM120
make -C kernels/sm86/dense/q4k SASS_DEFINES=-DSASS_SM120
kernels/sm86/dense/q4k/build/test_q4k_bench --gpu 0 --test-only --gguf Qwen3-4B-Q4_K_M.gguf
make -C kernels/sm86/dense test-prefill-repeat SASS_DEFINES=-DSASS_SM120 MODEL=Qwen3-4B-Q4_K_M.gguf  # smoke test for 3.4-3.7, ~80 s
cd kernels/sm86/dense
python3 verify_gguf.py Qwen3-0.6B-Q8_0.gguf <llama.cpp>/build/bin --engine ../../../bin/asm-llm-gpu --long
python3 verify_gguf.py Qwen3-0.6B-Q8_0.gguf <llama.cpp>/build/bin --engine ../../../bin/asm-llm-gpu --only sampling
python3 verify_gguf.py Qwen3-0.6B-Q8_0.gguf <llama.cpp>/build/bin --engine ../../../bin/asm-llm-gpu --only warp
objcopy -O binary --only-section=.rodata build/kernels_sm86.o /tmp/pack.bin
nvdisasm -b SM120 -raw /tmp/pack.bin > /dev/null
python3 audit_sass.py build/kernels_sm86.o build/asm-llm-gpu --sm120
python3 audit_sass.py q4k/build/kernels_q4k_sm86.o q4k/build/test_q4k_bench --sm120
```

`verify_gguf.py` now accepts both one and two newlines after the echoed `llama-cli` prompt. llama.cpp `45b8962` prints one, and the old split raised `IndexError`.

### Live RTX 5090 Results

- **Static binaries:** `asm-llm-gpu`, `asm-llm-server`, `llm-asm`, `multi-arch`, `qwen35`: no `INTERP`, `GNU_STACK` `RW`. `asm-llm-gpu-os` does not build on NASM 3.01 (`pid1_gpu_os.asm:2398: indirect address displacements cannot be RIP-relative`), the same error `PORTING_SM89.md` records on NASM 2.16. Not caused by this port.
- **`nvdisasm -b SM120`:** 0 errors over the dense pack (16,864 slots). `audit_sass.py --sm120`: 62 dense and 15 q4k kernels, zero illegal stall/yield slots, zero XU write-barrier reuses, zero late register reads. `tools/sass-toolchain/sass.py` does not know SM120 yet, so `make verify-sass TARGET=nvidia-gb20x` is not available.
- **`test_hello`:** 256/256 threads and the DMA roundtrip pass.
- **`q4k/test_q4k_bench --test-only`:** 33/33 pass against the FP64 CPU reference (25 synthetic, 8 real `Qwen3-4B-Q4_K_M` tensors). Decode GEMV errors match the RTX 3090 table in `q4k/README.md` (for example `k_matvec_q4_k` `max_abs` `0.000019` / `0.000031`).
- **`verify_gguf.py` on `Qwen3-0.6B-Q8_0`** (llama.cpp `45b8962` CPU build as reference): token parity with `llama-tokenize` (7 prompts); `"The capital of France is **Paris**."` token-identical to `llama-cli` in all four modes (`--kv-fp16`/`--kv-fp32`, batched/`--pp-serial`); incremental chat 3/3; needle at 4,115 and 8,210 tokens; seeded sampling; warp greedy prefix 32/32. 0 Xid.
- **`verify_gguf.py` on Q4_K_M:** `Qwen3-0.6B-Q4_K_M` passes parity, incremental, both needles and sampling. Its warp check stops at a greedy prefix below 32. `Qwen3-4B-Q4_K_M` passes sampling, and its batched parity check fails at token 5 (`Paris.` vs `**Paris**.`; `--pp-serial` matches). Across the five Q4_K splits from `llama-cli` (parity and warp prompts, batched and serial), the engine's token is llama.cpp's top-1 or top-2, with the top two 0.10 to 0.69 nats apart. In 4 of the 5 the engine picks `llama-server`'s top-1, which there disagrees with `llama-cli`: llama.cpp's batched and token-by-token paths split at the same token.
- **Determinism:** greedy token IDs over 64 tokens, `--kv-fp16`, on four prompts: the short and primes prompts from `kernels/sm86/dense/README.md`, a 41-token CPU-pipeline prompt, and a 779-token prompt (55 sentences; prefill chunks of 512 + 267). 10/10 batched + 2/2 `--pp-serial` runs identical on `Qwen3-0.6B-Q8_0`, `Qwen3-0.6B-Q4_K_M` and `Qwen3-4B-Q4_K_M`. These four prompts never caught the 3.4/3.6 failure; the 25-sentence prompt does. With 3.4 to 3.6 in place, `Qwen3-4B-Q4_K_M` on the 19-, 25- and 55-sentence prompts gives one token stream in 160/160 runs each, 0 Xid.
- **Batched vs `--pp-serial`:** on 3 of those 4 prompts the greedy streams split at token 21, 0 and 26. At each split, llama.cpp's own top two candidates are 0.13, 0.03 and 0.02 nats apart, and batched picks llama's top-1 in 2 of 3. At the token-21 split, llama.cpp's CPU backend picks the batched token and its CUDA backend picks the serial one. These are near-ties between Q8 activations and FP32, not an SM120 fault. Not checked on an RTX 3090.
- **Against llama.cpp CUDA:** the `verify_gguf.py` parity and warp checks also pass with the `build-cuda` llama.cpp tools.

### Benchmarks

`asm-llm-gpu --kv-fp16 --bench-pp 512 --bench-tg 128`, median of three runs (they agree within 0.7%). Reference: llama.cpp `45b8962` CUDA build (`-DCMAKE_CUDA_ARCHITECTURES=120`), `llama-bench -ngl 99 -p 512 -n 128 -r 3`, same GPU.

| Model | `asm-llm-gpu` pp512 | llama.cpp pp512 | `asm-llm-gpu` tg128 | llama.cpp tg128 |
|---|---|---|---|---|
| `Qwen3-0.6B-Q8_0` | 63,206 | 68,518 ± 5,263 | 593.6 | 947.0 ± 2.2 |
| `Qwen3-0.6B-Q4_K_M` | 54,099 | 66,159 ± 5,882 | 487.0 | 1,024.0 ± 2.7 |
| `Qwen3-4B-Q4_K_M` | 17,109 | 22,785 ± 673 | 259.0 | 391.5 ± 0.5 |

On the RTX 3090 this engine beats llama.cpp CUDA. On the 5090 it reaches 75-92% of llama.cpp on pp512 and 47-66% on tg128. The pp512 gain over the first port (21k on 0.6B Q8_0) is host-side: v05 shadows built in cached memory (`773f55f`) and copied with 32-byte moves. The kernels are not tuned. Tile selectors and grid sizes still target 82 SMs (GB202 has 170), and the schedules are SM86 schedules with only the pads they need to be correct. The perf banner still reads "RTX 3090, pure SM86 SASS".

---

## 6. Remaining Work

1. Two untested ways to drop the `CCTL.IVALL` in 3.6: a latch pair (`ARRIVE_AT_LATCH_*` on the parent, `WAIT_ON_LATCH_*` + `LATCH_ACQUIRE_INVALIDATE_*` on the child, as CUDA programmatic dependent launch sets them), or ending the chain before the affected GEMMs and sending `INVALIDATE_SHADER_CACHES` from the pushbuffer, as NVK and tinygrad do.
1. `sass.py`: SM120 forms (URZ width, `BRA`, `VIMNMX`, `LDC`) and an SM120 latency model in `hazards.py`, so `make verify-sass TARGET=nvidia-gb20x` works.
2. `qwen35-moe` and `multi-arch` packs: same `SASS_DEFINES` route plus a latency audit.
3. Performance: retune tile selection and grids for 170 SMs, then profile decode against llama.cpp.
4. Bare-metal `baremetal/drivers/nvidia_gb20x/`: GSP-FMC boot, `0xCEC0`/`0xCAB5`, QMD v05_00.
