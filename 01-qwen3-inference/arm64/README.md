# Qwen3 token inference on ARMv8-A Linux

This single-threaded baseline runs greedy decoding on Q8_0 Qwen3
`.asmbin` v1 and v2 models with tied or separate output weights.
It takes pre-tokenized input and writes a single `GEN_TOKENS:` line to
stderr. It stops before either model EOS token. Text tokenization,
sampling and v3 models are outside this target. The optional Q4 build
also accepts Qwen3 v4 models with Q4_0 weights.

## Optional Q4_0 inference

Build with `Q4=1` for Qwen3 `.asmbin` v4. This build retains Q8_0 v1/v2
support. A v4 file needs FP16 scales. The build accepts Q4_0 for any
combination of QKV, O, gate/up and down projection groups and for a tied
embedding/LM head. Untied heads stay Q8_0. Each Q4_0 input width must be
a multiple of 64. Q4_K and Q1 are unsupported. The Q4 build uses
single-token projections and cannot be combined with tiled prefill.

```sh
python3 scripts/export_weights.py --model-dir "$MODEL_DIR" --quant q4_0 --out model.asmbin
make -C 01-qwen3-inference/arm64 Q4=1
01-qwen3-inference/arm64/build/q4/asm-llm -m model.asmbin --tokens 1,2 -n 8 --print-tokens
```

With `DOTPROD=1 Q4=1` the binary is in `build/dotprod/q4/`.
On an x86-64 host with the reference engine and cross tools described
below, run `make -C 01-qwen3-inference/arm64 Q4=1 test-q4`. It generates
four small models, compares all prefill logits and generated token IDs,
and checks invalid headers and tensor bounds.

## Run on 64-bit Raspberry Pi OS

Use GNU make and binutils. For a self-contained check, install Python 3
and NumPy, then run these commands from the repository root.

```sh
make -C shared/arm64 test
make -C 01-qwen3-inference/arm64 smoke
```

The smoke test builds two small synthetic models in a temporary directory
and checks 56 generated token IDs against recorded x86-64 results.
The original 32-wide heads cover a 40-token RMSNorm regression.
A 257-token prompt checks the last usable KV position and one-token overflow.
The second model uses Qwen3-0.6B's 16 query heads, 8 KV heads and
128 values per head with a reduced embedding, MLP and layer count.
Prompts of 32 and 65 tokens exercise prefill and subsequent decoding.
The x86-64 CI test below also verifies those reference IDs.

The same smoke run checks both EOS fields, CLI limits, malformed headers,
tensor and tokenizer bounds, and truncated files. An untied output matrix
must occupy a separate range from the input embedding.

### Native verification (2026-12-13)

Raspberry Pi 4 Model B Rev 1.2, Cortex-A72, Debian 13, Linux
6.18.65+rpt-rpi-v8 (aarch64), GNU binutils 2.44, Python 3.15.2 and
NumPy 2.5.5. The two commands above ran natively and reported

```text
ALL PURE-ASM MATH & SIMD KERNEL UNIT TESTS PASSED!
PASS: short input, large angles, Q8 rounding and FP32/FP16 scale edges
PASS prompt and generation bounds
PASS exact context and one-token overflow
PASS both EOS tokens
PASS malformed headers, tensor ranges, context and truncated files
PASS 7 prompts / 56 token IDs
```

`readelf -d 01-qwen3-inference/arm64/build/asm-llm` reported
`There is no dynamic section in this file.`

To run your own model, use

```sh
make -C 01-qwen3-inference/arm64
01-qwen3-inference/arm64/build/asm-llm -m model.asmbin --tokens 1,2 -n 8 --print-tokens
```

Supply a comma-separated list of 1–8192 unsigned decimal IDs and a
generation limit of 1–8192. The prompt length plus the limit minus one
must fit the model context. Invalid input or a load failure exits with
status 2. The loader maps the model read-only and sizes the KV cache
for the requested context. Keep the model file unchanged while in use.

## Optional Arm DotProd build

On AArch64 Linux with `asimddp` in `/proc/cpuinfo`, use `DOTPROD=1` to
compute the Q8_0 integer dot products with `SDOT`. The FP32 accumulation
order stays the same for both FP16 and FP32 weight scales.

```sh
make -C shared/arm64 DOTPROD=1 test
make -C 01-qwen3-inference/arm64 DOTPROD=1 smoke
01-qwen3-inference/arm64/build/dotprod/asm-llm -m model.asmbin --tokens 1,2 -n 8 --print-tokens
```

The choice is made at build time. The DotProd binary will fault on CPUs
without the extension. The default `build/asm-llm` still targets ARMv8-A
and works on Cortex-A72. Both builds can coexist. For the x86-64 tests
below, adding `DOTPROD=1` to the ARM64 make command selects QEMU's
`-cpu max` instead of `-cpu cortex-a72`.

## Compare with x86-64 on Linux

Use an x86-64 host with NASM, GNU make, AArch64 binutils, qemu-user,
Python 3 and NumPy. Run these commands from the repository root.

```sh
make inference
python3 scripts/test_export.py --work build/export-test --engine build/asm-llm
make -C 01-qwen3-inference/arm64 test
readelf -d 01-qwen3-inference/arm64/build/asm-llm
```

The default cross runner is `qemu-aarch64 -cpu cortex-a72`. The test
compares each generated token ID with the local x86-64 build using
synthetic models. For a 17-token prompt it compares all 151,936 FP32
prefill logits byte for byte against the default x86-64 AVX2/FMA build
on three fixtures (FP32 scales, 128-wide heads and the four-layer model).
The test links the same objects with a wrapper that writes the scores
before greedy selection. Only the test executable includes this wrapper.

It also checks early EOS, malformed headers, tensor
and tokenizer bounds, and invalid command-line inputs. These fixtures
require no model downloads.
