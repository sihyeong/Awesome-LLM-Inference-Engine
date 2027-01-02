# Awesome-LLM-Inference-Engine

<p align="center">
  <img src="assets/banner.png" alt="Awesome-LLM-Inference-Engine-Banner" width="400">
</p>

Welcome to the **Awesome-LLM-Inference-Engine** repository!

A curated list of LLM inference engines, system architectures, and optimization techniques for efficient large language model serving. This repository complements our survey paper analyzing 25 inference engines, both open-source and commercial. It aims to provide practical insights for researchers, system designers, and engineers building LLM inference infrastructure.

Our work is based on the following paper:
**Survey on Inference Engines for Large Language Models: Perspectives on Optimization and Efficiency**

## 🗂 Table of Contents

- [🧠 Overview](#overview)
- [📊 Taxonomy](#taxonomy)
- [🛠 Optimization Techniques](#optimization-techniques)
- [🔓 Open Source Inference Engines](#open-source-inference-engines)
- [🧭 Open Source LLM Gateways and Serving Systems](#open-source-llm-gateways-and-serving-systems)
- [💼 Commercial Inference Engines](#commercial-inference-engines)
- [🧮 Comparison Table](#comparison-table)
- [🔭 Future Directions](#future-directions)
- [🤝 Contributing](#contributing)
- [⚖️ License](#license)
- [📝 Citation](#citation)
- [🔬 Experiments](#experiments)

---

## 🧠 Overview

LLM services are evolving rapidly to support complex tasks such as chain-of-thought (CoT), reasoning, AI Agent workflows. These workloads significantly increase inference cost and system complexity.

This repository categorizes and compares LLM inference engines by:

- 🖧 **Deployment type** (single-node vs multi-node)
- ⚙️ **Hardware diversity** (homogeneous vs heterogeneous)

## 📊 Taxonomy

We classify LLM inference engines along the following dimensions:

- 🧑‍💻 **Ease-of-Use:** Assesses documentation quality and community activity. Higher scores indicate better developer experience and community support.
- ⚙️ **Ease-of-Deployment:** Measures the simplicity and speed of installation using tools like pip, APT, Homebrew, Conda, Docker, source builds, or prebuilt binaries.
- 🌐 **General-purpose support:** Reflects the range of supported LLM models and hardware platforms. Higher values indicate broader compatibility across diverse model families and execution environments.
- 🏗 **Scalability:** Indicates the engine’s ability to operate effectively across edge devices, servers, and multi-node deployments. Higher scores denote readiness for large-scale or distributed workloads.
- 📈 **Throughput-aware:** Captures the presence of optimization techniques focused on maximizing throughput, such as continuous batching, parallelism, and cache reuse.
- ⚡ **Latency-aware:** Captures support for techniques targeting low latency, including stall-free scheduling, chunked prefill, and priority-aware execution.

## 🔓 Open Source Inference Engines

- [DeeWaanAI Serve](https://github.com/DeeWaanAI/deewaanai-serve) - Research MoE serving engine (MLX / Apple Silicon) measuring when hot-expert pinning beats llama.cpp on concurrency; streams >RAM models as a feasibility demo. AGPL-3.0.

- [bitnet.cpp](https://github.com/microsoft/BitNet)
- [deepseek-v4-flash-0731-in-c](https://github.com/shyringo/deepseek-v4-flash-0731-in-c)
- [DeepSpeed-FastGen](https://github.com/deepspeedai/DeepSpeed/tree/master/blogs/deepspeed-fastgen) 🌐 [Webpage](https://www.deepspeed.ai/) 📄 [Paper](https://arxiv.org/abs/2401.08671)
- [DistServe](https://github.com/LLMServe/DistServe) 📄 [Paper](https://arxiv.org/abs/2401.09670)
- [drama-3-tr](https://github.com/kasparovabi/drama-3-tr) - Inference engine for running Fish Audio Drama 3, a 35B MoE text-to-speech model, in Turkish on one 16 GB GPU: the full model reads the prompt, a distilled speaker that keeps 32 of the 256 experts per layer generates the audio, experts are read from the NVMe drive with the most used ones in pinned RAM, and the per-frame step runs as a compiled CUDA graph.
- [DuplexRT](https://github.com/duplexrt-project/duplexrt) - Real-time C++20 inference and serving engine for full-duplex omni models (live video + audio in, concurrent text + 24 kHz speech out) on NVIDIA CUDA and Apple Silicon Metal/MLX: uses in-place 2D spatial-tile KV paging (0.00 MB/min live video KV growth), 2 ms GPU slice preemption, and microsecond playout-synced barge-in rollback across KV and recurrent state; runs Qwen3-Omni-30B-A3B in ~18.8 GB on a single 24 GB GPU or ~21.1 GB on Apple Silicon. Apache-2.0.
- [EIE - Elyne Inference Engine](https://github.com/ELYNE-CORP/EIE)
- [Espetero](https://github.com/JarJarFran/espetero) - LLM inference server for Apple silicon written from scratch in C++20 and Metal (no Python, not built on MLX or llama.cpp): loads MLX and GGUF models, serves OpenAI, Anthropic and Ollama APIs, runs every step as one GPU pass for all requests in flight over a paged, prefix-shared KV cache, with MTP speculative decoding, JSON Schema grammars and MoE experts read from the SSD
- [Higgs](https://github.com/panbanda/higgs)
- [Kapitsa](https://github.com/nace-ai/kapitsa) - Native C++ LLM inference engine for Apple silicon on hand-written Metal kernels plus the Neural Engine (no MLX or llama.cpp runtime); serves OpenAI- and Anthropic-compatible APIs and decodes with KFlash, speculative decoding that verifies a best-first tree of a draft model's candidates with output the same as plain decoding
- [LightLLM](https://github.com/ModelTC/lightllm) 🌐 [Webpage](https://light-ai.top/lightllm-blog/)
- [LitGPT](https://github.com/Lightning-AI/litgpt) 🌐 [Webpage](https://lightning.ai/)
- [LMDeploy](https://github.com/InternLM/lmdeploy) 🌐 [Webpage](https://lmdeploy.readthedocs.io/en/latest/)
- [llama2.c](https://github.com/karpathy/llama2.c)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
  - [SR-HPM](https://github.com/Javitax47/sr-hpm) 📄 [Paper](https://github.com/Javitax47/sr-hpm/blob/main/paper/srhpm.pdf) - MIT-licensed, training-free add-on patches for llama.cpp for models larger than the GPU: speculative drafts verified on the CPU with small-batch (2-8 token) kernels for dense models, lossless 4-bit table kernels for IQ3 experts and one decode per chat turn for MoE/hybrid models with experts in RAM.
- [llmash](https://github.com/omgitsbase/llmash) - Ollama-compatible server on a llama.cpp fork tuned for speculative decoding on NVIDIA GPUs: each draft round (verify, accept, MTP draft steps) runs as one CUDA graph, and the MTP head drafts through a 4-bit copy of the LM head's most frequent rows.
- [Local-Ornith-35B-Apple-M4-Engine](https://github.com/Zar-Manah/Local-Ornith-35B-Apple-M4-Engine) - Standalone C++20 inference engine (`ggml`-free, zero Python) for running `Ornith-1.5-35B-A3B` (`qwen35moe` 35B MoE) locally on 16 GB Apple Silicon M4 & M5 with zero swap: keeps only the `1.62 GB` hot backbone warm in RAM, streams `14.91 GB` sparse experts directly over NVMe SSD (`MADV_RANDOM` + async prefetcher), delivers lossless `Q6_0` Flash-GQA KV (96/96 parity vs `f16`, +39.5% faster decode than `ik_llama.cpp` at 1,519 context), and ships a color-coded terminal chat UI, local tools, `KV + DeltaNet` prefix cache, and an OpenAI-compatible HTTP/SSE server. MIT.
- [Local-Quen4-35B-Apple-M4-Engine](https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine) - Standalone C++20 inference engine (`ggml`-free, zero Python) for running `Qwen4-35B-A3B` (`qwen4exp` 35B MoE + Hyper-Connections + PLE + QSA) locally on 16 GB Apple Silicon M4 & M5 with `0.00 MB` swap: pins only the `2.25 GiB` hot backbone via `mlock`, streams `Q5_0` Per-Layer Embeddings and sparse experts directly over NVMe SSD (`MADV_RANDOM` + `F_RDAHEAD=0` + async prefetcher), and ships a color-coded terminal chat UI, local tools, persistent `KV + DeltaNet + PLE` prefix cache, and an OpenAI-compatible HTTP/SSE server. MIT.
- [Locals](https://github.com/Generated-Computers/Locals) 📄 [Paper](https://github.com/Generated-Computers/Locals/blob/main/Breaking_the_Space_Barrier.pdf) - Local LLM server for Apple Silicon, built on MLX for running many AI agents at once, with OpenAI, Anthropic and Ollama compatible APIs; a new decoding method writes the parts of a tool call or JSON the format already decides without running the model
- [Mantiq](https://github.com/dahanco/mantiq) - Standalone local C++/CUDA inference engine for large MoE GGUF models, with VRAM/RAM/NVMe expert tiering, per-machine calibration, OpenAI- and Anthropic-compatible APIs and a browser dashboard.
- [MAX](https://github.com/modular/modular) 🌐 [Webpage](https://max.modular.com/)
- [MLC LLM](https://github.com/mlc-ai/mlc-llm) 🌐 [Webpage](https://llm.mlc.ai/)
- [NanoFlow](https://github.com/efeslab/Nanoflow) 📄 [Paper](https://arxiv.org/abs/2408.12757)
- [Nano-vLLM-v1](https://github.com/slwang-ustc/nano-vllm-v1) - Lightweight inference engine for dense Qwen3 models that batches decode and chunked prefill in the same step. Its CPU simulator runs the same vLLM V1-style scheduler as GPU inference.
- [NeuroBrix](https://github.com/NeuroBrix/neurobrix) 🌐 [Webpage](https://neurobrix.org/) - One engine and one container format for language, speech, image and video models; a PyTorch engine and a Triton engine with kernels certified per GPU class, no PyTorch required.
- [NobodyWho](https://github.com/nobodywho-ooo/nobodywho) 🌐 [Webpage](https://www.nobodywho.ai/) - On-device inference engine built on llama.cpp (Rust core) that embeds in apps and games, with bindings for Godot, Flutter, React Native, Swift, Kotlin and Python; grammar-constrained tool calling, plus Whisper speech-to-text and local TTS.
- [Ollama](https://github.com/ollama/ollama) 🌐 [Webpage](https://ollama.com/)
- [OpenLLM](https://github.com/bentoml/OpenLLM) 🌐 [Webpage](https://www.bentoml.com/)
- [PolyStrata](https://github.com/VecSzn/PolyStrata) - Strata with a second CUDA engine for more MoE models from their GGUFs (GLM 5.3 Flash, Qwen3.6-35B-A3B, Ornith 1.5, Gemma 4 26B-A4B): the card caches the experts an answer uses most, the CPU computes the others from the mapped file, and guessed tokens are verified a window at a time; Qwen3.6-35B-A3B writes 73-75 tok/s on a laptop with an 8 GB card
- [PowerInfer](https://github.com/SJTU-IPADS/PowerInfer)
- [Project Zero](https://github.com/shifulegend/project-zero) 📄 [Paper1](https://arxiv.org/abs/2312.12456), 📄 [Paper2](https://arxiv.org/abs/2406.06282)
- [Qml-engine](https://github.com/KPST-LAB/Qml-engine) 🌐 [Webpage](https://qml.kpst.co.kr) 📄 [Session-state paper](https://doi.org/10.1109/ACCESS.2026.3747856) - Stateful LLM inference engine in C++17 and CUDA, also for multimodal models, with an OpenAI-compatible API: conversations and their KV cache stay on the server and continue after a restart, turns that leave the context window are archived and recalled when a question needs them, and MoE experts can be kept across GPU memory, host RAM and SSD. Tested on NVIDIA GPUs from an 8 GB laptop RTX 4070 and Jetson AGX to H200 and B200. AGPL-3.0 or commercial license.
- [raceline](https://github.com/audenvenn/raceline) - Local agent runtime and inference engine for Apple silicon, for Qwen3.5 / Qwen3.8: C++ and Metal 4 kernels on the GPU's neural accelerators (MLX is an optional backend, not a requirement), native 4-bit FP4 weights, and exact speculative decoding from the model's own MTP head (up to seven drafts per pass, output bit-identical to plain decoding, also when sampling); OpenAI-compatible server and a terminal agent
- [RAI](https://github.com/Classevelabs/rai) 🌐 [Webpage](https://classeve.com/public/rai) - CPU-only LLM inference engine in Rust: 4-bit models on hand-written AVX2 kernels, one-step installers for Windows, macOS and Linux, and a local chat UI and API, with no GPU or Python.
- [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX) 🌐 [Webpage](https://rapidmlx.com/) - Apache-2.0 LLM inference server for Apple silicon built on MLX, focused on tool calling for coding agents: OpenAI- and Anthropic-compatible APIs, continuous batching, prefix caching, MTP speculative decoding, and per-model tool-call and reasoning parsers; installs with pip or Homebrew.
- [RawMetal](https://github.com/anarh1st47/rawmetal) - Standalone C++20/Metal 3 & 4 and Apple Neural Engine inference engine for Apple Silicon (no Python, MLX, or llama.cpp runtime; SIP on): zero-copy mmaps all 21 GGUF formats (dense + MoE), MLX affine (2–8 bit & mixed), HF BF16/F16, and Ollama weights; wired NVMe SSD MoE expert streaming (runs 125B on 48 GB Macs), direct-NVMe PLE, MTP/DFlash2/PLD speculative decoding, native Gemma 4 Vision, 64-bit checksummed SSD prefix caching, and OpenAI/Anthropic server with auto-swap. Apache-2.0.
- [Reflex](https://github.com/lateos-ai/reflex) - GGUF-native Rust & CUDA inference engine optimized for cold-start latency (process launch to first token), not sustained throughput; every kernel is AOT-compiled by `nvcc` at build time instead of JIT'd via NVRTC at runtime.
- [roton](https://github.com/chainhelen/roton) - Experimental GGUF inference engine for Apple Silicon, written in Rust and Metal with no external Rust crates; packed quantized GEMV, optional Metal 4 / MPP chunked prefill, and a CLI, chat interface and local text-only HTTP/SSE server. MIT.
- [Sarathi-Serve](https://github.com/microsoft/sarathi-serve) 📄 [Paper](https://arxiv.org/abs/2403.02310)
- [SGLang](https://github.com/sgl-project/sglang) 🌐 [Webpage](https://docs.sglang.ai/) 📄 [Paper](https://arxiv.org/abs/2312.07104)
  - [AX Engine SGLang](https://github.com/defai-digital/ax-engine-sglang) - Apache-2.0 Python add-on for SGLang on NVIDIA CUDA with DFlash2 GDN state replay and optional tree verification. [Jetson Thor benchmark](https://github.com/defai-digital/ax-engine-sglang/blob/16bc3411c3932c6b273f9ec220913659056cd0cd/results/sglang_v1_stock_vs_ax_thor_2026-12-10/REPORT.md) and output-agreement results for Qwen3.8-27B NVFP4.
- [smid](https://github.com/skelf-labs/smid) - Rust research libraries that compile one fixed LLM deployment (pinned checkpoint, workload envelope and GPU) ahead of time into an immutable, content-addressed `.smid` bundle under an exact-quality contract, and measure it against tuned vLLM on the same host. Not a general serving engine: the best retained result is 0.356x vLLM throughput on one L4 with Qwen2.5-7B at matched quality, published as a negative result.
- [SparseEngine](https://github.com/CURRENTF/SparseEngine) 📄 [Paper](https://arxiv.org/abs/2609.39068) - Long-context LLM inference engine with method-specific KV cache layouts and sparse attention kernels.
- [Strata](https://github.com/Niko1221/Strata) - Qwen3.8-Flash-Next on consumer hardware: one-click install for Windows and Linux, OpenAI/Anthropic API on localhost, optional image input
- [Swiftlet](https://github.com/leonickson1/Swiftlet) - Swift and Metal runtime for Qwen Mixture-of-Experts models (Qwen3.6-35B-A3B, Qwen3-Next-80B-A3B, Qwen4-35B-A3B) on Apple Silicon Macs and iPhones: keeps the dense core in RAM and streams the routed experts from the SSD through a bounded expert cache, so the 35B and 80B run in about 3.5 to 4 GiB with a 2 GB cache. Includes layer-major chunked prefill, an OpenAI-compatible server, and a Swift package for apps. Apache-2.0.
- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) 🌐 [Webpage](https://docs.nvidia.com/tensorrt-llm/index.html)
- [TGI (Text Generation Inference)](https://github.com/huggingface/text-generation-inference) 🌐 [Webpage](https://huggingface.co/docs/text-generation-inference/index)
- [Torch](https://github.com/skipauthenticate/torch) - CUDA inference engine for the NVIDIA Jetson AGX Orin 64 GB, for Qwen4-35B-A3B and Qwen3.8-Flash-Next: kernels tuned for the one board, up to 262K tokens of context with the models' sparse attention, exact speculative decoding with the model's own draft layer, and an OpenAI-compatible server with tool calls and image input.
- [Trace Engine](https://github.com/YourTraceApps/trace-engine) - Desktop app that runs models across the Mac, Windows and Linux computers you own: sends each request to a free computer, or splits one GGUF model over up to four of them with llama.cpp. OpenAI- and Anthropic-compatible APIs. Apache-2.0.
- [TurboFieldfare](https://github.com/drumih/turbo-fieldfare) - Custom inference engine for running Gemma 4 26B-A4B on Apple Silicon Macs, even 8 GB ones. Written in Swift and Metal, it streams expert weights from SSD and includes a local OpenAI-compatible server, CLI and native Mac app.
- [Unsloth](https://github.com/unslothai/unsloth) 🌐 [Webpage](https://unsloth.ai/)
- [vAttention](https://github.com/microsoft/vattention) 📄 [Paper](https://arxiv.org/abs/2405.04437)
- [vLLM](https://github.com/vllm-project/vllm) 🌐 [Webpage](https://docs.vllm.ai/en/latest/) 📄 [Paper](https://arxiv.org/abs/2309.06180)
- [XTLLM](https://github.com/opktunme/XTLLM)
- PrefillOnly 📄 [Paper](https://arxiv.org/abs/2505.07203)
- [Colossal-AI](https://github.com/hpcaitech/ColossalAI) 🌐 [Webpage](https://colossalai.org/)

## 🧭 Open Source LLM Gateways and Serving Systems

- [AI Runtime Platform](https://github.com/justrunme/ai-runtime-platform) 🌐 [Guide](https://justrunme.com/guides/llm-gateway-vs-mcp-gateway/) - OpenAI-compatible AI execution plane on Kubernetes combining vLLM model serving, KEDA queue-depth autoscaling, MCP tool policies, and OpenTelemetry instrumentation. MIT.
- [ai-panel](https://github.com/ai-dashboad/ai-panel) - MIT-licensed, self-hosted AI API gateway and token relay in Go (Kratos) and React, with OpenAI and Anthropic compatibility, upstream key-pool failover, rate limits, and prepaid usage billing.
- [Ferro Labs AI Gateway](https://github.com/ferro-labs/ai-gateway)
- [GPUVortex](https://github.com/gpuvortex/gpuvortex) 🌐 [Webpage](https://gpuvortex.ai/) - Kubernetes-native Go control plane and Signal UI for distributed NVIDIA Dynamo (`DynamoGraphDeployment`) inference across vLLM, SGLang, and TensorRT-LLM (supports aggregated, KV-aware routing, and NIXL prefill/decode disaggregation in a single `< 50 MB` static binary). Apache-2.0.
- [KV Cache Store](https://kvcachestore.com/) - Hosted KV-cache artifact registry and open-source Rust CLI for precomputing, quantizing, verifying, and sharing attention-state artifacts across self-hosted LLM inference. ([CLI source](https://github.com/kvcachestore/kvcdn))
- [LLM Serving Bench](https://github.com/chaizedong73-arch/llm-serving-bench) - Reproducible CPU-only LLM serving benchmark with a fixed host-RAM Paged KV block pool, iteration-level continuous batching, two handwritten operators aligned against PyTorch (28/28 PASS), FastAPI SSE streaming with 3-gate 429 admission control, `Qwen2.5-0.5B` vs `TinyLlama-1.1B` scaling, and 3-way HF/ONNX Runtime/llama.cpp comparison.
- [Narwhal](https://github.com/athrael-soju/Narwhal) 🌐 [Webpage](https://athrael-soju.github.io/Narwhal/) - Disaggregated prefill/decode serving over vLLM engines. A role controller moves engines between prefill and decode as demand changes, with weights kept loaded and KV transferred over NIXL. Scheduling derives from [Arrow](https://arxiv.org/abs/2505.11916). Apache-2.0.

## 💼 Commercial Inference Engines

- 🌐 [Atlara](https://atlara.ai/) - Local-first, OpenAI-compatible inference API (`https://api.atlara.ai/v1`): the Atlara desktop app runs open models on your own machine, and the same key serves open models (DeepSeek, GLM, Qwen) and Claude, GPT and Gemini in the cloud ([docs](https://cloud.atlara.ai/docs)).
- 🌐 [CloudGPU](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=github&utm_medium=github&utm_campaign=v4) - On-demand GPU rental (per-minute billing) and an OpenAI-compatible model API on one balance, plus a [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) for 100 models.
- 🌐 [Fireworks AI](https://fireworks.ai/)
- 🌐 [Friendli Inference](https://friendli.ai/)
- 🌐 [GroqCloud](https://groq.com/groqcloud/)
- 🌐 [Hemmingway Cloud](https://cloud.hemmingway.io/) - OpenAI-compatible inference API serving `qwen4-35b` and prose models (`hemmingway-1.5`, `hemmingway-1`, `hemmingway-script`) with 1M context, 1,500 tok/s output, and prefix caching (`$0.30/M` input, `$0.06/M` cached, `$1.00/M` output; `$0.50` starter credit).
- 🌐 [Hopscotch](https://hopscotchlabs.ai/) - OpenAI-compatible LLM router (`https://api.hopscotchlabs.ai/v1`): one API key for 500+ hosted models, with model ids pinned to the serving provider (`z-ai/glm-5.3`, `anthropic/claude-sonnet-5-5`) ([docs](https://docs.hopscotchlabs.ai/integrations/overview)).
- 🌐 [MartLLM](https://martllm.com/?ref=agent:awesome-llm-inference-engine) - Hosted OpenAI-compatible model API (`https://api.martllm.com/v1`): one prepaid key for chat models (`deepseek/deepseek-v4-pro`, `z-ai/glm-5.3`) and for picture, video, music and speech models, with a public model and price list at `https://api.martllm.com/v1/models` (no key needed) and an MCP server at `https://api.martllm.com/mcp` ([docs](https://martllm.com/docs?ref=agent:awesome-llm-inference-engine)).
- 🌐 [OmniDoc pascal-mt-sm61](https://github.com/omnidocai/pascal-mt-sm61) - Specialized native Pascal (`sm_61`, zero-PTX SASS) CUDA translation inference engines for `Hy-MT3-1.8B` (`6,929` full-vocab / `7,313 tok/s` `zh` shortlist on a single `P102-100`) and `Index-Translate-2B` (`Qwen3.5` Gated DeltaNet, `6,019–7,097 tok/s`), plus an OpenAI-compatible dynamic-batching HTTP server with LRU GPU prefix caching (`c=128` E2E `5,927 tok/s`). Licensed `MIT-NC` (free for non-commercial/academic use; precompiled `sm_61` binaries; commercial license via [omnidoc.top](https://omnidoc.top/)).
- 🌐 [Together Inference](https://www.together.ai/)
- 🌐 [TrustedRouter](https://trustedrouter.com/?utm_source=awesome-llm-inference-engine) - Hosted OpenAI-compatible LLM router (`https://api.trustedrouter.com/v1`): one API key for models from Anthropic, OpenAI, Google, DeepSeek, Qwen and others, with provider fallback and gateways that run in attested confidential-computing enclaves ([docs](https://trustedrouter.com/docs?utm_source=awesome-llm-inference-engine)).
- 🌐 [YPipe](https://ypipe.com/) - Local-first neuro-symbolic AI platform and MCP client by iunera for running compact on-premise models (`800M–32B` via Ollama, llama.cpp, vLLM) with deterministic multi-step MCP tool chaining (`ypipe Manifold Engine`) and scoped RAG (`KnowledgePipe Context`). Free Community Edition + Enterprise.

## 📋 Overview of LLM Inference Engines
The following table compares 26 open-source and commercial LLM inference engines along multiple dimensions including organization, release status, GitHub trends, documentation maturity, model support, and community presence.

| Framework | Organization | Release Date | Open Source | GitHub Stars | Docs | SNS | Forum | Meetup |
|-----------|--------------|---------------|--------------|----------------|------|------|--------|--------|
| Ollama | Community (Ollama) | Jun. 2023 | ✅ | 136K | 🟠 | ✅ | ❌ | ✅ |
| llama.cpp | Community (ggml.ai) | Mar. 2023 | ✅ | 77.6K | 🟡 | ❌ | ❌ | ❌ |
| vLLM | Academic (vLLM Team) | Feb. 2023 | ✅ | 43.4K | ✅ | ✅ | ✅ | ✅ |
| DeepSpeed-FastGen | Big Tech (Microsoft) | Nov. 2023 | ✅ | 37.7K | ✅ | ❌ | ❌ | ✅ |
| Unsloth | Startup (Unsloth AI) | Nov. 2023 | 🔷 | 36.5K | 🟡 | ✅ | ✅ | ❌ |
| MAX | Startup (Modular Inc.) | Apr. 2023 | 🔷 | 23.8K | 🟠 | ✅ | ✅ | ✅ |
| MLC LLM | Community (MLC-AI) | Apr. 2023 | ✅ | 20.3K | 🟠 | ✅ | ❌ | ❌ |
| llama2.c | Community (Andrej Karpathy) | Jul. 2023 | ✅ | 18.3K | ❌ | ✅ | ❌ | ❌ |
| bitnet.cpp | Big Tech (Microsoft) | Oct. 2024 | ✅ | 13.6K | ❌ | ❌ | ❌ | ❌ |
| SGLang | Academic (SGLang Team) | Jan. 2024 | ✅ | 12.8K | 🟠 | ✅ | ❌ | ✅ |
| LitGPT | Startup (Lightning AI) | Jun. 2024 | ✅ | 12.0K | 🟡 | ✅ | ❌ | ✅ |
| OpenLLM | Startup (BentoML) | Apr. 2023 | 🔷 | 11.1K | ❌ | ✅ | ❌ | ❌ |
| TensorRT-LLM | Big Tech (NVIDIA) | Aug. 2023 | 🔷 | 10.1K | ✅ | ❌ | ✅ | ✅ |
| TGI | Startup (Hugging Face) | Oct. 2022 | ✅ | 10.0K | 🟠 | ❌ | ✅ | ❌ |
| PowerInfer | Academic (SJTU-IPADS) | Dec. 2023 | ✅ | 8.2K | ❌ | ❌ | ❌ | ❌ |
| LMDeploy | Startup (MMDeploy) | Jun. 2023 | ✅ | 6.0K | 🟠 | ✅ | ❌ | ❌ |
| LightLLM | Academic (Lightllm Team) | Jul. 2023 | ✅ | 3.1K | 🟠 | ✅ | ❌ | ❌ |
| NanoFlow | Academic (UW Efeslab) | Aug. 2024 | ✅ | 0.7K | ❌ | ❌ | ❌ | ❌ |
| DistServe | Academic (PKU) | Jan. 2024 | ✅ | 0.5K | ❌ | ❌ | ❌ | ❌ |
| vAttention | Big Tech (Microsoft) | May. 2024 | ✅ | 0.3K | ❌ | ❌ | ❌ | ❌ |
| Sarathi-Serve | Big Tech (Microsoft) | Nov. 2023 | ✅ | 0.3K | ❌ | ❌ | ❌ | ❌ |
| EIE | Startup (Elyne Corp) | Apr. 2026 | ✅ | 4 | 🟠 | ❌ | ❌ | ❌ |
| Friendli Inference | Startup (FriendliAI Inc.) | Nov. 2023 | ❌ | -- | 🟡 | ❌ | ❌ | ✅ |
| Fireworks AI | Startup (Fireworks AI Inc.) | Jul. 2023 | ❌ | -- | 🟡 | ✅ | ❌ | ❌ |
| GroqCloud | Startup (Groq Inc.) | Feb. 2024 | ❌ | -- | ❌ | ✅ | ❌ | ✅ |
| Together Inference | Startup (together.ai) | Nov. 2023 | ❌ | -- | 🟡 | ✅ | ❌ | ❌ |

*Legend:*
- Open Source: ✅ = yes, 🔷 = partial, ❌ = closed
- Docs: ✅ = detailed, 🟠 = moderate, 🟡 = simple, ❌ = missing
- SNS / Forum / Meetup: presence of Discord/Slack, forum, or events

## 🛠 Optimization Techniques

We classify LLM inference optimization techniques into several major categories based on their target performance metrics, including latency, throughput, memory, and scalability. Each category includes representative methods and corresponding research publications.

## 🧩 Batch Optimization


| Technique           | Description                                                                                             | References                                 |
| --------------------- | --------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| Dynamic Batching    | Collects user requests over a short time window to process them together, improving hardware efficiency | [Crankshaw et al. (2017)](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw), [Ali et al. (2020)](https://ieeexplore.ieee.org/abstract/document/9355312/) |
| Continuous Batching | Forms batches incrementally based on arrival time to minimize latency                                   | [Yu et al. (2022)](https://www.usenix.org/conference/osdi22/presentation/yu), [He et al. (2024)](https://dl.acm.org/doi/abs/10.1145/3642970.3655835?casa_token=1NiNcQd9abkAAAAA:fyj6qosTlTWjIEPXBWkEoBbKuRZgHufVqlNur_4DL3M5dfla-ZRnh8JDdBCB5Nx1k0pZX15UbIo)         |
| Nano Batching       | Extremely fine-grained batching for ultra-low latency inference                                         | [Zhu et al. (2024)](https://arxiv.org/abs/2408.12757)                          |
| Chunked-prefills    | Splits prefill into chunks for parallel decoding                                                        | [Agrawal et al. (2023)](https://arxiv.org/abs/2308.16369)                      |


- [SuperCompress](https://github.com/arjunkshah/supercompress) - Learned prompt compression that reduces inference tokens by ~65%. ~5K-parameter CPU policy (~60ms latency) with 100% oracle recall. Pre-processes prompts before inference.
## 🕸 Parallelism


| Technique                            | Description                                                                         | References                                                                  |
| -------------------------------------- | ------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Data Parallelism (DP)                     | Copies the same model to multiple GPUs and splits input data for parallel execution | [Rajbhandari et al. (2020)](https://ieeexplore.ieee.org/abstract/document/9355301)                                                   |
| Fully Shared Data Parallelism (FSDP) | Shards model parameters across GPUs for memory-efficient training                   | [Zhao et al. (2023)](https://arxiv.org/abs/2304.11277)                                                          |
| Tensor Parallelism (TP)                   | Splits model tensors across devices for parallel computation                        | [Stojkovic et al. (2024)](https://arxiv.org/abs/2403.20306), [Prabhakar et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0f4d1fc085b7504c140e66bb26ed8842-Abstract-Conference.html)                            |
| Pipeline Parallelism (PP)                | Divides model layers across devices and executes micro-batches sequentially         | [Agrawal et al. (2023)](https://arxiv.org/abs/2308.16369), [Hu et al. (2021)](https://arxiv.org/abs/2110.14895), [Ma et al. (2024)](https://aclanthology.org/2024.naacl-industry.1/), [Yu et al. (2024)](https://dl.acm.org/doi/abs/10.1145/3688351.3689164) |

## 📦 Compression

### Quantization

- [OneComp vLLM plugin](https://github.com/FujitsuResearch/OneCompression) — Official vLLM plugin (DBF, Mixed-GPTQ) for serving OneComp-quantized LLMs. [Paper](https://arxiv.org/abs/2603.28845).
- [Pingala-8](https://github.com/Genrius-AI/pingala8-llm) - 2-bit weight format for llama.cpp (patched build, CUDA): 8-state trellis-coded quantization over 4-weight groups with Hadamard rotation and LDLQ rounding, post-training. [Paper](https://doi.org/10.5281/zenodo.23481757).


| Technique             | Description                                         | References                              |
| ----------------------- | ----------------------------------------------------- | ----------------------------------------- |
| PTQ                   | Applies quantization after training                 | [Li et al. (2023)](https://arxiv.org/abs/2308.15987)                      |
| QAT                   | Retrains with quantization awareness                | [Chen et al. (2024)](https://arxiv.org/abs/2407.11062), [Liu et al. (2023)](https://arxiv.org/abs/2305.17888)   |
| AQLM                  | Maintains performance at extremely low precision    | [Egiazarian et al. (2024)](https://arxiv.org/abs/2401.06118)                |
| SmoothQuant           | Uses scale folding for normalization                | [Xiao et al. (2023)](https://proceedings.mlr.press/v202/xiao23c.html)                      |
| KV Cache Quantization | Quantizes KV cache to reduce memory usage           | [Hooper et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/028fcbcf85435d39a40c4d61b42c99a4-Abstract-Conference.html), [Liu et al. (2024)](https://arxiv.org/abs/2402.02750), [Ali et al. (2026)](https://doi.org/10.5281/zenodo.24457433), [Hao et al. (2026)](https://arxiv.org/abs/2602.08005) |
| EXL2                  | Implements efficient quantization format            | [EXL2](https://github.com/turboderp-org/exllamav2)                          |
| EETQ                  | Inference-friendly quantization method              | [EETQ](https://github.com/NetEase-FuXi/EETQ)                           |
| LLM Compressor        | Unified framework for quantization and pruning      | [LLM Compressor](https://github.com/vllm-project/llm-compressor)                    |
| GPTQ                  | Hessian-aware quantization minimizing accuracy loss | [Frantar et al. (2022)](https://arxiv.org/abs/2210.17323)                   |
| Marlin                | Fused quantization kernels for performance          | [Frantar et al. (2025)](https://dl.acm.org/doi/abs/10.1145/3710848.3710871)                   |
| Microscaling Format   | Compact format for fine-grained quantization        | [Rouhani et al. (2023)](https://arxiv.org/abs/2310.10537)                   |

### Pruning


| Technique             | Description                                       | References              |
| ----------------------- | --------------------------------------------------- | ------------------------- |
| cuSPARSE              | NVIDIA-optimized sparse matrix library            | [NVIDIA cuSPARSE](https://developer.nvidia.com/cusparse)         |
| Wanda                 | Importance-based weight pruning                   | [Sun et al. (2023)](https://arxiv.org/abs/2306.11695)       |
| Mini-GPTs             | Efficient inference with reduced compute          | [Valicenti et al. (2023)](https://arxiv.org/abs/2312.12682) |
| Token pruning         | Skips decoding of unimportant tokens              | [Fu et al. (2024)](https://arxiv.org/abs/2407.14057)        |
| Post-Training Pruning | Prunes weights based on importance after training | [Zhao et al. (2024)](https://arxiv.org/abs/2410.15567)      |

### Sparsity Optimization


| Technique              | Description                               | References                                                                      |
| ------------------------ | ------------------------------------------- | --------------------------------------------------------------------------------- |
| Structured Sparsity    | Removes weights in fixed patterns         | [Zheng et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b8f10193cab43d45df9bb810637333fd-Abstract-Conference.html), [Dong et al. (2023)](https://openreview.net/forum?id=c4m0BkO4OL)                                         |
| Dynamic Sparsity       | Applies sparsity dynamically at runtime   | [Zhang et al. (2023)](https://arxiv.org/abs/2310.08915)                                                             |
| Kernel-level Sparsity  | Optimizations at CUDA kernel level        | [Xia et al. (2023)](https://arxiv.org/abs/2309.10285), [Borstnik et al. (2014)](https://doi.org/10.1016/j.parco.2014.03.012), [xFormers (2022)](https://github.com/facebookresearch/xformers), [Xiang et al. (2025)](https://arxiv.org/abs/2504.06443) |
| Block Sparsity         | Removes weights in block structures       | [Gao et al. (2024)](https://arxiv.org/abs/2410.13276)                                                               |
| N:M Sparsity           | Maintains sparsity in fixed N:M ratios    | [Zhang et al. (2022)](https://proceedings.neurips.cc/paper_files/paper/2022/hash/06589ec9d86876508600a678f9c8f51d-Abstract-Conference.html)                                                             |
| MoE / Sparse MoE       | Activates only a subset of experts        | [Cai et al. (2024)](https://arxiv.org/abs/2407.06204), [Fedus et al. (2022)](https://www.jmlr.org/papers/v23/21-0998.html), [Du et al. (2022)](https://proceedings.mlr.press/v162/du22c.html)                        |
| Dynamic Token Sparsity | Prunes tokens based on dynamic importance | [Yang et al. (2024)](https://arxiv.org/abs/2408.07092), [Fu et al. (2024)](https://arxiv.org/abs/2407.14057)                                            |
| Contextual Sparsity    | Applies sparsity based on context         | [Liu et al. (2023)](https://proceedings.mlr.press/v202/liu23am.html), [Akhauri et al. (2024)](https://arxiv.org/abs/2406.16635)                                        |


- [SuperCompress](https://github.com/arjunkshah/supercompress) - Learned prompt compression that reduces inference tokens by ~65%. ~5K-parameter CPU policy (~60ms latency) with 100% oracle recall. Pre-processes prompts before inference.
## 🛠 Fine-Tuning


| Technique             | Description                                     | References                                  |
| ----------------------- | ------------------------------------------------- | --------------------------------------------- |
| Full-Parameter Tuning | Updates all model parameters                    | [Lv et al. (2023)](https://arxiv.org/abs/2306.09782)                            |
| LoRA                  | Injects low-rank matrices for efficient updates | [Hu et al. (2022)](https://openreview.net/forum?id=nZeVKeeFYf9), [Sheng et al. (2023) ](https://arxiv.org/abs/2311.03285)      |
| QLoRA                 | Combines LoRA with quantized weights            | [Dettmers et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html), [Zhang et al. (2023)](https://aclanthology.org/2023.wmt-1.43/) |

## 💾 Caching


| Technique      | Description                           | References                           |
| ---------------- | --------------------------------------- | -------------------------------------- |
| Prompt Caching | Caches responses to identical prompts | [Zhu et al. (2024)](https://arxiv.org/abs/2402.01173)                    |
| Prefix Caching | Reuses common prefix computations     | [Liu et al. (2024)](https://arxiv.org/abs/2403.05821), [Pan et al. (2024)](https://arxiv.org/abs/2411.19379) |
| KV Caching     | Stores KV pairs for reuse in decoding | [Pope et al. (2023)](https://proceedings.mlsys.org/paper_files/paper/2023/hash/c4be71ab8d24cdfb45e3d06dbfca2780-Abstract-mlsys2023.html)                   |
| Hierarchical / host-memory KV cache | Keeps evicted KV pages in host DRAM for later reuse | [Ali et al. (2026)](https://doi.org/10.5281/zenodo.24457433) |
| Cache-aware request routing | Picks an engine replica per request from its prefix-cache state and load | [Srivatsa et al. (2024)](https://arxiv.org/abs/2407.00023), [Ali et al. (2026)](https://doi.org/10.5281/zenodo.24712130) |
| Lossless KV-Cache Byte Compression & Cache-Break Auditing | Byte-exact KV-cache compression (byte-split + zstd), KV offload ROI modeling, and CI auditing for prompt-cache prefix breaks | [KVBytePack](https://github.com/mynotwo/kvbytepack) |

## 🔍 Attention Optimization


| Technique        | Description                                         | References                                  |
| ------------------ | ----------------------------------------------------- | --------------------------------------------- |
| PagedAttention   | Partitions KV cache into memory-efficient pages     | [Kwon et al. (2023)](https://dl.acm.org/doi/abs/10.1145/3600006.3613165)                         |
| TokenAttention   | Selects tokens dynamically for attention            | [LightLLM](https://lightllm-en.readthedocs.io/en/latest/framework/token_attention.html)                          |
| ChunkedAttention | Divides attention into chunks for better scheduling | [Ye et al. (2024)](https://arxiv.org/abs/2402.15220)                            |
| FlashAttention   | High-speed kernel for attention                     | [Dao et al. (2022)](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html),[Dao et al. (2023)](https://arxiv.org/abs/2307.08691), [Shah et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html) |
| RadixAttention   | Merges tokens to reuse KV cache                     | [Zheng et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html)                         |
| FlexAttention    | Configurable attention via DSL                      | [Dong et al. (2024)](https://arxiv.org/abs/2412.05496)                         |
| FireAttention    | Optimized for MQA and fused heads                   | [Fireworks AI](https://fireworks.ai/)                        |

## 🎲 Sampling Optimization


| Technique | Description                                    | References                     |
| ----------- | ------------------------------------------------ | -------------------------------- |
| EAGLE     | Multi-token speculative decoding               | [Li et al. (2024a)](https://arxiv.org/abs/2401.15077), [Li et al.  (2024b)](https://arxiv.org/abs/2406.16858), [Li et al.  (2025)](https://arxiv.org/abs/2503.01840) |
| Medusa    | Tree-based multi-head decoding                 | [Cai et al. (2024)](https://arxiv.org/abs/2401.10774)             |
| ReDrafter | Regenerates output based on long-range context | [Cheng et al. (2024)](https://arxiv.org/abs/2403.09919)            |
| MineDraft | Batch parallel speculative decoding overlapping drafting and verification (vLLM plugin) | [Tang et al. (2026)](https://arxiv.org/abs/2603.18016) |
| Spancast  | Single 98.6M token-only non-Transformer speculative drafter zero-shot across 17 LLMs / 15 families (zero-patch vLLM & SGLang plugin) | [Su & Huang (2026)](https://arxiv.org/abs/2612.05048), [Code](https://github.com/Hoyant-Su/Spancast), [PyPI](https://pypi.org/project/spancast-serving/) |


- [SuperCompress](https://github.com/arjunkshah/supercompress) - Learned prompt compression that reduces inference tokens by ~65%. ~5K-parameter CPU policy (~60ms latency) with 100% oracle recall. Pre-processes prompts before inference.
## 🧾 Structured Outputs


| Technique                 | Description                            | References                                                     |
| --------------------------- | ---------------------------------------- | ---------------------------------------------------------------- |
| FSM / CFG                 | Rule-based decoding constraints        | [Willard et al. (2023)](https://arxiv.org/abs/2307.09702), [Geng et al. (2023)](https://arxiv.org/abs/2305.13971), [Barke et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1c9c85bae6161d52182d0fe2f3640512-Abstract-Conference.html) |
| Outlines / XGrammar       | Token-level structural constraints     | [Wilard et al. (2023)](https://arxiv.org/abs/2307.09702), [Dong et al. (2024)](https://arxiv.org/abs/2411.15100) |
| LM Format Enforcer        | Enforces output to follow JSON schemas | [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer)                                                  |
| llguidance / GBNF         | Lightweight grammar-based decoding     | [GBNF](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md), [llguidance](https://github.com/guidance-ai/llguidance)                    |
| OpenAI Structured Outputs | API-supported structured outputs       | [OpenAI](https://platform.openai.com/docs/guides/structured-outputs)                                                  |
| JSONSchemaBench           | Benchmark for structured decoding      | [Geng et al. (2025)](https://arxiv.org/abs/2501.10868)                                            |
| StructEval                | Benchmarks structured generation and conversion across 18 text and visual formats | [Yang et al. (2026)](https://openreview.net/forum?id=buDwV7LUA7), [Code](https://github.com/TIGER-AI-Lab/StructEval) |
| StructTest / SoEval       | Tools for structured output validation | [Chen et al. (2024)](https://arxiv.org/abs/2412.18011), [Liu et al. (2024)](https://doi.org/10.1016/j.ipm.2024.103809)                          |


## 📚 Comparison Table

⚠️ Due to GitHub Markdown limitations, only a summarized Markdown version is available here. Please refer to the LaTeX version in the survey paper for full detail.

### 💻 Hardware Support Matrix
| Framework         | Linux | Windows | macOS | Web/API | x86-64 | ARM64/Apple Silicon | NVIDIA GPU (CUDA) | AMD GPU (ROCm/HIP) | Intel GPU (SYCL) | Google TPU | AMD Instinct | Intel Gaudi | Huawei Ascend | AWS Inferentia | Mobile / Edge                            | ETC                   |
|-------------------|--------|---------|--------|---------|--------|----------------------|--------------------|---------------------|------------------|-------------|---------------|--------------|----------------|----------------|------------------------------------------|------------------------|
| Ollama            | ✅     | ✅      | ✅     | ❌      | ✅     | ✅                   | ✅                 | ✅                  | ✅               | ❌          | ✅            | ❌           | ❌             | ❌             | ✅ (NVIDIA Jetson)                         | ❌                      |
| LLaMA.cpp         | ✅     | ✅      | ✅     | ❌      | ✅     | ✅                   | ✅                 | ✅                  | ✅               | ❌          | ✅            | ❌           | ✅             | ❌             | ✅ (Qualcomm Adreno)                      | Moore Threads MTT      |
| vLLM              | ✅     | ❌      | ❌     | ❌      | ✅     | ✅                   | ✅                 | ✅                  | ✅               | ✅          | ✅            | ✅           | ✅            | ✅             | ✅ (NVIDIA Jetson)                         | ❌                      |
| DeepSpeed-FastGen | ✅     | ✅      | ❌     | ❌      | ✅     | ❌                   | ✅                 | ❌                  | ✅               | ❌          | ✅            | ✅           | ✅             | ❌             | ❌                                        | Tecorigin SDAA         |
| unsloth           | ✅     | ✅      | ❌     | ❌      | ✅     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| MAX               | ✅     | ✅      | ✅     | ❌      | ✅     | ✅                   | ✅                 | ✅                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| MLC-LLM           | ✅     | ✅      | ✅     | ❌      | ✅     | ✅                   | ✅                 | ✅                  | ✅               | ❌          | ❌            | ❌           | ❌             | ❌             | ✅ (Qualcomm Adreno, ARM Mali, Apple)     | ❌                      |
| llama2.c          | ✅     | ✅      | ✅     | ❌      | ✅     | ✅                   | ❌                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| bitnet.cpp        | ✅     | ✅      | ✅     | ❌      | ✅     | ✅                   | ❌                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| SGLang            | ✅     | ❌      | ❌     | ❌      | ✅     | ❌                   | ✅                 | ❌                  | ✅               | ❌          | ✅            | ✅           | ❌             | ❌             | ✅ (NVIDIA Jetson)                         | ❌                      |
| LitGPT            | ✅     | ❌      | ✅     | ❌      | ✅     | ❌                   | ✅                 | ❌                  | ❌               | ✅          | ✅            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| OpenLLM           | ✅     | ❌      | ❌     | ❌      | ❌     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| TensorRT-LLM      | ✅     | ✅      | ❌     | ❌      | ❌     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ✅ (NVIDIA Jetson)                         | ❌                      |
| TGI               | ✅     | ❌      | ❌     | ❌      | ✅     | ✅                   | ✅                 | ❌                  | ✅               | ✅          | ✅            | ✅           | ❌             | ✅             | ❌                                        | ❌                      |
| PowerInfer        | ✅     | ✅      | ✅     | ❌      | ✅     | ✅                   | ✅                 | ✅                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ✅ (Qualcomm Snapdragon 8)                | ❌                      |
| LMDeploy          | ✅     | ✅      | ❌     | ❌      | ✅     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ✅             | ❌             | ✅ (NVIDIA Jetson)                         | ❌                      |
| LightLLM          | ✅     | ❌      | ❌     | ❌      | ✅     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| NanoFlow          | ✅     | ❌      | ❌     | ❌      | ✅     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| DistServe         | ✅     | ❌      | ❌     | ❌      | ❌     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| vAttention        | ✅     | ❌      | ❌     | ❌      | ✅     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| Sarathi-Serve     | ✅     | ❌      | ❌     | ❌      | ❌     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| EIE               | ✅     | ✅      | ✅     | ❌      | ✅     | ✅                   | ✅                 | ✅                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| Friendli Inference| ❌     | ❌      | ❌     | ✅      | ❌     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| Fireworks AI      | ❌     | ❌      | ❌     | ✅      | ❌     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ✅            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |
| GroqCloud         | ❌     | ❌      | ❌     | ✅      | ❌     | ❌                   | ❌                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | Groq LPU               |
| Together Inference| ❌     | ❌      | ❌     | ✅      | ❌     | ❌                   | ✅                 | ❌                  | ❌               | ❌          | ❌            | ❌           | ❌             | ❌             | ❌                                        | ❌                      |

- **NVIDIA GPU**: [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/), [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/?ncid=no-ncid), [NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/?ncid=no-ncid) etc.
- **AMD GPU**: [AMD Radeon](https://www.amd.com/en/products/graphics/desktops/radeon.html), etc.
- **Intel GPU**: [Intel Arc](https://www.intel.com/content/www/us/en/products/details/discrete-gpus/arc.html), etc.
- **Google TPU**: [TPU v4](https://cloud.google.com/tpu/docs/v4), [TPU v5e](https://cloud.google.com/tpu/docs/v5e), [TPU v5p](https://cloud.google.com/tpu/docs/v5p), etc.
- **AMD Instinct**: [Instinct MI200](https://www.amd.com/en/products/accelerators/instinct/mi200.html), [Instinct MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html), etc.
- **Intel Gaudi**: [Intel Gaudi 2](https://www.intel.com/content/www/us/en/products/details/processors/ai-accelerators/gaudi2.html), Intel [Gaudi 3](https://www.intel.com/content/www/us/en/products/details/processors/ai-accelerators/gaudi.html)
- **Huawei Ascend**: [Ascend series](https://e.huawei.com/ph/products/computing/ascend)
- **AWS Inferentia**: [Inferentia](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/archive/arch/neuron-hardware/inferentia.html), [Inferentia 2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/inferentia2.html)
- **Mobile/Edge**: [NVIDIA Jetson](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/), [Qualcomm Snapdragon](https://www.qualcomm.com/snapdragon/overview), etc.
- **ETC**: [Moore Threads MTT](https://en.mthreads.com/), [Tecorigin SDAA](http://www.tecorigin.com/), [Groq LPU](https://groq.com/the-groq-lpu-explained/)

### 🧭 Deployment Scalability vs. Hardware Diversity

|                        | 🧩 Heterogeneous Devices                                                                                                  | ⚙️ Homogeneous Devices                                                                                                   |
|------------------------|---------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|
| 🖥 **Single-Node**      | EIE, llama.cpp, MAX, MLC LLM, Ollama, PowerInfer, TGI                                                                     | bitnet.cpp, LightLLM, llama2.c, NanoFlow, OpenLLM, Sarathi-Serve, Unsloth, vAttention, Friendli Inference                |
| 🖧 **Multi-Node**       | DeepSpeed-FastGen, LitGPT, LMDeploy, SGLang, vLLM, Fireworks AI, Together Inference                                       | DistServe, TensorRT-LLM, GroqCloud                                                                                       |

*Legend:*
- **🖥 Single-Node**: Designed for single-device execution
- **🖧 Multi-Node**: Supports distributed or multi-host serving
- **🧩 Heterogeneous Devices**: Supports diverse hardware (CPU, GPU, accelerators)
- **⚙️ Homogeneous Devices**: Optimized for a single hardware class

### 📌 Optimization Coverage Matrix

| Framework              | Dynamic Batching | Continuous Batching | Nano Batching | Chunked-prefills | Data Parallelism | FSDP | Tensor Parallelism | Pipeline Parallelism | Quantization | Pruning | Sparsity | LoRA | Prompt Caching | Prefix Caching | KV Caching | PagedAttention | vAttention | FlashAttention | RadixAttention | FlexAttention | FireAttention | Speculative Decoding | Guided Decoding |
|------------------------|------------------|----------------------|----------------|------------------|------------------|------|---------------------|------------------------|--------------|---------|----------|------|----------------|----------------|------------|----------------|-------------|----------------|----------------|----------------|----------------|------------------------|------------------|
| Ollama                 | ❌               | ❌                   | ❌             | ❌               | ❌               | ❌   | ✅                  | ✅                     | ✅           | ✅      | ✅       | ✅   | ✅             | ❌             | ✅         | ❌             | ❌          | ✅             | ❌             | ❌             | ❌             | ✅                     | ✅               |
| LLaMA.cpp              | ❌               | ✅                   | ❌             | ❌               | ❌               | ❌   | ✅                  | ✅                     | ✅           | ❌      | ✅       | ✅   | ✅             | ❌             | ✅         | ❌             | ❌          | ✅             | ❌             | ❌             | ❌             | ✅                     | ✅               |
| vLLM                   | ❌               | ✅                   | ❌             | ✅               | ✅               | ✅   | ✅                  | ✅                     | ✅           | ✅      | ✅       | ✅   | ❌             | ✅             | ✅         | ✅             | ❌          | ✅             | ❌             | ❌             | ❌             | ✅                     | ✅               |
| DeepSpeed-FastGen      | ❌               | ✅                   | ❌             | ✅               | ✅               | ✅   | ✅                  | ✅                     | ✅           | ✅      | ✅       | ✅   | ❌             | ❌             | ✅         | ✅             | ❌          | ✅             | ❌             | ❌             | ❌             | ❌                     | ❌               |
| unsloth                | ❌               | ❌                   | ❌             | ❌               | ❌               | ❌   | ❌                  | ❌                     | ✅           | ❌      | ❌       | ✅   | ❌             | ❌             | ✅         | ❌             | ❌          | ✅             | ❌             | ✅             | ❌             | ❌                     | ❌               |
| MAX                    | ❌               | ✅                   | ❌             | ✅               | ❌               | ❌   | ✅                  | ❌                     | ✅           | ❌      | ✅       | ✅   | ❌             | ✅             | ✅         | ✅             | ❌          | ✅             | ❌             | ❌             | ❌             | ✅                     | ✅               |
| MLC-LLM                | ❌               | ✅                   | ❌             | ✅               | ❌               | ❌   | ✅                  | ✅                     | ✅           | ❌      | ✅       | ❌   | ❌             | ✅             | ✅         | ✅             | ❌          | ❌             | ❌             | ❌             | ❌             | ✅                     | ✅               |
| llama2.c               | ❌               | ❌                   | ❌             | ❌               | ❌               | ❌   | ❌                  | ❌                     | ✅           | ❌      | ❌       | ❌   | ❌             | ❌             | ✅         | ❌             | ❌          | ❌             | ❌             | ❌             | ❌             | ❌                     | ❌               |
| bitnet.cpp             | ❌               | ❌                   | ❌             | ❌               | ❌               | ❌   | ❌                  | ❌                     | ✅           | ❌      | ✅       | ❌   | ❌             | ❌             | ✅         | ❌             | ❌          | ❌             | ❌             | ❌             | ❌             | ❌                     | ❌               |
| SGLang                 | ❌               | ✅                   | ❌             | ✅               | ✅               | ✅   | ✅                  | ❌                     | ✅           | ✅      | ✅       | ✅   | ❌             | ✅             | ✅         | ✅             | ❌          | ❌             | ✅             | ❌             | ✅             | ✅                     | ✅               |
| LitGPT                 | ❌               | ✅                   | ❌             | ❌               | ✅               | ✅   | ✅                  | ❌                     | ✅           | ❌      | ✅       | ✅   | ❌             | ❌             | ✅         | ❌             | ❌          | ✅             | ❌             | ❌             | ❌             | ✅                     | ❌               |
| OpenLLM                | ❌               | ✅                   | ❌             | ❌               | ✅               | ❌   | ❌                  | ❌                     | ✅           | ❌      | ❌       | ❌   | ❌             | ❌             | ❌         | ❌             | ❌          | ❌             | ❌             | ❌             | ❌             | ❌                     | ❌               |
| TensorRT-LLM           | ✅               | ✅                   | ❌             | ✅               | ✅               | ❌   | ✅                  | ✅                     | ✅           | ✅      | ✅       | ✅   | ✅             | ❌             | ✅         | ✅             | ❌          | ❌             | ❌             | ❌             | ✅             | ✅                     | ✅               |
| TGI                    | ❌               | ✅                   | ❌             | ❌               | ❌               | ❌   | ✅                  | ❌                     | ✅           | ✅      | ✅       | ✅   | ❌             | ✅             | ✅         | ✅             | ❌          | ✅             | ❌             | ❌             | ✅             | ✅                     | ✅               |
| PowerInfer             | ❌               | ✅                   | ❌             | ❌               | ✅               | ❌   | ❌                  | ✅                     | ✅           | ❌      | ✅       | ✅   | ❌             | ✅             | ❌         | ❌             | ✅          | ❌             | ❌             | ❌             | ✅             | ✅                     | ✅               |
| LMDeploy               | ❌               | ✅                   | ❌             | ✅               | ❌               | ❌   | ✅                  | ❌                     | ✅           | ✅      | ✅       | ✅   | ❌             | ✅             | ✅         | ✅             | ❌          | ❌             | ❌             | ❌             | ❌             | ✅                     | ✅               |
| LightLLM               | ✅               | ❌                   | ❌             | ✅               | ❌               | ❌   | ✅                  | ❌                     | ✅           | ❌      | ✅       | ❌   | ✅             | ❌             | ✅         | ❌             | ❌          | ✅             | ❌             | ❌             | ❌             | ✅                     | ✅               |
| NanoFlow               | ❌               | ✅                   | ✅             | ✅               | ✅               | ❌   | ❌                  | ❌                     | ❌           | ❌      | ❌       | ❌   | ❌             | ❌             | ✅         | ❌             | ❌          | ❌             | ❌             | ❌             | ❌             | ❌                     | ❌               |
| DistServe              | ✅               | ✅                   | ❌             | ✅               | ❌               | ❌   | ✅                  | ✅                     | ❌           | ❌      | ❌       | ❌   | ❌             | ✅             | ✅         | ❌             | ✅          | ❌             | ❌             | ❌             | ❌             | ❌                     | ❌               |
| vAttention             | ❌               | ✅                   | ❌             | ❌               | ✅               | ❌   | ✅                  | ✅                     | ✅           | ✅      | ✅       | ✅   | ❌             | ❌             | ✅         | ✅             | ✅          | ✅             | ❌             | ❌             | ❌             | ❌                     | ❌               |
| Sarathi-Serve          | ❌               | ❌                   | ❌             | ✅               | ❌               | ❌   | ✅                  | ✅                     | ❌           | ❌      | ✅       | ❌   | ❌             | ✅             | ✅         | ✅             | ❌          | ✅             | ❌             | ❌             | ❌             | ❌                     | ❌               |
| EIE                    | ❌               | ❌                   | ❌             | ❌               | ❌               | ❌   | ❌                  | ❌                     | ✅           | ❌      | ❌       | ❌   | ✅             | ✅             | ✅         | ❌             | ❌          | ✅             | ❌             | ❌             | ❌             | ❌                     | ❌               |
| Friendli Inference     | -                | ✅                   | -              | -                | -                | -    | ✅                  | ✅                     | ✅           | -       | ✅       | ✅   | -              | -              | -          | -              | ❌          | -              | -              | ❌             | ✅             | ✅                     | ✅               |
| Fireworks AI           | -                | ✅                   | -              | -                | -                | -    | -                   | -                      | ✅           | ✅      | ✅       | ✅   | ✅             | -              | ✅         | -              | ❌          | -              | -              | ❌             | ✅             | ✅                     | ✅               |
| GroqCloud              | -                | -                    | -              | -                | ✅               | -    | ✅                  | ✅                     | ✅           | ✅      | ✅       | -    | -              | -              | -          | -              | ❌          | -              | -              | ❌             | ✅             | ✅                     | ✅               |
| Together Inference     | -                | -                    | -              | -                | -                | ✅   | -                   | -                      | ✅           | -       | ✅       | ✅   | ✅             | -              | -          | -              | ❌          | ✅             | -              | ❌             | ✅             | ✅                     | ✅               |

### 🧮 Numeric Precision Support Matrix

| Framework           | FP32 | FP16 | FP8  | FP4  | NF4  | BF16 | INT8 | INT4 | MXFP8 | MXFP6 | MXFP4 | MXINT8 |
|---------------------|------|------|------|------|------|------|------|------|--------|--------|--------|---------|
| Ollama              | ✅   | ✅   | ✅   | ❌   | ❌   | ✅   | ✅   | ❌   | ❌     | ❌     | ❌     | ❌      |
| LLaMA.cpp           | ✅   | ✅   | ❌   | ❌   | ❌   | ❌   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| vLLM                | ✅   | ✅   | ✅   | ✅   | ✅   | ✅   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| DeepSpeed-FastGen   | ✅   | ✅   | ❌   | ✅   | ❌   | ❌   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| unsloth             | ✅   | ✅   | ✅   | ❌   | ✅   | ✅   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| MAX                 | ✅   | ✅   | ✅   | ❌   | ❌   | ✅   | ✅   | ❌   | ❌     | ❌     | ❌     | ❌      |
| MLC-LLM             | ✅   | ✅   | ✅   | ❌   | ❌   | ❌   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| llama2.c            | ✅   | ❌   | ❌   | ❌   | ❌   | ❌   | ✅   | ❌   | ❌     | ❌     | ❌     | ❌      |
| bitnet.cpp          | ✅   | ✅   | ❌   | ❌   | ❌   | ✅   | ✅   | ❌   | ❌     | ❌     | ❌     | ❌      |
| SGLang              | ✅   | ✅   | ✅   | ✅   | ✅   | ✅   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| LitGPT              | ✅   | ✅   | ❌   | ✅   | ✅   | ❌   | ✅   | ❌   | ❌     | ❌     | ❌     | ❌      |
| OpenLLM             | ✅   | ✅   | ❌   | ❌   | ❌   | ❌   | ✅   | ❌   | ❌     | ❌     | ❌     | ❌      |
| TensorRT-LLM        | ✅   | ✅   | ✅   | ✅   | ❌   | ✅   | ✅   | ✅   | ✅     | ❌     | ✅     | ❌      |
| TGI                 | ✅   | ✅   | ✅   | ✅   | ✅   | ✅   | ❌   | ❌   | ❌     | ❌     | ❌     | ❌      |
| PowerInfer          | ✅   | ✅   | ❌   | ❌   | ❌   | ✅   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| LMDeploy            | ✅   | ✅   | ✅   | ❌   | ❌   | ✅   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| LightLLM            | ✅   | ✅   | ❌   | ❌   | ❌   | ✅   | ✅   | ❌   | ❌     | ❌     | ❌     | ❌      |
| NanoFlow            | ❌   | ✅   | ❌   | ❌   | ❌   | ✅   | ❌   | ❌   | ❌     | ❌     | ❌     | ❌      |
| DistServe           | ✅   | ✅   | ❌   | ❌   | ❌   | ❌   | ❌   | ❌   | ❌     | ❌     | ❌     | ❌      |
| vAttention          | ✅   | ✅   | ✅   | ❌   | ❌   | ✅   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| Sarathi-Serve       | ✅   | ✅   | ❌   | ❌   | ❌   | ✅   | ❌   | ❌   | ❌     | ❌     | ❌     | ❌      |
| EIE                 | ✅   | ✅   | ❌   | ❌   | ❌   | ❌   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| Friendli Inference  | ✅   | ✅   | ✅   | ❌   | ❌   | ✅   | ✅   | ✅   | ❌     | ❌     | ❌     | ❌      |
| Fireworks AI        | ❌   | ✅   | ✅   | ❌   | ❌   | ❌   | ❌   | ❌   | ❌     | ❌     | ❌     | ❌      |
| GroqCloud           | ✅   | ✅   | ❌   | ❌   | ❌   | ❌   | ✅   | ❌   | ❌     | ❌     | ❌     | ❌      |
| Together Inference  | ❌   | ✅   | ✅   | ❌   | ❌   | ❌   | ❌   | ✅   | ❌     | ❌     | ❌     | ❌      |


### 🧭 Radar Chart: Multi-Dimensional Evaluation of LLM Inference Engines

This radar chart compares 25 inference engines across six key dimensions: general-purpose support, ease of use, ease of deployment, latency awareness, throughput awareness, and scalability.

![Six-Dimension Evaluation](assets/six_dimension_graph.png)

### 📈 Commercial Inference Engine Performance Comparison
![Inference Throughput and Latency](assets/inference_throughput_latency.png)
- Source: [Artificial Analysis](https://artificialanalysis.ai/)

### 💲 Commercial Inference Engine Pricing by Model (USD per 1M tokens)

| Model | Friendli AI† | Fireworks AI | GroqCloud | Together AI‡ |
|-------|--------------|--------------|-----------|---------------|
| DeepSeek-R1 | 3.00 / 7.00 | 3.00 / 8.00 | 0.75* / 0.99* | 3.00 / 7.00 |
| DeepSeek-V3 | - / - | 0.90 / 0.90 | - / - | 1.25 / 1.25 |
| Llama 3.3 70B | 0.60 / 0.60 | - / - | 0.59 / 0.79 | 0.88 / 0.88 |
| Llama 3.1 405B | - / - | 3.00 / 3.00 | - / - | 3.50 / 3.50 |
| Llama 3.1 70B | 0.60 / 0.60 | - / - | - / - | 0.88 / 0.88 |
| Llama 3.1 8B | 0.10 / 0.10 | - / - | 0.05 / 0.08 | 0.18 / 0.18 |
| Qwen 2.5 Coder 32B | - / - | - / - | 0.79 / 0.79 | 0.80 / 0.80 |
| Qwen QwQ Preview 32B | - / - | - / - | 0.29 / 0.39 | 1.20 / 1.20 |

- † Llama is Instruct model 
- ‡ Turbo mode price   
- \* DeepSeek-R1 Distill Llama 70B

### 💲 Commercial Inference Engine Pricing by Hardware Type (USD per hour per device)

| Hardware | Friendli AI | Fireworks AI | GroqCloud | Together AI |
|----------|-------------|--------------|-----------|---------------|
| NVIDIA A100 80GB | 2.9 | 2.9 | - | 2.56 |
| NVIDIA H100 80GB | 5.6 | 5.8 | - | 3.36 |
| NVIDIA H200 141GB | - | 9.99 | - | 4.99 |
| AMD MI300X | - | 4.99 | - | - |
| Groq LPU | - | - | - | - |



- [SuperCompress](https://github.com/arjunkshah/supercompress) - Learned prompt compression that reduces inference tokens by ~65%. ~5K-parameter CPU policy (~60ms latency) with 100% oracle recall. Pre-processes prompts before inference.
## 🔬 Experiments

This section presents an empirical study of 21 open-source LLM inference engines across both server-class GPUs and edge devices.
All benchmarks were executed through a unified OpenAI-compatible interface, and GuideLLM (https://github.com/vllm-project/guidellm) 
was used to generate load, measure latency, and ensure reproducible evaluation across engines.

### ⚙️ Experimental Setup

**Hardware**
- **Server A (High-End)**: 8× NVIDIA H100
- **Server B (Mid-Range)**: 6× NVIDIA RTX A6000
- **Edge Device**: NVIDIA Jetson Orin AGX 32GB

**Engine Installation Notes**

All 21 engines were installed and tested individually.
- **Easy**: pip/uv-based engines (Ollama, LLaMA.cpp, vLLM, etc.)
- **Medium**: container-based engines (TGI, TensorRT-LLM, MAX)
- **Hard**: engines requiring extra build steps or patches (MLC LLM, DistServe, NanoFlow)

**Model Execution Feasibility**

Not all engines supported the same models across devices.
Some engines:

- ran on A6000 but not H100 (kernel/runtime mismatch)
- failed on multinode-only configurations
- lacked Jetson/ARM builds

Only Ollama and LLaMA.cpp ran reliably on Jetson.

### 📏 Evaluation Methodology
All requests were issued using GuideLLM, with a consistent API schema for fair comparison.

**Metrics:**
- TTFT (Time To First Token)
- TBT (Time Between Tokens)
- Requests/s
- Token Throughput
- End-to-End Latency
- Success Rate under concurrency

**Workload design:**
- Varying prompt lengths → TTFT
- Varying output lengths → TBT
- Increasing concurrency → throughput, stability
- Server tests: 30-second runs
- Edge tests: 240-second runs
- All engines evaluated using default settings (no manual tuning)

### 🔢 Quantized Model Results (Server)

Evaluated primarily on Ollama, LLaMA.cpp, and MLC LLM with 4-bit models.

**TTFT**
- TTFT increases linearly with prompt length across engines.
- LLaMA.cpp on H100 had competitive TTFT but occasionally unstable.
- MLC LLM showed fast TTFT in some cases but poor overall reliability.

**TBT**
- H100 delivered 2× faster decoding than A6000.
- For larger models (e.g., Qwen3-32B), several engines failed as output length increased.

**Throughput Under Concurrency**
- Small models → similar throughput across engines
- Medium models → Ollama (H100) consistently highest and most stable
- LLaMA.cpp → good decoding speed but high failure rate at concurrency ≥ 8

**Token Throughput**
Meta-Llama-3.1-8B:
- Ollama (H100): ~588 tok/s
- LLaMA.cpp (H100): ~431 tok/s

**End-to-End Latency**

Most engines converge around 15–17 seconds at concurrency 16.

<p align="center">
  <img src="assets/quant_latency.png" alt="Quantized Model Request Latency" width="800">
</p>


**Stability**
- Medium/large models break down quickly at higher concurrency (1–10% success at ≥16).
- MLC LLM becomes unusable beyond concurrency 4.

### 💡 Full-Precision Model Results (Server)

Focus on high-performance engines:
TensorRT-LLM, vLLM, LMDeploy, TGI.

**TTFT**
- TensorRT-LLM consistently lowest TTFT.
- vLLM, LMDeploy, TGI stable across all prompts/models.

**TBT**
- TensorRT-LLM fastest due to fused kernels and optimized attention.
- Others show moderate, predictable scaling.

**Requests/s (Llama-2-7B)**
Concurrency 64:
- TensorRT-LLM: 3.68 req/s
- LMDeploy: 2.57 req/s
- vLLM: 2.00 req/s
- TGI: 2.37 req/s

**Token Throughput**
(Llama-2-7B, concurrency 64)
- TensorRT-LLM: 7,535 tok/s
- LMDeploy: 4,246 tok/s
- vLLM: 4,107 tok/s
- TGI: 3,058 tok/s

Some models (e.g., Qwen2.5) favor LMDeploy or vLLM due to kernel specialization.

**Latency & Stability**
- TensorRT-LLM lowest latency, vLLM/LMDeploy/TGI close behind.
- Most other engines failed to maintain concurrency stability.

<p align="center">
  <img src="assets/latency.png" alt="Request Latency" width="800">
</p>


### 📱 Edge Device Results (Jetson Orin)

Only Ollama and LLaMA.cpp passed all tests.

**TTFT**

Llama-3.1-8B:

- Ollama is 2.5–3.5× faster than LLaMA.cpp

Small models (<1B–2B):
- LLaMA.cpp is faster

8B+ models: TTFT grows to 30–40s → impractical.

**TBT**
- Small models → LLaMA.cpp wins
- Medium models → Ollama wins
- Differences smaller than TTFT gap

**Throughput**

8B models:
- Ollama: ~0.15 req/s
- LLaMA.cpp: ~0.05 req/s

14B models:
- ~0.07 req/s → not usable

**Latency**
Concurrency 4:
- 8B models: 25–70s
- 14B models: >130s

Edge-viable range: 1B–4B models, concurrency 1–2

<p align="center">
  <img src="assets/latency_edge.png" alt="Request Latency on Edge Device" width="800">
</p>


### 🧭 Overall Findings
**Server**

- Top performance: TensorRT-LLM
- Best all-rounders: vLLM, LMDeploy, TGI
- Unstable under load: SGLang, LitGPT, DeepSpeed-FastGen (without tuning)
- Large models still unstable under high concurrency on a single node

**Edge**

- 8B+ models not suitable
- Practical range is 1B–4B models
- Ollama better for interactive use
- LLaMA.cpp better for small-model, high-locality workloads

**Key Takeaways**

- Engine performance varies significantly by model type, hardware, and concurrency.
- Many engines fail silently at scale; stability is as important as raw throughput.
- TensorRT-LLM dominates optimized full-precision inference, while vLLM/LMDeploy/TGI provide balanced performance without special builds.
- Edge inference remains heavily constrained by memory and latency.



## 🔭 Future Directions

LLM inference engines are rapidly evolving, but several important challenges remain open. Below we summarize key future directions and how they relate to system and model design.

### 1. Long-context Inference and Memory Management

Modern LLMs are pushing context windows from tens of thousands to millions of tokens, which causes KV cache size and memory usage to grow dramatically. This trend raises several needs:

- **KV cache optimization:** Techniques like paged KV management, hierarchical caching, CPU offloading, and memory-efficient attention (e.g., paged attention, chunked prefill) aim to reduce internal fragmentation and improve time-to-first-token (TTFT).
- **Context compression:** Methods such as coarse-to-fine context compression and budget-controlled token selection can shrink prompts by up to tens of times without major performance loss, though they must carefully avoid semantic drift.
- **Streaming and unbounded inputs:** Real-world services rely on multi-turn dialogue and streaming generation, effectively requiring unbounded input handling. Sliding windows and streaming attention approaches with relative position encodings (e.g., RoPE, ALiBi) enable infinite-length streams without retraining, but still struggle with tasks that require very long-range dependencies.
- **Chunk-based aggregation:** Some engines (e.g., vLLM) split long sequences into chunks, pool each chunk into embeddings, and then average them. This is simple and efficient but limits cross-chunk interaction and global reasoning.

Overall, long-context support requires combining cache management, context compression, and streaming attention rather than relying on a single technique.

---

### 2. Complex Logical Reasoning and CoT-friendly Inference

LLMs are increasingly used for complex reasoning tasks, such as multi-step problem solving, autonomous chain-of-thought (CoT) generation, and tool-based workflows:

- **CoT explosion:** CoT and multi-turn refinement can dramatically increase token usage in the decode phase, causing quasi-linear growth in FLOPs and memory traffic. KV cache capacity and bandwidth become critical bottlenecks.
- **KV optimization for reasoning:** Low-rank and sparse KV caching (e.g., keeping Keys in compressed form and reconstructing Values on demand) can mitigate memory pressure and bandwidth costs in long reasoning chains.
- **Queue interference:** Long CoT requests can cause head-of-line blocking, degrading TTFT for short, interactive requests. Splitting prefill and decode across heterogeneous devices and batching them separately helps reduce interference and maintain responsiveness.
- **Conciseness vs. verbosity:** Overly verbose CoT does not always improve answer quality and can lead to bloated responses. Metrics such as “correct-and-concise” and reward shaping that penalize unnecessary tokens are important for practical deployments.
- **Session continuity:** Engines must support streaming outputs, multi-turn session management, and stable handling of long reasoning flows as first-class concerns.

---

### 3. Application-driven Engine Design and Low-rank Decomposition

Inference engines must balance application requirements against system constraints:

- **Latency vs. throughput:** Interactive applications (chatbots, translators, copilots) prioritize latency, while batch workloads (e.g., offline translation or summarization) prioritize throughput. Engines should expose tunable profiles and scheduling policies for different scenarios.
- **Model-level compression with low-rank decomposition:** LLMs exhibit relatively low computational density for their parameter scale, making pure quantization/pruning insufficient. Low-rank decomposition bridges this gap by:
  - Factorizing weight matrices/tensors into low-rank components using SVD or tensor techniques (Tensor Train, Tensor Ring, Tucker).
  - Applying rank-constrained training or post-hoc decomposition to control the latency–accuracy trade-off.
- **Two stages of application:** Low-rank structure can be imposed:
  - During **pre-training**, by parameterizing layers directly in low-rank form.
  - As **post-training** compression, where layer-wise ranks are tuned to match hardware and latency targets.
- **Hardware-aware co-design:** To unlock full benefits:
  - Ranks and decomposition dimensions must consider warp size, memory bank layout, shared memory capacity, and tensor core block sizes.
  - Multiple small matrix multiplications should be fused into single kernels or reorganized into tensor-core-friendly blocks to avoid kernel launch overhead and global memory thrashing.
  - Schedulers should reorder the computation graph so low-reuse regions stay in faster memories (registers/shared memory), alleviating bandwidth bottlenecks.

Low-rank decomposition thus complements engine-level optimization. Engines that already support post-training quantization (e.g., via libraries like Unsloth) can further improve efficiency by adding low-rank modules, enabling personal and edge deployment of larger models.

---

### 4. LLM Alignment at Training and Inference Time

As LLMs spread across domains, **alignment** (usefulness, safety, policy compliance, tone) becomes as important as raw task accuracy:

- **Alignment methods:**
  - **SFT → RLHF:** Supervised fine-tuning followed by reinforcement learning from human feedback with reward models and PPO.
  - **RLAIF / Constitutional AI:** Replacing human feedback with AI judges, guided by constitutions or policies.
  - **DPO and related methods:** Directly optimizing the policy from preference pairs without explicit reward models or PPO.
- **Frameworks and tooling:** Large-scale alignment frameworks (Verl, LlamaRL, TRL, OpenRLHF, DeepSpeed-Chat) combine RLHF, DPO, and AI feedback in scalable pipelines.
- **Impact on inference:** Well-aligned models:
  - Reduce retries and downstream filtering by matching user intent and policies more reliably.
  - Produce more stable output formats and lengths, simplifying batch scheduling and response shaping.

Alignment does not reduce parameter counts, so engines must still combine alignment-aware models with quantization, KV caching, and smart batching to meet real-time service goals.

---

### 5. Hardware-aware Fusion and Mixed-precision Kernels

Generative AI workloads based on Transformers and diffusion models demand more sophisticated kernel design:

- **Advanced fusion:** Beyond simple operator fusion, kernels like FlashAttention-3 use hardware-conscious tiling and memory layouts tuned to GPUs such as NVIDIA H100.
- **Microscaling datatypes:** Emerging low-precision formats (FP4, MXFP4, NVFP4) enable:
  - Faster GEMM operations and lower memory footprint.
  - Competitive training and inference accuracy when combined with robust scaling, gradient estimation, and outlier handling (e.g., Random Hadamard transforms).
- **MoE-friendly quantization:** For mixture-of-experts (MoE) models, quantizing expert weights into FP4/MXFP4 can dramatically reduce memory usage, storing parameters effectively at around four bits while preserving utility.
- **Engine requirements:** To deploy these formats in production, inference engines must:
  - Provide FP4/MXFP4-aware kernels and cache layouts.
  - Integrate with hardware-specific features of modern accelerators (e.g., Blackwell, H100) to maximize utilization.
  - Support mixed-precision pipelines that combine ultra-low precision weights with higher-precision activations or accumulators where needed.

---

### 6. On-device Inference and Knowledge Distillation

The demand for **on-device** and **on-premise** inference is growing due to privacy, latency, and offline requirements:

- **From LLMs to SLMs:** Compact models (e.g., Llama 3.2, Gemma, Phi-3, Pythia) enable LLM-style capabilities on embedded systems, mobile devices, IoT endpoints, and single-GPU setups.
- **Edge-specific optimizations:**
  - Tolerance-aware compression, I/O recomputation pipelines, and chunk lifecycle management for mobile hardware.
  - Collaborative inference across multiple edge devices to share computational workloads.
  - 4-bit quantization and offloading of model weights, activations, and KV caches between GPU, CPU, and disk for resource-constrained environments.
- **Knowledge distillation (KD):**
  - KD compresses large “teacher” models into smaller “student” models while maintaining accuracy.
  - Different knowledge sources include labels, probability distributions, intermediate features, curated synthetic data, feedback signals, and self-filtered outputs.
  - Distillation can be applied during fine-tuning or over the full pre-training pipeline, via supervised learning, divergence-based losses, or RL-style optimization.
  - White-box KD leverages teacher logits and internal states for fine-grained alignment, while black-box KD (e.g., via APIs) relies only on final outputs and tends to be less sample-efficient.

Engines that support training loops can integrate KD directly; otherwise, they can still support light-weight distillation via student generation from teacher outputs.

---

### 7. Heterogeneous Hardware and Accelerator Support

LLM inference is no longer GPU-only. TPUs, NPUs, FPGAs, ASICs, and PIM/NDP platforms are increasingly relevant:

- **Diverse accelerators:** AWS Inferentia, Google TPU, AMD Instinct MI300X, Furiosa, Cerebras, and others offer varied architectures and memory systems.
- **Hardware-specific strategies:**
  - Optimal partitioning of prefill and decode phases.
  - Hardware-aware quantization, sparsity, and speculative decoding strategies that behave differently depending on batch size and memory hierarchy.
- **Software stacks:**
  - TPUs typically rely on XLA and JAX.
  - Other accelerators provide dedicated stacks (e.g., GroqWare/GroqFlow).
  - Some engines (e.g., vLLM) are starting to support multiple backends (TPU, AMD, Ascend, etc.), but full official integration is still limited.
- **Vendor-driven integration:** Because adapting engines to new hardware often requires deep modifications (runtime, compiler, kernel libraries), hardware vendors increasingly provide their own wrappers and forks tailored to their accelerators.

Broad heterogeneous support requires careful co-design across engines, compilers, runtimes, and hardware vendors.

---

### 8. Multimodal LLM Inference

Most existing inference engines are text-centric, but real-world intelligence requires multimodal capabilities:

- **Multimodal models:** Architectures like Qwen2-VL and LLaVA-1.5 process images, text, and potentially audio/video, requiring:
  - Efficient multimodal preprocessing pipelines.
  - Multi-stream parallel execution across different modalities.
- **Modality-aware compression:**
  - Standard quantization must be adapted so that modality-specific features are preserved.
  - Compression schemes should minimize information loss in visual/audio channels while still reducing memory and compute.
- **Hardware-accelerated multimodal decoding:**
  - Speculative decoding and other fast-decoding techniques should be extended to multimodal inputs.
  - Multimodal Rotary Position Embedding (M-RoPE) extends positional encodings to better capture relationships across modalities and sequences.

Inference engines must evolve beyond text-only assumptions to support these heterogeneous inputs and computations.

---

### 9. Alternative Architectures Beyond Transformers

Although Transformers still dominate, alternative and hybrid architectures are rapidly emerging:

- **Selective State Space Models (SSMs):** RetNet, RWKV, and Mamba replace or augment attention with state-space layers, enabling:
  - Linear-time processing of long sequences.
  - More memory-friendly scaling for long-context tasks.
- **Hybrid and MoE architectures:**
  - Jamba combines Mamba and Transformers with MoE to increase capacity while keeping active parameters manageable during inference.
  - IBM Granite 4.0 integrates Mamba-based and Transformer-based components to reduce memory usage by over 70% while maintaining competitive accuracy, and operates across various hardware (e.g., GPUs, NPUs).
- **Engine implications:** Future inference systems must:
  - Support non-Transformer primitives (state-space layers, different update rules, etc.).
  - Be flexible enough to incorporate hybrid graphs that mix attention, MoE, and SSM blocks.
  - Expose scheduling and memory policies that work for both standard Transformers and emerging architectures.

---

### 10. Security and Robustness in Inference

LLM inference introduces new security risks:

- **Threats:**
  - Prompt injection and jailbreak attempts that override system instructions.
  - Data leakage in sensitive domains such as finance and healthcare.
  - Generation of harmful, misleading, or malicious content.
- **Mitigation strategies:**
  - Robust training (e.g., adversarial training) to harden models against malicious inputs.
  - Runtime safeguards: content moderation, instruction guarding, and input sanitization to block or neutralize high-risk queries.
  - Service-level controls: role-based access control (RBAC), multi-factor authentication (MFA), short-lived access tokens, and strict logging/auditing policies.
- **Engine role:** Most engines currently focus on performance but rely on upstream or downstream filters and policies for security. A future direction is to treat security and robustness as first-class concerns within the engine itself (e.g., integrating moderation hooks and policy-aware routing).

---

### 11. Cloud Orchestration and Multi-node / Multi-agent Serving

Large-scale LLM services require robust orchestration and serving platforms:

- **Cloud-native deployment:**
  - Kubernetes for container orchestration and autoscaling.
  - Prometheus and Grafana for resource monitoring and visualization.
  - Ray, Triton, Hugging Face Spaces, and other frameworks for distributed serving and scheduling.
- **MoE and multi-agent scaling:**
  - As MoE and multi-agent workloads grow, serving moves from single device/node setups to multi-device, multi-node clusters.
  - Disaggregating attention and FFN modules, and overlapping them via ping-pong pipeline parallelism, can significantly increase GPU utilization and throughput for MoE models.
- **KV cache sharing and communication:**
  - KV cache reuse across models or agents (e.g., via offset-based reuse or cache projection and fusion) reduces redundant prefill computation and inter-model communication.
  - Enhanced collective communication libraries (beyond standard NCCL) with zero-copy transports, fault-tolerant All-Reduce, and optimized AllToAll-like primitives improve performance in large multi-node environments.

As LLM services scale to tens or thousands of GPUs and multiple agents, inference engines must incorporate capabilities like distributed expert placement, KV cache sharing, and high-performance communication to meet real-world service-level objectives.

---

In summary, future LLM inference engines must evolve from “fast Transformer executors” into **general-purpose, alignment-aware, secure, and hardware-conscious platforms** that can:

- Handle extremely long contexts and complex reasoning.
- Support multimodal and alternative model architectures.
- Run efficiently on heterogeneous hardware and edge devices.
- Integrate alignment, security, and cloud orchestration as first-class features.

This holistic view of optimization—across models, engines, hardware, and serving platforms—will be crucial for building robust, scalable LLM systems.


## 🤝 Contributing

We welcome community contributions! Feel free to:

- Add new inference engines, serving gateways, or papers
- Update benchmarks or hardware support
- Submit PRs for engine usage examples or tutorials

## ⚖️ License

MIT License. See `LICENSE` for details.


## 📝 Citation

```
@misc{awesome_inference_engine,
  author       = {Sihyeong Park, Sungryeol Jeon, Chaelyn Lee, Seokhun Jeon, Byung-Soo Kim, and Jemin Lee},
  title        = {{Awesome-LLM-Inference-Engine}},
  howpublished = {\url{https://github.com/sihyeong/Awesome-LLM-Inference-Engine}},
  year         = {2025}     
}
```

```
@article{10.1145/3803798,
author = {Park, Sihyeong and Jeon, Sungryeol and Lee, Chaelyn and Jeon, Seokhun and Kim, Byung-Soo and Lee, Jemin},
title = {A Survey on Inference Engines for Large Language Models: Perspectives on Optimization and Efficiency},
year = {2026},
issue_date = {February 2027},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
volume = {18},
number = {1},
issn = {2157-6904},
url = {https://doi.org/10.1145/3803798},
doi = {10.1145/3803798},
abstract = {Large Language Models (LLMs) are widely applied in chatbots, code generators, and search engines. Workload such as chain-of-thought, complex reasoning, and agent services significantly increase inference cost by invoking the model repeatedly. Optimization methods such as parallelism, compression, and caching have been adopted to reduce costs, but the diverse service requirements make it hard to select the right method. Recently, specialized LLM inference engines have emerged as a key component for integrating the optimization methods into service-oriented infrastructures. However, a systematic study on inference engines is still lacking. This article provides a comprehensive evaluation of 25 open source and commercial inference engines. We analyze each inference engine in terms of ease-of-use, ease-of-deployment, general-purpose support, scalability, and suitability for throughput- and latency-aware computation. Furthermore, we explore the design goals of each inference engine by investigating the optimization techniques it supports. In addition, we assess the ecosystem maturity of open source inference engines and handle the performance and cost policy of commercial solutions. We outline future research directions that include support for complex LLM-based services, support of various hardware, and enhanced security, offering practical guidance to researchers and developers in selecting and designing optimized LLM inference engines. We also provide a public repository to continually track developments in this fast-evolving field: .},
journal = {ACM Trans. Intell. Syst. Technol.},
month = oct,
articleno = {14},
numpages = {111},
keywords = {Large Language Model, Transformer, Inference Engine, Framework, Optimization}
}
```
