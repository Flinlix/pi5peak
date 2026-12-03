# 0018: The cross-check with the owner's GPU stack, and a Pi 5 survey

Date: 2026-11-27. Status: measured; the owner's decisions on the survey below.

The owner's other assistant runs on one RTX 3090 (hand-written C++/CUDA, the same rules: exact
tricks only, every decision a record). Its records were read for what could apply here; each
candidate was measured on this Pi and kept only if faster. None was:

| candidate | measured | record |
|---|---|---|
| the LLM's draft length by expected tokens per ms (from verify costs per row count and an acceptance table per confidence), against the confidence stop | 3 to 5 % faster in a replay on the probe's logs, but in the pipeline later first audio in German and Spanish and 21 underruns against 6 | llm 0017, rejected |
| reading the engines' weight files ahead in parallel at start | no difference: a cold start (23.3 s, 2.0 GB) is the SD card's reading time | 0017, rejected |
| `mlock` of the LLM's hot weights on a 4 GB Pi | no measurable gain with 3.5 GB available | 0017, not the default |
| a provably exact LM-head screen (rescore every row whose bound could reach the best) | the bound reaches nearly every row of the 262144 in every state | llm 0018, rejected |
| a shared speech recognition number with the GPU engine of the same model | the FLEURS lists, transcripts and scoring exported; the fp32 reference completed (5.19 % German, 5.41 % English) | stt 0002, `engines/stt/results/2026-11-27-fleurs/` |

## The Pi 5 survey

From two research passes of the GPU stack (2026-11-27); checked here where it could be:

- **The firmware's SDRAM settings and the kernel's NUMA interleave** (10 to 20 % memory speed
  claimed, not an overclock): already in effect. The bootloader (2026-01-21) enables banklow
  (and with it NUMA) by default since its 2024-12-07 release and has the tuned per-bank refresh
  of the 8 GB Pi 5 from before; the kernel runs `numa=fake=8` with interleave. `gemv_bw` gives
  13.81, 13.92 and 12.25 GB/s on 1, 2 and 4 threads, as in llm decision 0006 (13.64, 13.82 on
  1, 2). Nothing to switch on.
- **An NVMe HAT for the cold start:** the SD card gives 95 MB/s; a cold start reads 2.0 GB
  (decision 0017). The owner: not now.
- **Phonon 31M English** (Apache-2.0; the 40m models are CC BY-NC 4.0): the same architecture as
  the 40m with 6 flow layers instead of 9 and the same codec. In a scratch copy of the TTS engine
  with 6 layers, the 20 sentences of the English benchmark replies (voice Zoey, the same seed): the
  speech recognizer heard 0 of their 321 words wrong (the 40m: 1); first audio on 4 threads
  35 ms against 49 (median), a frame on 1 thread 30.9 against 32.5 ms (the codec, the same in
  both, is most of a frame). The owner kept the 40m only if it sounded better; in seven
  blind pairs (`engines/tts/build/listen_31m/`) they heard no difference, so English speaks with the 31M
  (tts decision 0006). (`results/2026-11-27-survey/phonon31m/`: the sentences, the
  times, the transcripts.)
- **Google's LiteRT-LM weights of E2B** (`litert-community/gemma-4-E2B-it-litert-lm`,
  `gemma-4-E2B-it.litertlm`; `results/2026-11-27-survey/litert_e2b_decode_inventory.txt`): the text decoder's
  `decode` graph holds 742 MiB of weights, all with one symmetric scale per row: 2 bits for the
  MLPs of the 20 layers whose MLP is 12288 wide and for the LM head (1535 M weights), 4 bits for
  attention and the 15 narrower MLPs (703 M), 8 bits for the per-layer embedding gate and
  projection (41 M). This engine reads about 1.20 GB of weights a token (the layers 1056 MB, the
  2-bit screen 126 MB, the per-layer projection 15 MB; its `.g4w` index), theirs 778 MB, so at the
  DRAM roofline their weights would decode about a third faster. They are a different quantization
  of the model, below the 4-bit floor (2 bits for most of the weights, the LM head without
  rescoring), so their quality would have to be measured against QAT Q4_0 first; that needs a
  loader and a kernel for 2 bits per row. The owner: no (the 4-bit floor stays). Their card's own
  Pi 5 figure is 7.6 tokens/s decode (4 threads); this engine decodes about 10.4 tokens/s on 2
  threads before drafting (llm decision 0005).
- Not probed here (the survey found them slower or not applicable on this CPU): the VideoCore
  VII GPU, Hailo-10H and AX8850 HATs, T-MAC, bitnet.cpp, MNN, ExecuTorch, MLC, PowerInfer-2.
  Nothing published was found faster than this pipeline on a Pi 5.
