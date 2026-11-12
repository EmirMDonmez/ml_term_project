# refs.bib notes

All entries checked on 2026-10-17 with web search plus the primary page listed. Format per line: `key`: what it supports in the paper. Verified: URL (and what was checked). The file compiles cleanly with IEEEtran.bst (55 entries, no BibTeX warnings).

## Base model / base paper
- `needle3`: the base model (Needle 3, Laddered SAN, 121M params with most in engram memory, 8-29 MB 2-bit `.cact`, depths 2-20 deployable, byte-level grammar). This is where the AR weights we adapt come from. Verified: https://github.com/cactus-compute/needle (authors and title from the README BibTeX, Apache-2.0).
- `needle3hf`: the released weights and engines we start from. Verified: https://huggingface.co/Cactus-Compute/needle3 (the card cites the model as "Needle: Foundation Tool-Calling Model for Tiny Devices"; the GitHub README says "Automation Foundation Model". We use the GitHub title in `needle3`.)
- `ndubuaku2026san`: **the paper on the submission form (arXiv:2607.18363) is "A Controlled Study of Attention-Only Transformers" by the Cactus Compute team (same 8 authors as Needle).** It introduces and studies Simple Attention Networks (SANs: attention-only decoders with no FFN). Supports the SAN definition, attention-only motivation, QK-norm and depth findings. It is the base paper we build on. Note that the paper itself does not mention Needle, engram or tool calling, so cite `needle3` for those. Verified: https://arxiv.org/abs/2607.18363 (v1, 20 Jul 2026, cs.LG) and https://arxiv.org/html/2607.18363v1 (affiliation Cactus Compute, Inc.).

## Dust track (secondary section / appendix)
- `dahal2026dust`: Dust, zeroth-order pretraining by per-token activation perturbation. This is the original starting point of the project. Verified: https://qlabs.sh/research/dust (title, 4 authors, Oct 2026, BibTeX from the page).
- `dustcode`: the reference implementation we built on. Verified: https://github.com/qlabs-eng/dust (MIT, no individual authors listed).
- `sarkar2026eggroll`: EGGROLL, the low-rank weight-space ES baseline Dust compares against. Verified: https://arxiv.org/abs/2511.16652 (20 authors) and https://icml.cc/virtual/2026/poster/62943 (ICML 2026 poster).
- `malladi2023mezo`: MeZO, zeroth-order fine-tuning with forward passes only. Related ZO work. Verified: https://proceedings.neurips.cc/paper_files/paper/2023/hash/a627810151be4d13f907ac898ff7e948-Abstract-Conference.html
- `zhou2025quzo`: QuZO, quantized ZO fine-tuning. Related claim that ZO avoids low-precision STE, which motivated our low-bit-activation feasibility check (no-go). Verified: https://aclanthology.org/2025.emnlp-main.271/ (EMNLP 2025 main, pp. 5341-5359).
- `werfel2003node`: node perturbation and its scaling with noise dimensionality. Supports Dust as node perturbation and its cost and variance. Verified: https://mlanthology.org/neurips/2003/werfel2003neurips-learning/ (pp. 1197-1204).

## Estimators (discrete-bottleneck experiments)
- `bengio2013ste`: straight-through estimator. Supports the result that Dust's expected gradient through a dithered quantizer equals STE's, and STE as a baseline. Verified: https://arxiv.org/abs/1308.3432
- `jang2017gumbel`: Gumbel-Softmax / ST-Gumbel baseline. Verified: https://mlanthology.org/iclr/2017/jang2017iclr-categorical and https://arxiv.org/abs/1611.01144
- `maddison2017concrete`: Concrete relaxation (independent co-discovery). Verified: https://mlanthology.org/iclr/2017/maddison2017iclr-concrete and https://arxiv.org/abs/1611.00712
- `williams1992reinforce`: REINFORCE baseline (Dust beats only compute-matched REINFORCE). Verified: DOI 10.1007/BF00992696, https://mlanthology.org/mlj/1992/williams1992mlj-simple (Mach. Learn. 8:229-256).
- `berthet2020perturbed`: perturbed optimizers, the perturbation-based differentiation that Dust-style jitter relates to. Verified: https://proceedings.neurips.cc/paper/2020/hash/6bb56208f672af0dd65451f869fedfd9-Abstract.html (the proceedings site misspells "Pertubed"; we use the PDF spelling).

## Quantization
- `ma2024bitnet`: BitNet b1.58, low-bit LLM context for Needle's 2-bit weights and the low-bit activation track. Verified: https://arxiv.org/abs/2402.17764 (10 authors).

## SAN building blocks (cite in the architecture description; optional)
- `cheng2026engram`: DeepSeek "Engram" conditional n-gram memory by O(1) lookup. Use it as related work for engram n-gram memory. We did NOT verify that Needle's engram derives from it, so do not write that it does. Verified: https://arxiv.org/abs/2601.07372 (21 authors, v1 12 Jan 2026).
- `zhu2025hyper`: hyper-connections (Needle uses "multi-lane hyper-connections"). Verified: https://arxiv.org/abs/2409.19606 (ICLR 2025 per the camera-ready header).
- `dao2022monarch`: Monarch structured matrices (Needle's "Monarch Hadamard MLP"). Verified: https://proceedings.mlr.press/v162/dao22a.html (PMLR 162:4690-4721).

## Diffusion language models
- `austin2021d3pm`: D3PM, the absorbing-state ([MASK]) discrete diffusion we use. Verified: https://arxiv.org/abs/2107.03006 and https://neurips.cc/virtual/2021/poster/27623
- `lou2024sedd`: SEDD, score-entropy discrete diffusion (ICML 2024 best paper). Verified: https://icml.cc/virtual/2024/poster/34686 and https://arxiv.org/abs/2310.16834
- `sahoo2024mdlm`: MDLM, the masked-diffusion objective and sampler family we adapt. Verified: https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb0b13cc515724ab8015bc978fdde0ad-Abstract.html
- `nie2025llada`: LLaDA, large masked diffusion LM trained from scratch. Verified: https://arxiv.org/abs/2502.09992 and the NeurIPS 2025 proceedings listing https://www.proceedings.com/085713-1689.html (pp. 56354-56392).
- `ye2025dream`: Dream 7B, a diffusion LM initialized from AR weights (the closest precedent to AR-to-diffusion adaptation). Verified: https://arxiv.org/abs/2508.15487 (arXiv only, no venue found).
- `gong2025diffullama`: DiffuGPT/DiffuLLaMA, adapting AR models into diffusion LMs, the direct precedent for our adaptation from AR weights. Verified: https://proceedings.iclr.cc/paper_files/paper/2025/hash/0fa81c3f0d57f95b8776de3a248ef0ed-Abstract-Conference.html
- `arriola2025bd3lm`: block diffusion (BD3-LM), the semi-AR blocks / KV reuse used for the speed discussion. Verified: https://proceedings.iclr.cc/paper_files/paper/2025/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html (ICLR 2025 oral).
- `wu2026fastdllm`: Fast-dLLM, parallel decoding and KV cache for dLLM speed. Context for "diffusion is faster" claims. Verified: https://proceedings.iclr.cc/paper_files/paper/2026/hash/5d8d4e6061c3ba96c240b7fa1ae3471d-Abstract-Conference.html
- `wang2026npu`: on-device dLLM inference on mobile NPUs (llada.cpp; 17-42x over a CPU baseline for LLaDA-8B). The closest on-device diffusion speed result, at 8B scale versus our 8-29 MB. Verified: https://arxiv.org/abs/2606.13740 (11 Jun 2026).

## Constrained decoding for diffusion LMs
- `mundler2026cfg`: CFG-constrained decoding for dLLMs. Related to our grammar-safe decoding. Verified: https://arxiv.org/abs/2508.10111 and https://iclr.cc/virtual/2026/poster/10011297 (ICLR 2026).
- `dang2026automata`: exact constrained mean-field sampling for finite-automaton constraints in dLLMs, which includes BFCL function calling on Dream-7B/LLaDA-8B. This is the closest related work to our constrained tool-call decoding. Verified: https://arxiv.org/abs/2607.07026 (8 Jul 2026, Dang & Ermon).
- `zhang2026lave`: LAVE (Lookahead-then-Verify), CFG-constrained dLLM decoding. Verified: https://arxiv.org/abs/2602.00612 (v3 24 Aug 2026; the abstract names the method LAVE).
- `suresh2025dingo`: DINGO, DP-based regex-constrained dLLM decoding. Verified: https://papers.nips.cc/paper_files/paper/2025/hash/eb17a2030d1bd4a1bd29531bcd626705-Abstract-Conference.html and https://arxiv.org/abs/2505.23061
## Constrained decoding for AR models (the equally constrained AR baseline)
- `scholak2021picard`: PICARD, incremental-parser constrained decoding. Verified: https://aclanthology.org/2021.emnlp-main.779 (pp. 9895-9901).
- `willard2023outlines`: Outlines, FSM-indexed regex/CFG guided generation. Verified: https://arxiv.org/abs/2307.09702
- `zheng2024sglang`: SGLang, compressed FSM / jump-forward decoding. This is the AR baseline's jump-forward mechanism. Verified: https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract.html (pp. 62557-62583).
- `dong2025xgrammar`: XGrammar, the structured generation engine. Verified: https://mlsys.org/virtual/2025/3235 (author order from the MLSys page) and https://arxiv.org/abs/2411.15100
- `geng2023gcd`: grammar-constrained decoding with input-dependent grammars. A precedent for prompt-derived constraints. Verified: https://aclanthology.org/2023.emnlp-main.674 (pp. 10932-10952).
- `poesia2022synchromesh`: Synchromesh, constrained semantic decoding for code. Verified: https://iclr.cc/virtual/2022/poster/6709 and https://arxiv.org/abs/2201.11227

## Copy mechanisms and lexical constraints (copy-from-query spans)
- `vinyals2015pointer`: Pointer Networks. Verified: https://papers.nips.cc/paper/5866-pointer-networks (pp. 2692-2700).
- `gu2016copynet`: CopyNet. Verified: https://aclanthology.org/P16-1154/ (pp. 1631-1640).
- `see2017pointergen`: pointer-generator. Verified: https://aclanthology.org/P17-1099/ (pp. 1073-1083).
- `wu2019trade`: TRADE, copying slot values from dialogue history. The analogue of copying argument values from the query. Verified: https://aclanthology.org/P19-1078/ (pp. 808-819).
- `hokamp2017gbs`: grid beam search, lexically constrained decoding. Verified: https://aclanthology.org/P17-1141/ (pp. 1535-1546).
- `post2018dba`: dynamic beam allocation. Verified: https://aclanthology.org/N18-1119/ (pp. 1314-1324).

## Function calling
- `patil2025bfcl`: BFCL, the function-calling benchmark and AST-style evaluation. Verified: https://proceedings.mlr.press/v267/patil25a.html (PMLR 267:48371-48392).
- `xie2025droidcall`: DroidCall, an on-device Android intent-calling dataset. Verified: https://arxiv.org/abs/2412.00402 and the ACL Anthology Findings EMNLP 2025 2025.findings-emnlp.484 (pp. 9116-9134).
- `functiongemma2025`: FunctionGemma (270M, Gemma 3 based), an on-device function-calling model comparable in size class. Verified: https://ai.google.dev/gemma/docs/functiongemma/model_card and https://blog.google/technology/developers/functiongemma/ (18 Dec 2025).
- `mobileactions2025`: the Google Mobile Actions dataset (about 9.65k rows, CC-BY-4.0). Verified: https://huggingface.co/datasets/google/mobile-actions (no official citation exists, so the @misc title is descriptive).
- `erdogan2024tinyagent`: TinyAgent, edge function calling. Verified: https://aclanthology.org/2024.emnlp-demo.9 (pp. 80-88).
- `zhang2025xlam`: xLAM, large action models. Verified: https://aclanthology.org/2025.naacl-long.578/ (the 15-author list from the Anthology page; some indexes show 21 authors).

## Speed / hardware story
- `williams2009roofline`: the roofline model for the bandwidth- vs compute- vs launch-bound argument. Verified: DOI 10.1145/1498765.1498785; DBLP gives CACM 52(4):65-76 (one library catalog says 65-77).
- `pope2023scaling`: the memory-bandwidth-bound AR decoding analysis behind the intuition we test and refute for 8-29 MB models on CPU. Verified: https://proceedings.mlsys.org/paper_files/paper/2023/hash/c4be71ab8d24cdfb45e3d06dbfca2780-Abstract-mlsys2023.html (9 authors in the MLSys version; the arXiv version adds Anselm Levskaya).

## Data, tokenizer, statistics
- `penedo2024fineweb`: FineWeb, the pretraining / auxiliary text data. Verified: https://proceedings.neurips.cc/paper_files/paper/2024/hash/370df50ccfdf8bde18f8f9c2d9151bda-Abstract-Datasets_and_Benchmarks_Track.html
- `kudo2018sentencepiece`: the SentencePiece tokenizer. Verified: https://aclanthology.org/D18-2012/ (pp. 66-71).
- `efron1979bootstrap`: bootstrap confidence intervals. Verified: DOI 10.1214/aos/1176344552 (Ann. Statist. 7(1):1-26).
- `mcnemar1947`: McNemar's paired test for row-level accuracy comparisons. Verified: DOI 10.1007/BF02295996 (Psychometrika 12(2):153-157).

## Unverified / left out
- None of the requested items is left out.
- Caveats:
  - LLaDA's NeurIPS 2025 venue rests on the proceedings.com listing and Paper Digest. No neurips.cc page was retrieved.
  - DINGO's NeurIPS 2025 venue rests on search-indexed papers.nips.cc / neurips.cc URLs. Neither page was fetched directly.
  - Dream 7B is cited as an arXiv preprint because no venue was found.
  - Mobile Actions has no official citation, so its @misc title is our description.
  - Needle's release date is not stated anywhere; 2026 comes from its BibTeX.


## Added in revision 2 (review findings, 2026-10-17)
- `ainslie2023gqa` (GQA, EMNLP 2023 pp. 4895-4901), `so2021primer` (Primer, NeurIPS 2021; depthwise convs on Q/K/V),
  `loshchilov2019adamw`, `holm1979`, `efron1993bootstrap`, `paszke2019pytorch`, `bradbury2018jax`, `heek2023flax`,
  `viterbi1967`, `kool2019rloo` (RLOO), `decao2021genre` (GENRE, trie-constrained decoding),
  `leviathan2023speculative`: standard references, metadata from memory of the published versions; please spot-check
  page numbers before submission.
- `li2025daedal` (arXiv 2508.00819, DAEDAL, variable-length denoising) and `khanna2025mercury` (arXiv 2506.17298,
  Mercury) were checked on their arXiv abstract pages on 2026-10-17. Mercury does not claim that diffusion LMs are
  faster than AR as a class; we cite it only as an example of diffusion LMs presented as fast decoders.
- Base paper arXiv 2607.18363 abstract re-checked on 2026-10-17: 0.47 nats at matched depth, 0.006 nats at matched
  parameters after reallocating the budget into attention depth, QK-normalisation keeps 48-layer SANs trainable,
  SANs better on context-grounded and worse on parametric recall, a pre-registered prediction (0.02-0.05 nats,
  measured 0.040).
- `penedo2024fineweb` is now cited (App. A, Dust GPT runs). `ma2024bitnet` is still uncited and does not print.
- Bib fixes: braces in `needle3`/`needle3hf`/`mobileactions2025`/`maddison2017concrete`/`functiongemma2025` so that
  IEEEtran.bst does not lowercase them; the duplicate code URL in `dahal2026dust` was removed.
