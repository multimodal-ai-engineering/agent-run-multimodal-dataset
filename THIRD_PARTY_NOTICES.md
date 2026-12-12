# Third-party notices

This repository contains only its own source code (Apache-2.0, see `LICENSE` and `NOTICE`). It does not vendor or redistribute any of the packages or models below. Packages are installed by `pip` from their own distributions. Models are downloaded at runtime by `sentence-transformers` from the Hugging Face Hub, the first time `agentrun embed` runs, and are not included in this repo.

Licenses were read on 2026-12-11 from installed package metadata (`importlib.metadata`, the `License-Expression` field or license classifier) and from each model's card or source repository. Versions are the ones installed when this file was written. Check the upstream project for the version you install.

## Runtime dependencies

| Package | Version checked | License | Source |
|---|---|---|---|
| lancedb | 0.42.1 | Apache-2.0 (classifier: Apache Software License) | https://github.com/lancedb/lancedb |
| pyarrow | 26.0.1 | Apache-2.0 | https://arrow.apache.org/ |
| pillow | 13.0.0 | MIT-CMU | https://python-pillow.github.io/ |
| numpy | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | https://numpy.org |

## Optional dependencies (`[embed]` extra)

| Package | Version checked | License | Source |
|---|---|---|---|
| sentence-transformers | 6.3.0 | Apache-2.0 | https://www.sbert.net |
| torch (required by sentence-transformers) | 2.15.0 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | https://pytorch.org |
| transformers (required by sentence-transformers) | 5.27.1 | Apache 2.0 | https://github.com/huggingface/transformers |

## Default models (downloaded at runtime, not redistributed)

| Model | Used for | License | Where the license comes from |
|---|---|---|---|
| [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | text checks (Litmus, misread, Genome) | Apache-2.0 | `license: apache-2.0` in the model card |
| [sentence-transformers/clip-ViT-B-32](https://huggingface.co/sentence-transformers/clip-ViT-B-32) | screenshot checks and search | MIT (OpenAI CLIP) | The model card declares no license. It packages OpenAI's CLIP ViT-B/32 weights; OpenAI's CLIP repository (https://github.com/openai/CLIP) is MIT-licensed. OpenAI's model card also describes intended and out-of-scope uses: https://huggingface.co/openai/clip-vit-base-patch32 |

If you swap in other models with `agentrun.embed.index(text=..., image=...)`, their licenses apply instead.
