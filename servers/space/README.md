---
title: ZONOS3 Mini
sdk: gradio
sdk_version: 6.17.3
python_version: "3.12.12"
app_file: app.py
pinned: false
short_description: Multilingual TTS with voice cloning and steering controls
startup_duration_timeout: 1h
# Downloaded into the image's HF cache at build time, so a restart or a wake from sleep does not fetch ~16 GB again:
# every file app.py resolves at startup (zonos3.utils.release: the LM folder, the codec and its keep2_plain head, the
# speaker encoder, the dual codec's teacher, Qwen3-ASR, FuseAlign). One missing here is still fetched at startup.
preload_from_hub:
  - Zyphra/ZONOS3-Mini lm/zonos3_mini/model.pth,lm/zonos3_mini/params.json,lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora.pt,lm/zonos3_mini/text_rows/pause_tokens_s5000.pt,lm/zonos3_mini/text_rows/pause_tokens_s5000.json,lm/zonos3_mini/tokenizer/superbpe8192.json,autoencoder/generator.pt,autoencoder/heads/keep2_plain/config_full_unfreezeall_mr_drop30_4x10.json,autoencoder/heads/keep2_plain/step_0050000.pt,autoencoder/teacher/config.json,autoencoder/teacher/model.safetensors,speaker_encoders/ownmect_s2/ckpt_0037.pth
  - Qwen/Qwen3-ASR-1.7B
  - Zyphra/fusealign fusealign-multilingual-cjkft-step2500.safetensors
models:
  - Zyphra/ZONOS3-Mini
---

# ZONOS3 Mini

The Zonos Voice Studio (Cast, Direct, Edit and the lite page) over the plain-PyTorch reference
implementation of ZONOS3 Mini, with every take and every speech edit generated on ZeroGPU.
Pronunciations can be typed in X-SAMPA between double square brackets, "I met [[S@vQn]]" (the release phoneme tokens),
and pauses as `<0.5>` after a word. "Phonemize selection" looks words up in the gold pronunciation lexicon (`lexicon/`);
words it lacks are guessed with espeak-ng (GPL-3.0, through `espeakng-loader`). Projects stay in your browser. LACI
(Project settings, or Advanced on the lite page) regenerates a take from where it skipped words, babbled or stopped early.

The lexicon is built from WikiPron (Wiktionary, CC BY-SA), CMUdict, ipa-dict and Britfone; `lexicon/manifest.json`
lists every source file with its URL and SHA-256.

The build downloads the weights (about 16 GB, `preload_from_hub`) into the image, so starts and wakes do not.

Source: `servers/space/` in Zyphra/ZONOS3, deployed with `servers/space/deploy.py`.
