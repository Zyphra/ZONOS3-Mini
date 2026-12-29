"""zonos3.tts.sampler.sample_tts on a batch: every request is sampled with its own settings."""

import torch
from zonos3.tts.sampler import sample_tts

N_CB, CODEBOOK = 4, 64
EOA, PAD, V = CODEBOOK, CODEBOOK + 1, CODEBOOK + 2
# (top_k, top_p, min_p); top_k = CODEBOOK, top_p = 1 and min_p = 0 turn a filter off
SETTINGS = [(40, 0.69, 0.0), (CODEBOOK, 1.0, 0.0), (1, 1.0, 0.0), (CODEBOOK, 0.3, 0.0), (CODEBOOK, 1.0, 0.5)]


def _sample(logits, settings, seeds):
    top_ks, top_ps, min_ps = zip(*settings)
    batch = len(settings)
    return sample_tts(
        logits,
        torch.ones(batch),
        torch.tensor(top_ks),
        torch.tensor(top_ps),
        torch.tensor(min_ps),
        codebook_size=CODEBOOK,
        audio_pad_id=PAD,
        stop_token_ids=torch.full((batch,), EOA),
        text_vocab=99,
        generators=[torch.Generator().manual_seed(s) for s in seeds],
    )


def test_a_request_samples_the_same_codes_alone_and_batched():
    logits = 2.0 * torch.randn(len(SETTINGS), N_CB, V, generator=torch.Generator().manual_seed(0))
    for step in range(50):
        seeds = [100 * step + i for i in range(len(SETTINGS))]
        batched = _sample(logits, SETTINGS, seeds)
        for i, settings in enumerate(SETTINGS):
            alone = _sample(logits[i : i + 1], [settings], seeds[i : i + 1])
            assert torch.equal(batched[i], alone[0]), settings
