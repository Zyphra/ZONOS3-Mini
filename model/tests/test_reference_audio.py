"""Reference-audio decoding (zonos3.tts.audio._decode_audio_bytes) of the containers people upload."""

import shutil
import subprocess

import numpy as np
import pytest
from _audio import write_wav
from zonos3.tts.audio import _decode_audio_bytes

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

RATE, SECONDS = 44100, 10


@pytest.mark.parametrize("flags", [[], ["-movflags", "+faststart"]], ids=["index_last", "index_first"])
def test_m4a_decodes_wherever_its_index_is(tmp_path, flags):
    noise = np.random.default_rng(0).uniform(-0.3, 0.3, RATE * SECONDS).astype(np.float32)
    wav, m4a = write_wav(tmp_path / "clip.wav", noise, RATE), tmp_path / "clip.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-i", wav, "-c:a", "aac", "-b:a", "128k", *flags, str(m4a)], check=True)
    data = m4a.read_bytes()
    assert (data.index(b"moov") < data.index(b"mdat")) == bool(flags)

    audio, rate = _decode_audio_bytes(data)
    assert rate == RATE and audio.shape == (1, RATE * SECONDS)
    assert 0.1 < float(audio.std()) < 0.3
