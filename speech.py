import gc
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_audio.audio_io import write as audio_write
from mlx_audio.tts.utils import load_model

VOICE_DESCRIPTION = (
    "A native woman in her thirties from Edinburgh, speaking contemporary "
    "Scottish Standard English with a soft, educated Edinburgh accent. "
    "Her speech is clearly rhotic, so the r is audible in words such as car, "
    "garden, first, turn, and morning. Use natural Scottish vowel qualities, "
    "not Received Pronunciation, London English, or North American English. "
    "The accent should be recognisably Scottish but not broad or theatrical. "
    "Use a warm, composed voice, natural conversational rhythm, and a medium pace."
)

REFERENCE_TEXT = (
    "Early on Thursday, Kirsty turned her car round near the university. "
    "After work, she carried a parcel through the garden, then asked whether "
    "the first train for Stirling would arrive before four."
)

CANDIDATE_DIR = Path("voice_candidates")
CANDIDATE_DIR.mkdir(exist_ok=True)

design_model = load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16")

candidate_files = []

for index in range(1, 7):
    result = list(
        design_model.generate_voice_design(
            text=REFERENCE_TEXT,
            language="English",
            instruct=VOICE_DESCRIPTION,
            # These are the documented/default sampling values.
            temperature=0.9,
            top_k=50,
            top_p=1.0,
            repetition_penalty=1.05,
        )
    )[0]

    candidate_file = CANDIDATE_DIR / f"edinburgh_{index:02d}.wav"

    audio_write(
        str(candidate_file),
        np.array(result.audio),
        result.sample_rate,
    )

    candidate_files.append(candidate_file)
    print(f"Saved candidate {index}: {candidate_file}")

    del result
    mx.clear_cache()

del design_model
gc.collect()
mx.clear_cache()

print("\nAudition the candidates before continuing.")
selection = int(input("Candidate to clone (1-6), or 0 to stop: "))

if selection == 0:
    raise SystemExit("Stopped without cloning a voice.")

if selection < 1 or selection > len(candidate_files):
    raise SystemExit("Invalid candidate number.")

reference_file = candidate_files[selection - 1]
print(f"Using reference: {reference_file}")

clone_model = load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16")

passages = [
    "Big brother, you're back!",
    "I have so many exciting things to tell you.",
    "Let's begin our adventure before the sun goes down.",
]

for index, text in enumerate(passages, start=1):
    result = list(
        clone_model.generate(
            text=text,
            ref_audio=str(reference_file),
            ref_text=REFERENCE_TEXT,
            lang_code="english",
        )
    )[0]

    output_file = f"speech_{index:02d}.wav"

    audio_write(
        output_file,
        np.array(result.audio),
        result.sample_rate,
    )

    print(f"Saved {output_file}")
    del result
