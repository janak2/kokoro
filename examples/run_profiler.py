import os

import soundfile as sf
import torch
from torch.profiler import ProfilerActivity, profile

from kokoro import KPipeline

pipeline = KPipeline(lang_code="a")
text = """
[Kokoro](/kˈOkəɹO/) is an open-weight TTS model with 82 million parameters. Despite its lightweight architecture, it delivers comparable quality to larger models while being significantly faster and more cost-efficient. With Apache-licensed weights, [Kokoro](/kˈOkəɹO/) can be deployed anywhere from production environments to personal projects.
"""

# warmup
generator = pipeline("Hello, how are you?", voice="af_heart")
for i, (gs, ps, _) in enumerate(generator):
    print(i, gs, ps)

activities = [ProfilerActivity.CPU]
if torch.cuda.is_available():
    activities.append(ProfilerActivity.CUDA)

with profile(
    activities=activities,
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
    generator = pipeline(text, voice="af_heart")
    for i, (gs, ps, audio) in enumerate(generator):
        print(i, gs, ps)
        sf.write(f"{i}.wav", audio, 24000)

TRACES_DIR = os.path.join(os.path.dirname(__file__), "traces")
os.makedirs(TRACES_DIR, exist_ok=True)
prof.export_chrome_trace(os.path.join(TRACES_DIR, "profiler_trace.json"))
