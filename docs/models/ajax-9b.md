# Ajax 9B on an RTX 5080 (experimental)

This build specializes the q27 library for the 32 text layers of Ajax.
Keep it in its own build directory. The default build still targets the 27B model.
The adapter is required. Speculative decoding is disabled because the 27B
drafts are incompatible and the embedded MTP layer is skipped.

Use the project's CUDA and frontend prerequisites. Get the Q4_K_M base, F32
adapter and F16 projector from [Ajax-9B-GGUF](https://huggingface.co/pewdsiepie/Ajax-9B-GGUF).
The projector conversion needs numpy and llama.cpp's gguf-py.
From the checkout, with the three files in $AJAX and a CUDA compiler on PATH, run

```bash
cmake -S engine -B engine/build-ajax -DQJET_AJAX_9B=ON
cmake --build engine/build-ajax --target q27 -j6
python scripts/ajax_mmproj.py "$AJAX/mmproj-ajax-f16.gguf" "$AJAX/mmproj-BF16.gguf"
mkdir -p engine/build-ajax/profiles
sed "s|/path/to/ajax|$AJAX|g" scripts/ajax.example.toml >engine/build-ajax/profiles/ajax.toml
echo 'profile = "ajax"' >engine/build-ajax/ajax.toml
export QJET_AJAX_9B=1 QJET_LIB="$PWD/engine/build-ajax"
export QJET_CONFIG="$QJET_LIB/ajax.toml"
python frontend/server.py --host 127.0.0.1 --port 8000
```

The OpenAI-compatible model ID is `ajax-9b-qjet`. The profile sets a 9.5 GiB
engine budget with FP8 KV and vision, 65,536 tokens and two sequence slots.
Tested with streamed chat, a tool call and a single image. Full context
and agent task quality have not been benchmarked.

## Cache sizing and validation

The example requests 135,168 KV tokens for two 65,536-token sequences plus
headroom. The engine rounds to blocks and adds parking space. The 2 GiB
state cache holds fewer reusable prefix checkpoints than the default 4 GiB.
For workloads that revisit many different long histories, compare cache hits
before adopting this profile.

On an RTX 5080 with the Q4_K_M base and FP8 KV, the engine reported 8.413 GiB
of planned device memory and 3.982 GiB of pinned host capacity. Without
the two cache limits the same build reported 9.226 and 5.994 GiB respectively.
These are engine allocations, not system-wide peak usage.

With the server running on its own port, run

```bash
python scripts/needle_test.py --base-url http://127.0.0.1:8000 --tokens 8000,56000
```

With seed 0 both configurations retrieved 8/8 codes at 8,213 tokens and
7/8 at 56,332 tokens. Both miscopied the same digit. Two concurrent requests
with a shared prefix and 60,036 tokens each returned distinct correct answers
on the smaller profile. The scheduler reused part of the prefix for the second
request. This does not establish throughput for independent full contexts.
