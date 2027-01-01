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
Tested with short streamed chat, a tool call and a single image. Full context
and agent task quality have not been benchmarked.
