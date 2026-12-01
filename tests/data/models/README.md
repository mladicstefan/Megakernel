# Test fixtures, one set per model file

What one model file is expected to produce. A build configured with `MODEL_GGUF` registers
the tests that read these values only when a set here names that file; any other model of an
architecture with a decoder still gets every test that needs no stored value (the upload,
the checksums, the megakernel against the reference pass, the watchdog).

A set is `tests/data/models/<name>/`, where `<name>` is the GGUF's file name without
`.gguf`:

- `header_hash.txt`: the file's identity, one line, `0x` and 16 lowercase hex digits. It is
  the header hash `model.hpp` carries (XXH3 over the bytes before the tensor data, seeded
  with the file size), the one every run checks the file against. Get it with
  `build/gguf_architecture --header-hash <file.gguf>`, or from the `header hash` the engine
  prints. The configure finds the set by this hash, never by the name, and the test
  `fixtures.belong_to_the_model` fails when the engine was built for another hash; the tests
  that read the set then do not run.
- `<prompt-id>/manifest.json`: every tensor llama.cpp dumps for the prompt: name, layer (-1
  for `embd`, `result_norm` and `result_output`), position, shape in ggml order (ne0 first),
  dtype, file and sha256, plus the run settings (tag, threads, KV types, flash attention).
  It has no tensor data.
- `<prompt-id>/greedy.txt`: the 32 token IDs that `llama-simple -n 32` generates greedily
  after the prompt, re-tokenized from its text output.

The prompts are shared by every model, in `tests/data/prompts/<prompt-id>/`:

- `prompt.txt`: the raw prompt, with no chat template and no trailing newline. Qwen3's
  `tokenizer.ggml.add_bos_token` is false, so there is no BOS either.
- `tokens.txt`: llama.cpp's tokenizer output for the prompt, from
  `llama-tokenize -m Qwen_Qwen3-0.6B-bf16.gguf -p "$(<prompt.txt)" --ids --log-disable`
  at llama.cpp `b12200`. The tests that need no stored value decode these IDs too.

`MODEL=<file.gguf> tools/reference/run.sh <prompt-id>` regenerates the full dump in
`~/.cache/megakernel/reference/<tag>/<name>/<prompt-id>/` and checks it against these files.
`--update` rewrites `tokens.txt`, `manifest.json` and `greedy.txt`, and creates the set for a
new model; then write its `header_hash.txt`.
