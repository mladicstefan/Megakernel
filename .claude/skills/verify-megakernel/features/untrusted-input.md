# Untrusted input

A GGUF file is untrusted, and its text ends up compiled into the engine. gguf2hpp either
writes every string from the file byte-exactly inside a literal, skips a key it cannot name
(only a count of skipped keys reaches the header), or refuses the file with an error that
names the key. It never emits a header that compiles into something other than the file's
content.

## Sub-features

- `ut-escape`: tensor names and string values containing `"`, `\`, a newline, `*/`, `??=`,
  NUL, or a literal `\x41B` round-trip byte-exactly.
- `ut-bad-key`: a key with a segment that is not an identifier (`evil.b-c`, `evil.1a`) is
  skipped; the header holds a count of skipped keys and none of the key's text.
- `ut-nested-key`: a key under another key's value (`general.license` and
  `general.license.link`) is skipped, in either file order, so no name is both a value and a
  namespace; the shorter key keeps its value. Two keys with one name are both skipped (the
  reader already refuses such a file). Covered by `SkipsKeysUnderAValue` and
  `SkipsRepeatedKeys` in `tests/gguf/emitter_test.cpp`; Qwen3.5-9B has one such key.
- `ut-nonfinite`: a NaN or inf float value is refused.
- `ut-layer-table`: a layer table over 65536 slots (layers x fields) is refused, so a file
  that gives each layer its own field cannot make a header quadratic in its tensors. Covered
  by `RejectsLayerTableTooLarge` in `tests/gguf/emitter_test.cpp` (257 layers x 257 fields
  fails with `the layer table would be 257 layers x 257 fields, more than 65536 slots`;
  256 x 256 passes); `craft` has no kind for it.
- `ut-zero-tensors`: a file with no tensors gives a valid header with an empty table.

## How to get to it (user POV)

- Run gguf2hpp on a GGUF file from someone else: a download, or a file written by another
  tool.

## Driving it with verify.sh

Preconditions:

- Doctor passes, including `ok gguf-py venv`.
- `S=${TMPDIR:-/tmp}/megakernel-verify/<id>`.

- **Hostile strings.** Run `f=$(RUN_ID=<id> $V craft evil-strings evil)`, then
  `RUN_ID=<id> $V gen $f evil`. Expect `exit=0`.
- **Byte-exact.** Run
  `RUN_ID=<id> $V compile build/verify-evidence/<id>/evil.hpp evil $f.check.hpp`. Expect
  `g++=0 nvcc=0` and `probe: tensors=7 first=q"uote bytes=4`. The check file holds the
  expected bytes as char arrays and `static_assert`s each tensor name against them.
- **Negative control.** Change one byte in a copy of the check file:
  `sed 's/{113, 34/{113, 35/' $f.check.hpp > $S/broken.check.hpp`. Then run `compile` with
  it as `evilneg`. Expect `g++=1`, and `static assertion failed` in `evilneg.gcc.log`. This
  proves the check is included and can fail.
- **Bad keys.** For each of `bad-key` and `digit-key`, run `craft`, `gen`, then `compile`.
  Expect `exit=0`, `g++=0 nvcc=0`, the line
  `// 1 metadata key(s) skipped: a part is not a C++ identifier, ...` in the header, and no
  `b-c` (or `1a`) in it.
- **Non-finite.** Run `craft nonfinite`, then `gen`. Expect `exit=1` and
  `metadata key "evil.scale": inf and NaN have no literal`.
- **Zero tensors.** Run `craft zero-tensors`, `gen`, then `compile`. Expect `exit=0`,
  `g++=0 nvcc=0`, and `probe: tensors=0`.

## Gotchas

- gguf-py writes strings as UTF-8, so `craft` can't produce invalid UTF-8 or a lone byte
  0xFF. Those are covered by `tests/gguf/emitter_test.cpp` on hand-built models. A
  file-level check would need patching the bytes after writing.
- Key segments that are C++ keywords are an accepted shortcut: the header fails to compile
  instead of the tool skipping the key. Don't report them as new findings.
- The negative control must fail on g++. If it compiles, the check file wasn't included,
  and the byte-exact proof is void.
