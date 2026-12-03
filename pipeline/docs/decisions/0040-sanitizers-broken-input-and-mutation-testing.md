# 0040: Sanitizers, broken input and mutation testing

Date: 2026-12-01. Status: accepted (the owner's decision).

Three longer checks, run by hand and before a release (the development guide says how). None of
their code is in the normal build.

## Memory errors and undefined behavior: `make sanitize`
Each part's tests in a build of their own with AddressSanitizer and UndefinedBehaviorSanitizer. It found:
- **Reads that are not aligned**, when loading the weight file's table (`engines/llm/src/weightfile.cpp`). The
  Cortex-A76 allows them, C++ does not. Each entry is copied first now.
- No other report in the tests of the four parts.

**The audio is not the recorded one in that build.** The cause is how the compiler joins a multiplication
and an addition (`-ffp-contract`), which changes their rounding. With `-ffp-contract=off`, the normal
and the sanitized build give the same audio (one sentence). The normal build's audio does not change when the heap
(4 values) or the stack (2 values) is filled before use, so for that sentence there is no sign of values used before they
are set. In that build `engines_test.py` compares only 1 with 4 threads, and the wake word's test does not check that a draft is
ready in time: the build is too slow for it.

**No ThreadSanitizer, so data races are not looked for.** GCC 14.2's does not start on the Pi 5's standard
kernel: "unsupported VMA range", found 47 bits, supported are 39, 42 and 48, also with fixed addresses.
Another kernel and other tools were not tried, and the owner left it out.

## Broken input: `make fuzz`
`tools/checks/fuzz.py` changes small valid files at random, and `tools/checks/fuzz_inputs.cpp` reads them with the sanitizers:
WAV, the checkpoint, vocabulary, safetensors, GGUF, G4W and tokenizer files, JSON, and text for
the normalization, the sentence splitter, the wake word and both tokenizers. Each input is read or refused with an
error. In the first run (60 s a kind, about 934 000 inputs) nothing crashed, hung, leaked or read outside its data, but there
were 10 kinds of failure. One of the valid files had also shown one. Fixed:
- safetensors: 16-bit values that are not aligned (after a header of an odd length), and sizes and
  offsets that are no whole numbers from 0 to 2^53, which were converted without a check;
- the checkpoint: floats that are not aligned, integers of more than 8 bytes (an undefined shift), and
  a copy of 0 bytes from a null pointer;
- the checkpoint: strides of 0 let a file of 593 bytes ask for 16 GB. The random changes did not find
  this one: it was found by reading the code, and shown without the new check. A tensor may not
  have more elements than its file has bytes now;
- the speech tokenizer: an `unk_id` that is no token of its vocabulary.

Valid files load as before. After these fixes, 100 s a kind (about 1.8 million inputs, the texts also
through the installed models' tokenizers) found only the failure that was left:
- **JSON with text that is not valid UTF-8** (`engines/llm/src/json.cpp`, now `engines/common/src/json.cpp`). After a broken first byte, the writer
  took the next bytes into one character, so letters were lost, and it could write a lone surrogate, which
  the reader refuses. Each broken part is written as U+FFFD now, and what follows is kept (the owner's
  decision). All 1 112 064 valid characters are written as before, and 300 000 random
  byte strings as Python's own replacement writes them.

Of each failure fixed, an input is in `tools/checks/found_inputs/`, and `make test` reads them all with the sanitizers.
The daemon's socket messages as a whole are not covered, only their JSON.

## Mistakes the tests do not notice: `make mutation`
`tools/checks/mutation.py` makes one small mistake at a time in the sentence splitter, the wake word's
matching and the tool specs (which had no test of their own without the models before
`tool_spec_test.py`), and runs their tests. Text in quotes is not changed. Mistakes noticed, of those that compile:

| | first | with more test cases |
|---|---|---|
| `sentences.cpp` | 151 of 232 | 187 of 232 |
| `wake.cpp` | 54 of 78 | 70 of 78 |
| `_tools.py` | 82 of 94 | 84 of 94 |

Only tests were added; the code is the same. Most of the mistakes left change nothing that can be seen,
such as reading the zero that ends a string; a few of the splitter's are small gaps. The splitter's expected
output has its known limits, too: a sentence that ends in a number is not split from the next one
("15. Mai"), and an initial is ("A. Meier").
