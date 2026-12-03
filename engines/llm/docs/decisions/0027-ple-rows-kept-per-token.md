# 0027. The PLE inputs of the last 512 tokens are kept

Date: 2026-11-28. Status: accepted (measured; exact).

Each forward starts with the per-layer embedding (PLE) inputs of its tokens: the token's row of
the per-layer table (Q4, 35 x 256 values), and the projection of its scaled embedding (a Q8
matrix of 14.6 MB, read whole for any number of tokens), normed and added. Both depend on the
token id alone, so a token's 8960 final values are the same every time it comes.

Now the model keeps them for the last 512 tokens it saw (`ModelOptions::ple_cache`, 35 KB each,
18 MB; the least recently used goes first). A forward of at most 8 tokens whose rows are all kept
copies them and skips the table, the projection and its two barriers; any other forward computes
as before and keeps its tokens' rows. The kept rows are the bits computed before, so the result is
bitwise the same.

Measured with `build/fwd_bench` at position 2400, 3 threads, 9 times in each run, four runs each,
alternating, the range of the runs' medians (the shapes' tokens repeat, so with the keeping on
every row is kept):

| rows | computed | kept |
|---|---|---|
| 1 | 102.3 to 103.3 ms | **99.0 to 99.3 ms** |
| 2 | 112.7 to 116.2 ms | **108.7 to 111.8 ms** |
| 4 | 141.7 to 144.7 ms | 140.6 to 146.0 ms |

About 4 ms for 1 and 2 rows. The phase itself takes 1.3 ms of a 1-row forward (`G4_PROFILE`,
"embed+ple"; the projection's 14.6 MB are about 1.1 ms of DRAM); the rest of the difference shows
in the phases after it, which this did not explain. With 4 rows the difference is inside the
spread.

How often all rows are kept, in `g4 bench bench/conversation.txt --live 300 --eager --stt-late`
(every forward of the run: partial prefills, speculation, the replies): 206 of 495 forwards with
256 tokens kept, 215 of 512 with 1024, 218 of 511 with 4096. The size hardly matters, so 512.

Exactness: with the keeping on, the candidates and hidden states of `fwd_bench --dump` (every
timed forward, 1 to 5 rows and the first pass) are byte for byte those of the build before;
`g4 bench` leaves the same cache and replies with stale drafts, `--no-stale` and `--no-mtp`;
`tests/session_test.cpp` passes.
