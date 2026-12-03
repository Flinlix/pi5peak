# 0004: TTS starts with the whole first sentence, not its first clause

Date: 2026-11-24. Status: rejected (`first_clause_words` stays 0).

Measured with the benchmark questions before decision 0008, whose speech ended about 0.85 s (not
300 ms) before the release; the comparisons here hold, the absolute times are those of 0008.

`first_clause_words = 4` lets TTS start at the first clause of at least four words (a comma, semicolon,
colon or dash), the rest of the sentence follows as its own chunk. It cut the median TTFA from
773 ms to 503 ms (`results/2026-11-24-bench-v4/bench_v4_boost_clause4.tsv`, decision 0002).

Listening check by the owner (three sentences, each rendered whole and split at its first clause
by `research/clause_samples.py`, which writes them to `results/listening/`; the samples are not kept):
the split version has an unnatural pause between the clause and the rest of the sentence (each
chunk is synthesized on its own, so the prosody ends at the comma and the second chunk starts
fresh). The option stays in `Config` for experiments; the default is the whole first sentence.
