# 0004: The English, French, Spanish and Portuguese checkpoints run in the engine unchanged

Date: 2026-11-25. Status: accepted.

The German model read English text with an English voice audibly German (the owner's report).
Gradium publishes Phonon 40m for four more languages, `gradium/phonon-40m-en`, `-fr`, `-es` and
`-pt` (CC BY-NC 4.0, gated like the German one). Their `config.json` equals the German one except
for `languages` and the model signature, and their weight files have the same tensors and sizes:
only the weights and the tokenizer differ. The engine reads a checkpoint folder
(`tokenizer.json`, `model.safetensors`), so it loads them as they are, from `models/<lang>/` (the
German one moved to `models/de/`; `scripts/fetch-models.sh [lang ...]` downloads them from fixed
revisions with their SHA-256).

Checked as decision 0001 checked German: the f32 engine against xn-ptts (`ptts --lang none`, the
text as written, so only the models are compared) with the same noise replayed, `research/reference/cmp_wav.py`:

| checkpoint | sentence | SNR |
|---|---|---|
| en | "I can help you with that." | 81.4 dB |
| en | "The capital of Australia is Canberra, not Sydney." | 60.9 dB |
| en | "Hello! The weather is nice today, so let's take a walk in the park." | 18.7 dB (80 to 90 dB per frame for the first 1.6 s, then the two drift apart) |
| fr | "Bonjour, il fait beau aujourd'hui, allons nous promener dans le parc." | 61.5 dB |
| es | "Hola, hoy hace buen tiempo, vamos a dar un paseo por el parque." | 82.9 dB |
| pt | "Olá, hoje o tempo está bom, vamos passear no parque." | 79.1 dB |
| de (control) | "Hallo! Das Wetter ist heute schön, also gehen wir im Park spazieren." | 71.1 dB |
| de (control) | "Die Hauptstadt von Australien ist Canberra, nicht Sydney. Das wissen viele nicht." | 79.1 dB |

The one low value is the autoregressive drift that rounding differences start in any language:
the frames agree at 80 to 90 dB until one sampled latent lands differently, and from then on the
two are different, equally valid, renditions. The q8 engine runs every checkpoint at the German
speed (about 5 ms per frame in the flow LM alone, 20 ms per 80 ms frame in all), and the primed
voice cache is keyed by the checkpoint's weights, so a voice primed under one model is never used
under another (one cache file per voice and model).

Listening check by the owner (2026-11-25): English (US and UK), French, Spanish and Portuguese,
each with its native model and voice, and the same English sentence through the German model for
comparison: "All recordings sound good."

The text normalization of the four languages is decision 0003. How the pipeline picks the
checkpoint from the voice is pipeline decision 0009.
