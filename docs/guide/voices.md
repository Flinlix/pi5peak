# Voices and languages

The Phonon catalog has 102 voices in five languages; the installer downloads them all. Each
language has its own native speech model (Phonon 40m DE, FR, ES and PT and Phonon 31M EN, in
`engines/tts/models/<language>/`), and a voice speaks its own language with that language's model and
its text normalization (numbers, amounts, dates and symbols read out as the reference runtime
does).

| language | voices |
|---|---|
| German (`de`) | Nele, Jette (the default), Annika, Jule, Lotta, Josefine, Svea (female); Anton, Mirko, Mats, Henrik, Leon, Mika (male) |
| English (`en`) | US: Zoey, Juniper, Everly, Harper, Hadley, Delia, Easton, Micah, Trevor, Russell, Preston, Miles; UK: Maeve, Freya, Pippa, Elodie-Rose, Imogen, Lottie, Bryony, Alfie, Hugh, Edwin, Spencer, Toby, Teddy; and 12 character voices (Captain Silas Blackwater, The Snow Queen, ...) |
| French (`fr`) | Noémie, Coralie, Tiphaine, Maëlys, Orianne, Solène, Ninon, Lilou, Hélène, Augustin, Arnaud, Jules, Baptiste, Lucien, Marius |
| Spanish (`es`) | Spain: Noa, Lucía-Sol, Candela, Celia, Alba, Alicia, Nerea, Marcos, Borja, Iker, Nuno, Izan, Guillermo; Mexico: Rebeca, Regina, Danae, Azucena, Jimena, Ximena, Lalo, Aldo, Yael, Ulises, Leonel, Nico |
| Portuguese (`pt`) | Brazil: Manuela-Lu, Isadora, Débora, Rafaela, Clarice, Flávia, Davi, Igor, Kauã, Vitor, Otávio, Marcelo |

```python
from pi5peak import Pi5peak, list_voices

for v in list_voices(language="en"):       # the catalog, without an assistant
    print(v["name"], v["locale"], v["gender"], v["description"])

assistant = Pi5peak({"voice": "Henrik"})   # a name, a voice id or a .safetensors path
assistant.voices(language="de")            # the voices of its voice_dir
...
assistant.set_voice("Nele")                # while running: before the next sentence
assistant.set_voice("Zoey")                # another language: its model, before the next sentence
print(assistant.language)                  # "en" once the voice event has come
```

{meth}`~pi5peak.Pi5peak.set_voice` returns the catalog entry; a `voice` event confirms the
switch, with the voice and its `language` (an `error` event if it fails, and the voice and the
language stay). A voice's first use primes it in 0.1 to 0.3 s; it is cached on disk after that.
A voice of another language loads that language's model before the next sentence and frees the
previous one (one speech model is in memory at a time); with the weights converted by the
installer this takes well under 0.1 s. {attr}`~pi5peak.Pi5peak.voice` is the voice in use and
{attr}`~pi5peak.Pi5peak.language` its language. A name that no voice has raises a `KeyError`.
Names are looked up in the checkout's catalog, or in the folder given as `voice_dir` to
{class}`~pi5peak.Pi5peak` (and to `list_voices()`).

## The language of the answer

The voice decides only how the answer is spoken. What the answer says, and in which language,
comes from the language model, as the system prompt and the question make it: for an English
assistant, write the system prompt in English (or say "Answer in English."). If the language
model writes German while an English voice is chosen, the English model reads German text.
Gemma 4 E2B calls tools less reliably in French, Spanish and Portuguese than in German and English
(pipeline decision 0009).

A voice may speak another language than its own: `set_voice("Henrik", language="en")`, or the
`language` config key at the start (it wins over the voice's), picks the model and the text
normalization; a voice file outside the catalog keeps the current language unless one is given.
{data}`pi5peak.LANGUAGES` lists the five. A language whose model is not downloaded is refused at
once (`set_voice()` raises a `FileNotFoundError`, and `voices()` leaves its voices out):
`engines/tts/scripts/fetch-models.sh en` downloads it (`./install.sh --languages` chooses them at install
time).

`examples/voices.py` answers one question in three German voices.
