# IPA input syntax

Unicode IPA is the canonical input. The parser preserves the exact user-entered
strings alongside the parsed representation and never silently substitutes
unsupported symbols.

## Separators and comments

- Syllables are separated by whitespace, `/` or `|`.
- `#` starts a comment that runs to the end of the line.
- Whitespace only separates syllables; it carries no other meaning. Use the
  structured rhythm format when you need explicit control.

## Phones and diacritics

A phone is a base IPA letter followed by any combining marks (Unicode category
M) and IPA modifier letters (category Lm). Examples: `tʰ`, `aː`, `n̩`, `t͡ʃ`.

| Input | Meaning | Acoustic handling in the baseline |
| --- | --- | --- |
| `ˈ` / `ˌ` before a syllable | primary / secondary stress | raises F0 and power for the syllable |
| `ʰ` (U+02B0) | aspiration | lengthens and strengthens stop aspiration noise |
| `ʱ` (U+02B1) | breathy voice | reduces periodic power, adds aspiration noise |
| `ː` / `ˑ` (U+02D0/U+02D1) | length / half-length | multiplies the phone's duration weight by 2.0 / 1.5 |
| U+0303 combining tilde | nasalization | rough approximation: nasal-pole F1 and reduced power |
| U+0325 / U+030A | voiceless | suppresses periodic power (devoicing) |
| U+032C | voiced | explicit voicing marker |
| U+0329 | syllabic consonant | promotes the consonant to nucleus |
| U+0361 / U+035C tie bar | affricate link | splits into two linked phones, raw text preserved |

Other diacritics (for example creaky voice U+0330) are preserved in the raw
input and parsed representation but have no acoustic effect in the baseline;
they are listed here as not yet modeled rather than silently interpreted.

Use decomposed (combining-mark) forms for diacritics. Precomposed letters such
as U+00E3 are treated as standalone base symbols.

## Syllable structure

Each syllable records its raw string, stress, and phones split into onset,
nucleus, and coda. The nucleus is the first vowel, or a syllabic consonant.
Syllables without a nucleus keep all phones in the onset.

## Errors and unsupported symbols

- Any character that is not an IPA letter, combining mark, modifier letter,
  separator, stress mark, or comment (digits, punctuation, emoji, …) raises
  `IpaParseError` with the exact character position.
- A tie bar without a following phone is an error with a position.
- Letters missing from the synthesis inventory (for example `r`) are parsed
  and preserved, flagged `supported: false`, produce a warning, and render as
  silence unless an explicit fallback is configured in
  `VoiceSettings.fallbacks`. Fallbacks are always reported in warnings.
