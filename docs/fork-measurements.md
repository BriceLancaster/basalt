# Measurements of this fork

Speeds measured with [this fork](../README.md#changes-in-this-fork) of [Basalt](https://github.com/jesdga95/basalt), on one PC. They
are not the original project's numbers. Mistral 5 Nano has its own tables:
[Experts on the SSD](models/mistral5.md#experts-on-the-ssd).

## The PC and the method

- RTX 5080 16 GB with a 320 W limit and its clock capped at 2,580 MHz, below what such a card normally reaches, so others may see
  higher speeds. An 8-core CPU, 32 GB of RAM (29 GiB usable), a PCIe 5 SSD and Linux.
- All runs on January 1, 2027, local time, with `basalt-bench`: one request at a time, a new engine for each test, and the drafter
  on unless a line says otherwise. "Conversation", "Prose" and "JSON" are the bench's `conv`, `prose` and `struct` tests, in tokens
  per second (tok/s).
- "Current code" is this repository's `main` at `6a3a010`. "Test build" is the same code with the Flash-Next change described below.

## Four models, current code

`-p 16384` and the three tests, with `--kv int8`; Mistral 5 Nano ran with its default, `fp8`. Means of three runs, one for
Flash-Next:

| | Qwen4-35B-A3B | Muse Glimmer 1.5 | Qwen3.8-Flash-Next | Mistral 5 Nano |
|---|---:|---:|---:|---:|
| Pack | NVFP4 | STQ 3.00 bpw | UD-IQ3_XXS | MXFP4 |
| Conversation, tok/s | 315 | 149 | 61 | 50 |
| Prose, tok/s | 259 | 109 | 65 | 57 |
| JSON, tok/s | 671 | 564 | not run | 215 |
| Reading a long prompt, tok/s | 18,920 | 2,533 | 1,999 | 5,288 |

- The Qwen4 pack is a community variant in the published pack's format, so the published one may draft a little better or worse.
- Muse Glimmer 1.5 with its drafter did not fit on the 16 GB card with a context of 65,536 or 32,768 tokens. It did with 18,432.
- Flash-Next and Mistral 5 Nano do not fit in VRAM and RAM together, so they read from the SSD the whole time they write.

## Flash-Next with direct SSD reads

**Not in `main` yet.** The test build reads the experts that are left in the file around the file cache, a few at a time from
several CPU cores, and the CPU computes the experts in RAM while those reads run.
[Pull request 17](https://github.com/BriceLancaster/basalt/pull/17) carries this to release 0.12.0 with that release's own file reader. That
version has not run on a card, so its speed may differ.

`basalt-bench -p 16384 -t conv,prose --seed 7 -- --kv int8`, pack `UD-IQ3_XXS` (87.6 GB). The order was after, before, before,
after:

| | Before (current code) | After (test build) |
|---|---:|---:|
| Conversation, tok/s | 58.0, 55.9 | 70.8, 72.5 |
| Prose, tok/s | 65.9, 65.4 | 70.5, 72.9 |
| First word on a 16,676-token prompt | 7.7 s, 7.3 s | 7.9 s, 7.2 s |
| Lowest free RAM | 8.7 GB | 3.4 GB |

- **The gain varies.** Five other runs of the current code that day gave 56.4 to 61.6 in conversation and 61.3 to 66.2 in prose,
  after one slower first run (46.4 and 55.7). Three later runs of the test build gave 65.2 to 67.3 and 65.4 to 67.8 (below). Basalt
  divides the experts between card, RAM and SSD a little differently at each start. Conversation was faster in every run; for prose
  the ranges overlap.
- **Same text.** With the same number of experts on the card, both builds wrote the same number of tokens from the same number of
  drafts. The quality suite was not run.
- **The cost is RAM.** The experts read from the SSD go into a fixed block of RAM that the file cache used before.

### 3-bit against 4-bit

The test build, three runs each, taking turns:

| | `UD-IQ3_XXS` (87.6 GB) | `UD-IQ4_XS` (97.6 GB) |
|---|---:|---:|
| Conversation, tok/s | 65.2, 67.3, 65.4 | 48.8, 47.4, 48.1 |
| Prose, tok/s | 65.4, 67.8, 66.8 | 47.8, 46.9, 47.9 |
| First word on a 16,676-token prompt | 7.2 to 7.7 s | 10.4 to 11.1 s |
| Experts on the SSD | 54% | 62% |

The 4-bit version is about 28% slower. Whether its answers are better is still being tested.

### An imitation of a smaller PC

**This is not a real 8 GB card.** The same RTX 5080 and SSD, with 8,900 MiB of VRAM kept free and the program held to 12.5 GiB of
RAM, about what a PC with 16 GB has left. About 95% of the experts stay on the SSD. Flash-Next (`UD-IQ3_XXS`) ran only without its
drafter and with a short context (`--spec 0 --max-context 8192`). One run each:

| | Before | After |
|---|---:|---:|
| Conversation, tok/s | 13.0 | 17.2 |
| Prose, tok/s | 14.7 | 18.7 |

A real 8 GB card is slower than this one, and a slower SSD would lower the speed further.

## Qwen4-35B-A3B

Qwen4 fits in the card and RAM of this PC, so the changes here do not make it faster. Current code and test build ran at the same
speed.

Its two drafters on the current code, means of four runs each, taking turns, with `--kv int8`, a context of 131,072 tokens and
images on:

| | DFlash 2 (the default) | MTP |
|---|---:|---:|
| Conversation, tok/s | 292.8 | 299.6 |
| Prose, tok/s | 252.2 | 257.2 |
| JSON, tok/s | 659.8 | 593.1 |
| First word on a 16,676-token prompt | 1.05 s | 1.06 s |

MTP is about 2% faster in conversation and prose and 10% slower for JSON, so DFlash 2 stays the better default here.

## Not measured

- This fork against release 0.12.0, and its Mistral 5 Nano reads against that release's own.
- Windows, a real 8 GB or 12 GB card, a PCIe 3 or 4 SSD, more than one card, and more than one request at a time.
