# Data preparation standard for scratch language models

## Purpose

Prepare text so experiments measure language learning rather than accidental differences in file handling, sampling, or evaluation. The current GPT_v1 objective is grammatical, coherent English generation. The standard below applies to pretraining text and can be extended for instruction data.

## 1. Record each source

For every source, keep a small manifest with:

- Dataset name, version or snapshot, source URL, and access date
- License and allowed uses
- Original split names and fields used
- Downloaded or streamed row count
- Cleaning rules and exclusions
- Tokenizer name/version and token counts after cleaning
- A SHA256 fingerprint of the normalized text or token stream

Do not mix sources without retaining the source name for each document. Do not silently replace a source or its edition between runs.

## 2. Clean documents consistently

Apply the same documented rules to every run:

1. Decode as UTF-8 and normalize line endings to `\n`.
2. Remove source-specific wrappers such as Project Gutenberg license headers/footers, HTML markup, navigation text, and image placeholders. Keep the story’s chapter headings and prose.
3. Replace repeated whitespace with a single space inside paragraphs. Keep paragraph and chapter boundaries.
4. Drop empty documents and documents that are mostly markup, navigation, or boilerplate.
5. Do not “correct” grammar or rewrite prose during cleaning. Keep a record of excluded documents and reasons.

For TinyStories, use the dataset’s `text` field and preserve story boundaries. For book text, trim the eBook wrapper and preserve chapter boundaries.

## 3. Deduplicate before splitting

Normalize text using the cleaning rules, then remove exact duplicate documents by a stable hash. Check for near duplicates when combining multiple sources, especially repeated editions or overlapping stories. Keep the first copy according to a deterministic source priority and record duplicate counts.

Never deduplicate validation or test examples against train after looking at model results; decide the rule before a run.

## 4. Split before sampling or tokenization

- Use dataset-provided train/validation splits when they are documented and suitable.
- For collections of books or stories without official splits, assign whole documents to splits with a deterministic hash of normalized content or a fixed seeded shuffle. Keep a test split untouched until the final comparison.
- Avoid splitting one concatenated corpus by a simple 90/10 token cutoff when documents can be separated. This can put parts of the same story in both train and validation and can make the held-out set depend on file order.
- Save the document IDs or hashes in each split so the exact split can be rebuilt.
- Use a separate fixed evaluation prompt set for generation quality. Do not tune against the test split.

For a fixed comparison between corpora, use the same evaluation prompts and a clearly stated held-out target set. Validation loss from different text distributions is not directly comparable.

## 5. Shuffle deterministically and respect boundaries

Shuffle training documents with a fixed seed before taking a token-budgeted subset, especially when streaming. Do not take only the first N tokens from an unshuffled stream. Keep validation and test order fixed.

Pack tokens without silently blending documents: insert the tokenizer’s end-of-text token between documents. Do not pack train documents into validation or test sequences.

## 6. Tokenize and report actual data exposure

- Name the tokenizer and version in the run manifest.
- Apply one tokenizer consistently within a comparison.
- Report tokens per split after cleaning and tokenization, the token budget actually used, and the number of optimizer steps.
- Record context length, batch size, tokens per optimizer update, and number of times the sampled token budget cycles over the available data.
- If a tokenizer or vocabulary changes, treat that as a separate experiment; model parameter count and token-level loss also change.

For GPT_v1 at batch 64 and context 128, one optimizer update processes 8,192 next-token targets. At 2,000 updates, the training budget is 16,384,000 token targets.

## 7. Validate the prepared data

Before training, report:

- Documents and tokens in each split
- Empty/short/filtered document counts
- Exact and near-duplicate counts
- Character and token length percentiles
- A few examples from each source after cleaning
- Split hashes and a combined corpus fingerprint

Inspect examples for encoding damage, repeated boilerplate, malformed text, and whether the source matches the intended generation goal. TinyStories is intentionally simple children’s fiction; it is not a representative sample of adult English.

## 8. Run manifest and experiment log

Each run should record:

```text
run_name:
source_manifest:
cleaning_version:
train_split_hash:
validation_split_hash:
test_split_hash:
tokenizer:
train_tokens_used:
validation_tokens:
seed:
architecture:
context_length:
batch_size:
optimizer_and_schedule:
optimizer_steps:
checkpoint_path_and_sha256:
validation_loss:
generation_prompt_set:
generation_review:
runtime_and_hardware:
```

Keep the manifest with the checkpoint and add the outcome to the notebook’s experiment log. Do not commit large checkpoint files unless the repository explicitly intends to version model weights.

## Current TinyStories preparation

The GPT_v1 tokenizer comparison selects the source stories deterministically from the shuffled training stream (seed 1337, buffer 100,000) using the prior 40.96M GPT-2-token training budget and 200K GPT-2-token validation budget. It then trains the 10K byte-level BPE on training stories only, preserves story boundaries with end-of-text markers, and re-encodes the same selected source text for each tokenizer. Log both source-text and tokenizer-specific token fingerprints, actual token counts, optimizer steps, model parameter count, and runtime. Each branch uses approximately one pass over its tokenizer-specific training sequence, so token and update counts may differ. Preserve the official validation split and evaluate with the same prompts. This is a tokenizer-system comparison: changing vocabulary size also changes embedding/output parameter count and the amount of raw text represented by a fixed context window.
