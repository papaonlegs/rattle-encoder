# Plan for rattle_encoder

A BERT-class sentence encoder: numbers of word pieces in, a vector of length 1
out. For the small models of 384 numbers and 3 to 12 layers (all-MiniLM-L6-v2,
bge-small-en-v1.5). Plain Rattle on 8 floats at a time, `#![total]`, no axioms.

## Parts

| Part | What it does |
|---|---|
| `inner` | The inner loops, with loads that have no test at run time: the proof is what allows that |
| `kernels` | Matrix times rows (32-bit, and 8-bit weights), layer norm, GELU, softmax |
| `model` | The layers, attention, pooling by mean or by the first row |
| `file` | Our flat file: written, read in blocks, every kind of damage refused |
| `safetensors` | Reads the published format, and makes a model of it |
| `scores` | One vector against many stored 8-bit vectors |

## Decisions

- **8-bit weights have one step for each output row,** and for each word of
  the table. One step for a whole matrix lost too much (cosine 0.92 to 0.98
  against the 32-bit model); one for each row lost almost nothing in PyTorch.
- **Inputs of a matrix become 12-bit numbers of each row's own step,** so a
  sum of up to 8192 products fits 32 bits and the compiler's own vector loop
  (`vpmaddwd`) does the work.
- **All weights are two long lists,** floats and 8-bit numbers, and a plan of
  where each part starts. The file is a head and those two lists, so reading it
  in blocks puts every block where it stays: the peak is the weights and one block.
- **The file names nothing.** The head's sizes fix every length, the length
  that the sizes need has to be the length that is there, and a sum over 32
  bytes at a time finds changed bytes in a few milliseconds. It is no
  cryptographic hash; whoever installs a model checks SHA-256 once.
- **Reading is fed, not pulled:** `Loader` takes blocks, so the library part
  is pure and total, and one small function does the IO.
- **The type-0 row of the token types is added to the positions** when a
  model is converted, as no other row is ever used.
- **Speed is guarded by a ratio,** the kernel against a plain loop in the same
  run, not by a time limit that a busy machine would break.

## To prove

1. Total: every function ends, none panics, overflows or reads outside a slice.
2. The loads without a test are inside their slices (asked by std's contracts).
3. `scores` gives one score for each stored row. That its sums can't overflow,
   if the default tactic can bound a product; otherwise argued and tested.

## To test

Kernels against one product at a time; 8-bit against floats; GELU, softmax and
layer norm at known points; the file there and back, and each kind of damage;
blocks of the loader; a safetensors file made in the test, converted, against
the model it was made from; damaged safetensors files; `scores` against 64-bit
sums and at the extremes; the speed ratio. On a throwaway box: both published
models, 32-bit and 8-bit, against PyTorch on made-up sentences.

## What could go wrong

- 8 bits a row still loses too much in 12 layers. Then clip the largest
  weights of a row, or keep the last matrices in 32 bits. Measured first.
- The compiler stops making vector code of a loop. The ratio test says so.
