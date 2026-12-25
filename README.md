# rattle-encoder

A BERT-class sentence encoder for
[Rattle](https://github.com/anthropics/rattle): the numbers of a text's word
pieces in, a vector of length 1 out (or all zeros where there is nothing to
say, as for an empty text). For the small English models of 384 numbers and 3
to 12 layers, such as bge-micro-v2, all-MiniLM-L6-v2 and bge-small-en-v1.5, on
one core of an ordinary x86-64 machine. Plain Rattle on 8 floats at a time: no
C, no assembly, no axioms.

> **Status: experimental.** Proved total and panic-free, and that comparing
> stored vectors can't overflow and gives one score for each row. That its
> numbers are the model's is tested against PyTorch, not proved. No outside
> review yet.

## Use

```starlark
bazel_dep(name = "rattle_encoder", version = "0.1.0")
```

```rattle
use rattle_encoder::{cosines, pack, read};

let model = read("bge-micro-v2.8.rattlenc")?;       // about 18 MB, read in blocks
let vector = model.encode(&[101, 2129, 2079, 1045, 25141, 102]);   // 384 floats
let question = pack(vector.as_slice());              // 384 numbers of 8 bits
let close = cosines(question.as_slice(), stored, 384, rows);        // one for each stored row
```

The piece numbers come from a splitter for the model's vocabulary, such as
`rattle_wordpiece`. The model file is made once from the published one:

```
convert model.safetensors bge-micro-v2.8.rattlenc 12 mean 8
```

`12` is `num_attention_heads` of the model's `config.json`, `mean` or `first`
is how it pools (`1_Pooling/config.json`), and `8` or `32` is the width of the
weights. The published file may hold floats of 32 bits or of 16. No Python is
needed.

`convert` doesn't read `config.json`. It takes the heads and the pooling from
you, and assumes the rest: GELU in its exact form with erf, an epsilon of 1e-12
in the layer norms, absolute positions, and token type 0 for every piece. A
model whose `config.json` says otherwise (`hidden_act`, `layer_norm_eps`,
`position_embedding_type`) converts without an error and gives wrong vectors.
A file from which the last layers are missing altogether can't be told from a
smaller model: compare the number of layers that `convert` prints with
`num_hidden_layers`.

## API

| Call | What it does |
|---|---|
| `read(path)` | A model from our file, a megabyte at a time. The only IO in the library |
| `from_bytes(bytes)`, `to_bytes(model)` | The same on bytes in memory |
| `Loader::new(head)`, `length`, `wants`, `feed`, `finish` | Reading in blocks, for a caller that does its own IO |
| `Model::new(shape, floats, small)` | A model of weights in the order of `model::plan`. Weights that are infinite or no number are refused |
| `model.encode(ids)` | The vector of a text: `hidden` floats whose squares sum to 1, or all 0 (see below) |
| `model.shape()` | Sizes, 8-bit or 32-bit, pooling |
| `pack(vector)` | The vector as 8-bit numbers, for storing. All 0 if a number of it is infinite or none |
| `scores(question, stored, width, rows)` | The sum of products with each stored row |
| `cosines(question, stored, width, rows)` | The same divided by both lengths: -1 to 1 |
| `Tensors::read(bytes)`, `convert(tensors, heads, pooling, small)` | A model from a safetensors file |
| `made_up(shape, seed)` | A model of made-up weights, for tests and timing |

**When `convert` refuses a file,** `Unfit` says why. `Model(Damage::Shape)` means
sizes that this encoder doesn't take (see Limits), more than 64 layers, or a
layer whose name has no number, such as `encoder.layer.two.output.dense.bias`.

A caller of `Loader` compares `length()` with the length of its file before the
first block.

**`scores` and `cosines` don't report a mistake.** If `question` isn't `width`
long, or `width` is over 65,536, every row scores 0. A row that isn't wholly
inside `stored` scores 0 too. So a wrong width looks like "nothing is close":
check the lengths before the call.

## Decisions worth knowing about

- **8-bit weights have a step for each output row** of a matrix and for each
  word of the table. One step for a whole matrix lost too much; see the figures.
- **Activations stay floats.** Before a matrix with 8-bit weights, each input
  row is turned into 12-bit numbers of its own step, so nothing has to be
  calibrated on example texts.
- **The file names nothing.** A head of 64 bytes gives the sizes, the sizes fix
  every length, and two sums guard the head and the rest. A file of the wrong
  length is refused before its weights are read or room for them is reserved.
- **The sum is quick, not cryptographic:** four lanes over 32 bytes at a time.
  It finds a changed, missing or moved block. Whoever installs a model from
  somewhere else compares its SHA-256 once.
- **`encode` gives a vector of length 1 or one of zeros,** which means "nothing".
  It gives zeros in three cases:
  - The input is empty.
  - The model's weights are finite but so large that a number beyond 1e15, an
    infinite one or one that is no number turns up in the pass. Looked at are
    each row before and after each layer norm, what each matrix gives, and what
    attention gives. The scores inside attention are not: under that limit they
    stay finite, and softmax takes them however low they are.
  - The pooled row can't be brought to length 1, as it is all zeros, shorter than
    about 1e-12, or so long (about 1.8e19) that its squares overflow.

  `pack` keeps the zeros, and `cosines` gives them 0 with every stored row.
- **Pieces after the model's last position are left out,** and that takes a
  closing `[SEP]` with them. Cutting a long text so that it still ends in `[SEP]`
  is the caller's business, or its tokenizer's.
- **A piece number outside the vocabulary counts as a word of zeros,** with its
  position added as for any other. Neither this nor a cut is an error.
- **The same input is meant to give the same bits** on every machine: the order
  of every sum is fixed in the source. Tested on three machines with Intel
  processors of two families (two Broadwell, one Xeon 8581C), none from AMD.
- **A safetensors file is taken only whole:** a tensor missing from any layer up
  to the highest that a name speaks of, more than 64 layers, two tensors that
  share bytes or have the same name, or a name with a JSON escape in it is an
  error.

## What is proven, and what is only tested

**Proven**, for every input:

- Every function but `read` ends, and none panics, overflows or reads outside
  a slice (`#[total]` on each; `read` does IO and is `#[partial]`).
- The two inner loops whose loads have no test at run time stay inside their
  slices. Std's contracts ask for it at both `unsafe` blocks, and the build
  fails without it.
- `scores` and `cosines` give exactly one number for each row asked for.

- The sums of `scores` and `cosines` can't overflow. A product of two 8-bit
  numbers is at most 16,384 either way and a row is at most 65,536 wide, so a
  sum stays within 2^30. The kernel adds and multiplies with plain `+` and
  `*`, which don't build unless the loop's invariant shows that, and its
  callers refuse a wider row.

**Tested:** everything about which numbers come out. `tests/cases` runs 165
checks: kernels against one product at a time, 8-bit against the same weights
as floats, GELU, softmax and layer norm at known points, the file there and
back and 14 kinds of damage for each width, the loader fed by hand, a
safetensors file made in the test and converted, the same in 16-bit floats,
every 16-bit float against the next, 12 kinds of damaged safetensors files,
files with incomplete or too many layers, with shared bytes, or with names that
are escaped or there twice, heads that ask for just under 2 GiB, just over and
137 GB, weights so large that a pass overflows, `scores` against 64-bit sums,
and the speed of the two kernels as a ratio. `tools/real_check.py` compares
with PyTorch on the published models (figures below). Twenty-one planted errors
were tried: see "Planted errors".

**Trusted:** the compiler and its model of the processor, the kernel, and that
published weights are what their authors say.

## Figures

**Against PyTorch,** on published models. 43 made-up texts of 2 to 128 pieces
(a note is cut at 128, a question at 64); piece numbers from the reference
tokenizer; the weights converted by `convert`; PyTorch in 32-bit floats. On
2-CPU boxes (Broadwell, 2.3 GHz), one thread. From
`results/published-models-against-pytorch.txt`; bge-small-en-v1.5 from the
first run, with texts up to 256 pieces.

| | bge-micro-v2 | all-MiniLM-L6-v2 | bge-small-en-v1.5 |
|---|---|---|---|
| Layers, pooling, published as | 3, mean, 16-bit floats | 6, mean, 32-bit | 12, first row, 32-bit |
| 32-bit: largest difference of a number | 2.4e-07 | 3.6e-07 | 3.0e-07 |
| 8-bit: lowest cosine of a text | 0.9997 | 0.9963 | 0.9993 |
| 8-bit: mean cosine | 0.9998 | 0.9993 | 0.9998 |
| 8-bit, and the vector packed to 8 bits: lowest cosine | 0.9995 | 0.9960 | 0.9992 |
| ... the nearest other text is PyTorch's nearest | 43 of 43 | 43 of 43 | 43 of 43 |
| ... a cosine between two texts is off by at most | 0.008 | 0.010 | 0.007 |
| 8-bit file | 18,041,920 bytes | 23,451,712 | 34,271,296 |
| ... read and checked | 18 ms | 23 to 27 ms | 33 ms |
| ... most memory while reading; after the longest text | 19.3 MB; 23.4 MB | 24.6 MB; 28.7 MB | 35.2 MB; 42.0 MB |
| 32-bit file | 68,964,928 bytes | 90,258,496 | 132,845,632 |
| ... read and checked; most memory | 112 ms; 68.9 MB | 129 to 151 ms; 89.7 MB | 185 ms; 131.3 MB |
| 8-bit, a text of 10 / 50 / 128 pieces | 3.4 / 19 / 48 ms | 6.9 to 10 / 34 / 101 ms | 14 / 67 ms / (256: 413 ms) |
| 32-bit | 4.4 / 19 / 47 ms | 8.8 to 9.1 / 39 to 61 / 145 ms | 18 / 85 ms / (256: 422 ms) |
| PyTorch, one thread | 6.8 / 17 / 32 ms | 11 to 12 / 30 to 31 / 58 ms | 24 / 59 ms / (256: 224 ms) |
| Converting, to 8 bits and to 32 | 0.26 s, 0.36 s | 0.31 to 0.32 s, 0.44 to 0.50 s | 0.47 s, 0.81 s |

The lowest 8-bit cosine of all-MiniLM-L6-v2 is the empty text, which is
`[CLS] [SEP]` alone. With one step for a whole matrix, the first design, the
same model gave 0.92 to 0.98 (`results/one-step-for-a-whole-matrix.txt`).

These runs are from before a review of the code. After its fixes, on an idle
4-CPU cloud machine with a newer processor (Xeon 8581C), the vectors of all 43
texts are the same bit for bit as the earlier code's, for the first two models
in both widths, and so are the 8-bit cosines in the table. The largest
difference in 32 bits was 2.3e-07 and 4.6e-07 there. The fixes cost up to about
3% of a pass, and a 32-bit file is read a sixth faster
(`results/after-review-gcp-4vcpu-xeon-8581c.txt`). After a second review, on a
2-CPU Broadwell machine like the first, bge-micro-v2 gave the same model files
and vectors once more, with the table's 2.4e-07 and 0.9997
(`results/after-second-review-do-2vcpu-broadwell.txt`).

**bge-micro-v2 on a small server,** a cloud machine with 2 shared CPUs
(Broadwell: AVX2, no AVX-512) that was busy with other work (load 2.5 to 4.4,
at nice 19), with the files that `convert` made on the box, against five
made-up sentences whose piece numbers and vectors come from the makers' code
(`results/small-server-bge-micro-v2.txt`):

| | |
|---|---|
| Piece numbers from `rattle_wordpiece` | the same for 5 of 5 |
| 32-bit: largest difference of a number | 5.7e-07 (the golden numbers have six places) |
| 8-bit: lowest cosine; and packed to 8 bits | 0.99978; 0.99972 |
| 8-bit file read and checked; its sum alone | 23 to 39 ms, and 54 and 137 ms in two other runs; 4.0 ms |
| A whole process: read the model, encode 6 pieces | 0.03 to 0.04 s, 19.3 MB at most |
| 8-bit, a text of 10 / 64 / 128 pieces | 5.5 to 10, once 35 / 50 to 82 / 106 to 198 ms |

The same model and text give the same bits here and on the 2-CPU box of the table
above. The times are 2.2 to 4.2 times that box's at 128 pieces, and 1.6 to 10
times at 10 pieces; the server was busy.

**Speed on made-up weights,** one thread, best of a few runs. Both machines are
shared, and the times follow their load: the small server's are given at a load
of 2.1 and, twenty minutes later, when it was busier. From
`results/box-do-4vcpu-broadwell.txt` and `results/small-server-do-2vcpu-broadwell.txt`.

| | Box, 4 CPUs (Broadwell) | Small server, 2 CPUs (Broadwell), at nice 19 |
|---|---|---|
| Matrix kernel, 32-bit, thousand million multiply-adds a second | 13 to 17 | 15.7; later 10.9 |
| Matrix kernel, 8-bit | 11 to 14 | 14.1; later 4.7 |
| 6 layers, 8-bit: 10 / 60 / 200 pieces | 10.3 / 69 / 251 ms | 9.7 / 70 ms; later 28 / 221 / 294 ms |
| 6 layers, 32-bit: 10 / 60 / 200 pieces | 13.8 / 83 / 274 ms | 12.7 ms; later 55 ms |
| 12 layers, 8-bit: 10 / 60 / 200 pieces | 25 / 151 / 513 ms | 21 ms; later 44 / 184 ms |
| A made-up 8-bit file of 23 MB read and checked | see the table above: 23 ms on a 2-CPU box | 45 ms (later run) |
| ... its sum alone | not run | 5.0 ms |
| One question against 20,000 stored rows of 384 | `scores` 1.8 ms, `cosines` 2.1 ms | 1.4 and 1.8 ms; later 1.7 and 2.3 ms |

The same made-up model gives the same bits on both machines.

## Planted errors

Twenty-one, one at a time (`tools/plants.py`, `results/planted-errors.txt`).

- **Four did not build,** because a proof failed: an inner loop that loads 8
  floats where 7 are left; a loop that doesn't step; `scores` skipping rows;
  the byte kernel taking rows of up to 200,000, where a sum could overflow.
- **Sixteen failed a test:** a 16-bit float's exponent one too low; an infinite
  16-bit float let in; one step for all rows of an 8-bit matrix; the first row
  never used for pooling; the file's sum not compared; its length not compared;
  a sum that doesn't see the order of blocks; a float that is no number let in;
  a published matrix not turned on its side; the token type not added; a row
  wider than the limit scored; a tensor that ends after the file; two tensors
  that share bytes; a number outside the vocabulary that reads what lies after
  the words; a pass that doesn't look at what its matrices give; and a kernel
  with a sum that every number waits for, which the speed ratio caught.
- **One was not caught, and was no error:** the hand-written vector loop of
  the 32-bit kernel replaced by a plain loop over single floats. The compiler
  made the same vector code of it, and nothing was slower (14 thousand million
  multiply-adds a second).

## Limits

- Builds for x86-64 Linux, and like every Rattle program needs a processor of
  the x86-64-v3 level (AVX2, FMA). Nothing checks that at start.
- BERT-shaped encoders only: absolute positions, GELU, layer norm after each
  part, mean or first-row pooling. Widths are multiples of 8 up to 8192.
- A model's weights may take 2 GiB at most (`model::MAX_BYTES`), in the file and
  as a model in memory. Larger sizes are refused with `Damage::Shape` before
  anything is reserved, since a sparse file can claim any length and hold
  nothing. The largest model measured here takes 133 MB. `convert` needs more
  than the model while it runs: see below.
- One text at a time, on one thread. Long texts are slower than PyTorch, which
  has hand-tuned matrix code; short ones are about as fast.
- `convert` keeps the whole published file in memory. Its peak is 2.1 times the
  size of a file of 32-bit floats when it makes 8-bit weights and 3.6 times when
  it makes 32-bit ones; for a file of 16-bit floats, 3.6 and 6.5 times. It is run
  once, not where the model is used.
- A model in 32 bits is read 4 bytes at a time, which is slow: 0.11 s for
  69 MB on the 2-CPU box. The 8-bit file is the one to ship.

## Building

**Build the program that uses this library with `o3` and `whole_program`:**

```starlark
rattle_binary(
    name = "my_program",
    o3 = True,
    whole_program = True,
    deps = ["@rattle_encoder//:rattle_encoder", "@rattle//library/std"],
)
```

`o3` is the one that matters. A text of 16 pieces through a made-up 8-bit model
of 3 layers took 96 and 102 ms in a program built with neither, 8.1 and 8.6 ms
with both, and 6.3 to 9.3 ms with `o3` alone. With 32-bit weights it was 17.3
against 10.2 ms in one round and 11.5 against 11.6 ms in the other
(`results/build-options-do-2vcpu-broadwell.txt`). `whole_program` needs
`o3`. Nothing warns about a program that was built without them.

The module depends on `rattle` alone. Point it at a bootstrapped Rattle checkout,
for example with `--override_module=rattle=/path/to/rattle/rattle` or a
`local_path_override` in your root module, and include the registry:

```
common --registry=https://rattle-registry-261221.web.app
common --registry=https://bcr.bazel.build
```

`bazel build //...` proves the library and builds `tests/cases` and
`tools/convert`. `tools/real-check.sh`, `tools/real_check.py` and
`tools/plants.py` are the author's own helpers; nothing runs them at build time,
and each says at its top what it needs.

## Licence

MIT. The models it runs have their own licences.
