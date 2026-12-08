# TOKKI

TOKKI predicts an eCLIP immunoprecipitation (IP) profile at nucleotide resolution from strand-oriented genomic sequence. Each checkpoint represents one RBP, one cell line and one input condition. For a 512-nt input, the model predicts the central 256 bases and reads 128 bases of context on each side.

This repository accompanies *Context-aware profiling of RNA–protein interactions links recognition motifs to neurodegeneration genetic variants*.

[![Figure 1. TOKKI encodes the target and its flanks, uses cross-attention to predict a 256-nt eCLIP profile, and identifies sequence motifs.](docs/figures/figure1.png)](docs/figures/figure1.pdf)

## Quick start

Run these commands from the repository root. The example creates two small synthetic assays, fits a model in K562, and applies the same checkpoint to the HepG2 test split. The generated numbers illustrate the workflow only.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebooks]'

python examples/make_data.py --output data/demo
OMP_NUM_THREADS=2 python train.py --data data/demo/K562.h5 --condition 512-native \
    --output runs/demo/K562 --device cpu --precision fp32 --batch-size 4 --epochs 2

OMP_NUM_THREADS=2 python cross_cell.py --checkpoint runs/demo/K562/best.pt \
    --target data/demo/HepG2.h5 --output runs/demo/K562_to_HepG2.json \
    --device cpu --precision fp32
```

Open [Saliency for one peak](tutorials/01_saliency.ipynb) or [Single-base substitution](tutorials/02_in_silico_mutation.ipynb) with `jupyter lab`. Both tutorials use the checkpoint and data created above. Each also shows where to supply your own sequence and checkpoint.

## Train on an eCLIP assay

The default configuration uses a BF16-capable CUDA GPU. Install a PyTorch build compatible with your system. The shuffled control also needs a C++17 compiler. To train the three conditions, give each its own output directory.

```bash
for condition in 256-native 512-native 512-shuffled; do
    python train.py --data data/QKI_K562.h5 --condition "$condition" \
        --output "runs/QKI_K562/$condition" --device cuda:0 --precision bf16
done
```

| Condition | Sequence presented for each 256-nt prediction |
| --- | --- |
| `256-native` | Target sequence alone |
| `512-native` | Target with its two native 128-nt flanks |
| `512-shuffled` | Same target, with each flank shuffled separately while preserving dinucleotide counts |

**Model.** A 2D sequence convolution feeds a 64-channel residual backbone with dilated convolutions. A shared encoder reads the flanks, and four 64-nt target segments attend to the resulting flank features. A linear convolution predicts log-IP at each target position. The [model definition](tokki/model.py) accepts integer codes of shape `(batch, 256)` or `(batch, 512)`. Its `forward_one_hot` method also accepts differentiable input of shape `(batch, length, 4)` for attribution.

**Training.** A batch contains 256 **windows of 2,048 nt**. Each window supplies eight adjacent target tiles. The loss is Smooth L1 on log-IP. AdamW warms up from 0.0001 to 0.0003 over three epochs and then follows a cosine schedule to 0.000001. Training runs for up to 50 epochs with patience 8. Each split is read into memory once when loaded. Use `--cache-device cpu` to keep the data cache in host memory while training on a GPU.

**Outputs.** `run.json` records the data split and settings, `metrics.jsonl` records each epoch, and `best.pt` stores the checkpoint with the highest validation PCC. The final `test.json` reports pooled PCC, Spearman correlation, Lin’s CCC, MSE and Smooth L1 loss on the log-IP scale after stitching each set of eight tiles back together. Undefined correlations are recorded as JSON `null`.

### HDF5 format

Use one file per assay and one group per chromosome-disjoint split (`train`, `validation`, `test`). All arrays in a group use the same window order. Sequence and coverage must already follow the assayed strand.

| Dataset in each group | Shape and contents |
| --- | --- |
| `sequence` | Unsigned 8-bit integers, `(windows, length)`. A=0, C=1, G=2, T/U=3, N=4. The measured 2,048 nucleotides are centered in the stored sequence. |
| `ip_raw_replicates` | Floating-point array, `(windows, replicates, 2048)`. Supply nonnegative IP coverage in reads per million. The loader takes the replicate mean, then applies `log1p` once. |
| `chrom` | String array, `(windows,)`. Use the same chromosome naming convention in both assays. |

The stored sequence must have an even length of at least 2,048 nt for target-only training and 2,304 nt for either flanked condition. The manuscript files stored 16,384 nt. For cross-cell evaluation, set the root attributes `rbp`, `cell` and `encode` (for example `QKI`, `K562`, `ENCODE3`). The loader also recognizes the original `ENCODE3/RBP/cell/file.h5` and `ENCODE4/RBP/cell/file.h5` layouts. [examples/make_data.py](examples/make_data.py) gives a complete file-writing example.

## Cross-cell evaluation

Train in one cell line, then test that checkpoint on the other cell line for the same RBP and ENCODE phase. The evaluator uses the source input condition and checks that the target test chromosomes were held out of source training and validation. To evaluate the reverse direction, use the checkpoint trained in the other cell line.

```bash
python cross_cell.py --checkpoint runs/QKI_K562/512-native/best.pt \
    --target data/QKI_HepG2.h5 --output runs/QKI_K562_to_HepG2.json --device cuda:0
```

The output includes the checkpoint hash, source and target assay IDs, input condition and test metrics. Original manuscript checkpoints are supported with their accompanying `run.json` in the same directory. When aggregating a cohort, pair comparisons by assay and condition, average within RBP, then average across RBPs. Use the common assays for a comparison that requires all models.

## Sequence interpretation and motif extraction

| Analysis | Entry point | Readout |
| --- | --- | --- |
| Saliency | [Single-peak notebook](tutorials/01_saliency.ipynb) | Integrated gradients of mean predicted log-IP in a chosen interval. The target changes along the integration path and native flanks stay fixed. |
| In silico mutation | [Single-sequence notebook](tutorials/02_in_silico_mutation.ipynb) | Plots reference and alternate profiles. Reports ALT minus REF over a central 101-nt interval, or over a fixed 10-nt peak interval for a flank variant. |
| Motif extraction | [Peak preparation, extraction and outputs](motifs/README.md) | Extracts 6-nt cores from high-attribution windows, builds motif families and evaluates them in held-out loci. |

To try motif extraction on the same synthetic data, export four illustrative intervals and run the native-flank checkpoint. Four intervals are sufficient to check the workflow; estimating motif enrichment requires experimental peaks.

```bash
python examples/make_demo_peaks.py
OMP_NUM_THREADS=2 python extract_motifs.py --peaks data/demo/peaks.tsv \
    --checkpoint runs/demo/K562/best.pt --assay DEMO__K562__ENCODE3 --output runs/demo/motifs
```

## Data and validation

The study used human eCLIP assays from [ENCODE](https://www.encodeproject.org/). The example generator supplies its own synthetic inputs. To check label scaling, tile stitching, flank shuffling, metric definitions and cross-cell pairing locally, run `python -m unittest discover -s tests -v` from the repository root.

## License

The code is distributed under the [Apache License, version 2.0](LICENSE).
