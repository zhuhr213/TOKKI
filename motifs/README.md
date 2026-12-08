# Discover motifs in eCLIP peaks

Run one native-flank checkpoint per assay. TOKKI attributes the mean predicted signal over the strongest observed 10-base peak window to the 256 target bases. The two native flanks remain fixed during integration. To prepare peak inputs, use a strand-specific IDR BED, both replicate peak BEDs, an indexed genome FASTA and two **RPM-normalized** IP bigWigs per strand in the same genome assembly.

From the repository root:

```bash
python -m pip install pysam pyBigWig
python -m motifs.prepare --idr idr.bed --replicate-peaks rep1.bed rep2.bed \
    --fasta GRCh38.fa --plus-ip plus1.bw plus2.bw --minus-ip minus1.bw minus2.bw \
    --output work/peaks.tsv

python extract_motifs.py --peaks work/peaks.tsv --checkpoint runs/native/best.pt \
    --device cuda:0 --assay QKI__K562__ENCODE3 --output work/qki_motifs
```

Preparation uses chr1, chr8 and chr15 by default. It keeps IDR intervals and adds same-strand replicate intersections that do not overlap an IDR interval. Long peaks use several tiles, each owning a distinct part of the peak. Replicate coverages are averaged in RPM before applying `log1p`. Minus-strand features and signal follow transcript orientation.

If you already have integrated gradients, start with the per-assay archive:

```bash
python extract_motifs.py --attributions test.npz --assay QKI__K562__ENCODE3 \
    --output work/qki_motifs
```

The archive contains one row per tile. Required arrays are `peak_id`, `chrom`, `strand`, `peak_start`, `peak_end`, `target_start`, `owner_start`, `owner_end`, `seq` and `ig_peak`. Genomic peak and target coordinates are zero-based. Ends are exclusive. Owner coordinates are relative to the strand-oriented 256-base target. Both `seq` and `ig_peak` have shape (tiles, 256); sequence codes follow A/C/G/T/N = 0/1/2/3/4, and `ig_peak` is the signed contribution of the observed base. Tile order determines the random seed for matching held-out windows.

## Reading the results

- `seqlets.tsv` contains the highest-scoring window in each overlapping group from the top fifth of each peak's 10-mers. The 6-mer is chosen by summed signed attribution. Its start can move up to two bases during review, provided it still overlaps the peak.
- `loci.tsv` gives the deterministic discovery/evaluation split. Overlapping 512-base input spans stay in the same fold, including opposite-strand peaks.
- `discovery_families.tsv` and `discovery_matrices.tsv` describe the families fitted on the discovery fold. A family accepts an unshifted 6-mer with at most one mismatch or an exact 5-base overlap shifted by one position. Each peak contributes one aligned sequence per family. Matrix columns report raw counts and empirical A/C/G/U probabilities; gaps are excluded.
- `matched_controls.tsv` records the evaluation backgrounds. Each selected window is paired within its tile with a window matched for core GC count and target-edge distance. The family table includes distinct foreground and background peak counts and the one-sided block sign test (`log10_p`). A peak with multiple matching windows counts once. The manuscript adjusted the *discovery* tests jointly across all assays; single-assay values here are unadjusted.
- `descriptive_families.tsv` and `descriptive_matrices.tsv` use every peak to describe recurring sequence preferences. Rank and family IDs are local to each fit.

If an assay provides few peaks, the locus split can leave either fold empty. The output gives the actual denominators; missing tests are written as `NA`.

## Combine assays and rebuild the atlas

Name each extraction directory with its assay ID, for example `work/assays/QKI__K562__ENCODE3`. Run the joint correction once after all assays have finished:

```bash
python -m motifs.atlas --runs work/assays --output work/atlas
```

`joint_enrichment.tsv` contains the log10 BH-adjusted q value for each discovery family. The correction includes every family with a held-out test, including tests with tied blocks. A family is called enriched when q < 0.05 and more held-out peaks match its foreground than its control. Adjusting a subset of assays changes the q values.

Figure 6 shows selected representatives. To reproduce the published panel, add `--membership motifs/figure6_membership.tsv` to the command above. The [membership table](figure6_membership.tsv) lists the contributing assay families. The script uses the table's populated `figure_label` rows to reconstruct `representative_matrices.tsv`. It reads discovery-fit matrices for enriched families and full-data matrices for the reference-only records. Within a group, it first averages assay matrices within each cell or tissue, then gives each cell or tissue equal weight.

The published correction covered 64,239 discovery tests. The displayed subset comprised 166 groups from 134 RBPs, with 217 contributing assay records. Five groups qualified solely through same-RBP reference agreement. The display also included 14 additional groups with positive enrichment in both K562 and HepG2 (joint q < 0.01 and at least 100 foreground peaks in each cell). The membership table preserves those choices; the joint-correction command can be used independently on new datasets.
