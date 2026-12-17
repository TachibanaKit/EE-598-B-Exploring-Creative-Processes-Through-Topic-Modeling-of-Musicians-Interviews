# Exploring Creative Processes Through Topic Modeling of Musicians’ Interviews

**Qifan Zheng** · EE 598 B · University of Washington

What topics recur when musicians talk about writing and producing songs? This project compares five unsupervised methods on **3,603 segments from 316 [Song Exploder interviews](https://songexploder.net/episodes)**. It then tests how well three zero-shot classifiers assign a single theme to each passage.

One example illustrates the challenge. In sample 67, a producer describes adding drums and bass while thinking about his father. The classifiers assign three different labels to this passage: Recording & Production, Songwriting & Vocal Expression, and Emotions & Relationships.

## Run the analysis

1. **Prepare the data.** If you have `SongExploder_cleaned.csv`, skip to step 2. Otherwise, [rebuild the segment file](#rebuild-the-segment-file) from the transcripts.
2. **Explore topics.** Open any of the first five notebooks in Google Colab and upload the CSV to `/content/`. Each notebook reads the `cleaned_text` column and performs its own preprocessing and vectorization. The five models run independently.
3. **Evaluate the themes.** Run the zero-shot notebook on the same CSV. Its codebook is built in, so it does not require a saved BERTopic model.

Use a fresh runtime per notebook. Run the setup cells first, then the data loading, preprocessing, and modeling cells in order. If an installation cell is commented out, install the missing packages before importing them:

```python
%pip install contractions nltk lemminflect spacy wordcloud yellowbrick gensim openpyxl
!python -m spacy download en_core_web_sm
```

## Notebook guide

The table follows the order of the report. Several notebooks compare multiple settings, so the last plot is not necessarily the result used in the paper.

| Notebook | Purpose and settings used in the report | Report location |
| --- | --- | --- |
| `kMeans (3).ipynb` | Compare 2–14 clusters using silhouette scores. Inspect the 11-cluster fit after reducing TF-IDF features to 20 dimensions. | Table II |
| `LDA (1).ipynb` | Fit LDA to word counts. Use the nine-topic fit from the coherence sweep and count each segment under its highest-probability topic. | Table II, Fig. 2 |
| `LSA (1).ipynb` | Apply truncated SVD to TF-IDF features. Inspect the eight-component solution for connections between topics. | Tables II–III |
| `NMF (1).ipynb` | Fit eight nonnegative components to the same TF-IDF representation. Compare guitar and drum vocabulary with LSA. | Tables II–III |
| `BERTopic.ipynb` | Cluster MiniLM embeddings and examine keywords, outliers, and the topic hierarchy. The eight broader themes reflect interpretation of the clusters. | Tables II and IV |
| `Song_Exploder_ZeroShot_100_Colab_CSV.ipynb` | Compare cosine similarity, standard NLI, and raw NLI on 100 segments. Inspect per-theme scores and classification disagreements. | Tables V–VI, Section IV |

**Run selection:** For LDA, use the sweep with `random_state=42`. The saved BERTopic notebook includes an exploratory run with 11 topics. The report describes a different run with 86 topics and 1,304 outliers.

## Zero-shot evaluation

The notebook samples 100 segments with seed 42. Keep the input rows in their original order to reproduce the sample.

1. Export `Label_Codebook.csv` and the blank `Human_Annotation_100.csv` template. The codebook contains seven themes plus **Other**.
2. Run all three classifiers to generate `ZeroShot_100_Results.csv`.
3. At the final upload prompt, supply a **completed** annotation CSV. Check that each `sample_id` matches the same passage and has one valid `human_label`.
4. Compare `ZeroShot_100_Evaluation.csv` with Table V and the standard NLI classification report with Table VI.

The reference file `LLM_Annotation_100(1).csv` uses the column name `human_label`. Against those labels, standard NLI matched 60 of 100 segments, raw NLI matched 55, and cosine similarity matched 41.

## Rebuild the segment file

Place the three Python scripts beside `song_exploder_raw.xlsx` and run the commands below from that directory. The workbook contains one episode per row, with text in numbered columns beginning at `raw_text_part_1`.

```bash
python -m pip install numpy pandas scikit-learn sentence-transformers

# 1. Clean transcripts and identify speakers.
python 01_data_cleaning_v5.py --input song_exploder_raw.xlsx --output-dir clean

# 2. Split long passages and merge semantically similar neighboring units.
python 02_semantic_segmentation.py \
  --input clean/cleaned_interviews.csv --output-dir segments \
  --merge-threshold 0.40 --short-relax 0.15 --min-words 65 --max-words 250

# 3. Compare short passages with both neighbors and filter by length.
python 03_short_segment_merging.py \
  --input segments/semantic_segments.csv \
  --base-units segments/base_units.csv --output-dir refined \
  --target-words 30 --model-min-words 30 --max-words 250
```

The study started with 4,451 segments. Merging reduced this to 4,006; excluding 403 remaining short passages left 3,603 segments of 30–250 words.

The scripts write `segment_text`, but the notebooks read `cleaned_text`. Run this Python snippet in the same directory to prepare the shared input without changing row order:

```python
import pandas as pd

df = pd.read_csv("refined/model_ready_segments.csv")
df = df.rename(columns={"segment_text": "cleaned_text"})
assert df["cleaned_text"].notna().all()
assert df["word_count"].between(30, 250).all()
df.to_csv("SongExploder_cleaned.csv", index=False, encoding="utf-8-sig")
print(f"{len(df):,} segments ready for analysis")
```
