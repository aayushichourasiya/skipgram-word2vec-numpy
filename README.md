# Skip-gram Word Embeddings from Scratch (NumPy)

A word2vec skip-gram model with negative sampling, written in pure NumPy and trained on the Brown Corpus.

## Problem

Most word2vec tutorials call gensim and stop there. This project builds skip-gram with negative sampling by hand in NumPy to show what actually happens during training: generating context pairs, sampling negatives, and the gradient updates. The embeddings are trained on the Brown Corpus and judged by whether nearest neighbours make semantic sense.

## What it does

- Cleans the Brown Corpus: lowercasing, alphabetic tokens only, stopword removal, min count 5
- Subsamples very frequent words (threshold 1e-3)
- Builds about 1.75 million (target, context) pairs with a dynamic window of up to 4
- Trains 100-dimensional embeddings with 5 negative samples per pair, mini-batch SGD, 20 epochs
- Finds nearest neighbours by cosine similarity

## Results

Vocabulary: 13,173 words. Training loss fell from 3.02 to 1.68 over 20 epochs (about 38 s per epoch on CPU).

![Training loss](images/training_loss.png)

| Word | Top-5 neighbours |
|---|---|
| king | bey, prince, farouk, edward, archbishop |
| school | graduate, divinity, desegregated, vocational, educators |
| food | soybean, beverage, refrigerated, crops, spoilage |
| war | civil, exploit, korean, vietnamese, veteran |
| money | yow, lodging, sums, borrow, dollar |
| government | balafrej, rupees, hereinafter, claimants, souvanna |

The model picks up topic and phrase relations well ("civil war", "graduate school"). Rare words just above the min count stay noisy because they get few updates, which shows up in words like yow and balafrej. The notebook has the full analysis.

## Implementation notes

- Two embedding matrices (target and context); only the target matrix is kept
- Negatives drawn from a unigram^0.75 table
- Sigmoid inputs and per-sample gradients are clipped for numerical stability
- Learning rate decays from 0.05 to about 0.003

## Run it

```bash
pip install -r requirements.txt
jupyter notebook skipgram_brown_corpus.ipynb
```

The Brown Corpus and stopword list download through NLTK on first run.

## Credits

Built with Rita Agarwal, AVS K Akshith and Monica Prabhakar Lambate.
