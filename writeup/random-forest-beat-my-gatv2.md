# Random Forest beat my graph neural network, and fixing my bug made it worse

I built a graph attention network to flag illicit Bitcoin transactions. On paper it is a perfect
fit: the [Elliptic data set](https://www.kaggle.com/ellipticco/elliptic-data-set) is a graph of
about 200,000 transactions, and money laundering is about who pays whom.

A Random Forest that never sees an edge beat it on every seed.

| Model | Illicit precision | Illicit recall | Illicit F1 (4 seeds) |
|---|---|---|---|
| Random Forest | 0.987 | 0.692 | **0.813 ± 0.005** |
| MLP, no edges | 0.378 | 0.555 | 0.448 ± 0.038 |
| GCN | 0.137 | 0.825 | 0.234 ± 0.011 |
| GATv2 | 0.121 | 0.880 | 0.213 ± 0.016 |

Training uses time steps 1–34 and testing uses 35–49, so every model is judged on the future.

## What losing looks like

F1 hides how different these models are to use. On seed 0, the forest raised 766 alerts and 755 were
right. GATv2 raised 6,550 and 882 were right. It found 127 more illicit transactions and charged
5,657 extra false alarms for them. An analyst can work through the first queue, not the second.

Both graph models fail this way, and both lose to a plain MLP on the same features. So the edges did
not just fail to help. Passing messages along them made things worse. My reading is that the illicit
signal spreads to innocent neighbours, and whole neighbourhoods get flagged.

Part of the explanation is the data. Of the 165 features, 72 already summarise each transaction's
neighbours, so the forest gets some of the graph for free. Only some, though: those 72 columns carry
22.5% of its feature importance, and none is in its top ten.

## The bug I had not looked for

My first results were kinder to the graph models. GATv2 scored 0.427 on seed 0, not 0.231.

For early stopping I held out the latest 15% of training nodes, sorted by the first feature column. I
believed that column was the time step. It is not. PyTorch Geometric drops the time step when it
loads this data set, and column 0 is an anonymous feature whose correlation with time is −0.026.

So my "latest" validation nodes were an arbitrary sample. The model was choosing its checkpoint on
data that looked like its training data.

I even had a test for this. It checked that no training node came after a validation node, and it
passed every time, because it sorted by whatever column I gave it. It never asked whether that column
was time.

I recovered the real time step from the raw CSV, checked that it reproduces the library's own
train/test split exactly, and retrained everything:

| Seed 0, illicit F1 | Wrong validation | Real validation |
|---|---|---|
| Random Forest | 0.809 | 0.817 |
| MLP | 0.656 | 0.483 |
| GATv2 | 0.427 | 0.231 |
| GCN | 0.409 | 0.219 |

The forest does not use the validation set. Its small change comes from a different scikit-learn
version. The neural models fell sharply, and the ranking stayed the same.

## What I would tell myself at the start

1. **Run the boring baseline first.** The forest trains in seconds. Without it, I might have reported
   GATv2's 88% recall as a success.
2. **Test the assumption, not only the logic.** My split was correct code on the wrong column.
3. **Look at alerts, not only F1.** "One alert in seven is real" is something a fraud team can judge.
4. **Publish the correction.** The old numbers were better for my model. They were also wrong.

## What this does not show

This is one data set, four seeds and no large hyperparameter search. Neighbour sampling, edge dropout
or a minimum number of epochs might close some of the gap, and I have not tested them. No model here
copes well after time step 43, when a dark market shut down and the pattern of illicit activity
changed. It is not evidence that graph networks lose to trees in general.

The code, every run file and the confusion matrices are in
[elliptic-gatv2-aml](https://github.com/siddharthgaur1/elliptic-gatv2-aml).
