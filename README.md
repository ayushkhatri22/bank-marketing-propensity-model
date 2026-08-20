# Bank Marketing Propensity Model

Seven predictive models built and compared in SAS Enterprise Miner to identify which bank clients are likely to subscribe to a term deposit — and, more usefully, which ones aren't worth calling.

**Champion model:** three-way split decision tree · 9.27% validation misclassification · scored 13,564 unseen clients

![ROC curves for all seven models](docs/images/roc-curves.png)

---

## The problem

A bank runs outbound telemarketing campaigns for term deposits. Only **11.7% of clients subscribe**, so most calls cost money and return nothing. The question isn't "can we predict subscription" — it's "can we predict it well enough to stop calling the 90% who won't."

That framing matters for how the models get judged. A model that predicts "no" for every client is already right 88.3% of the time while being completely useless. So misclassification alone can't be the criterion.

## The data

31,647 client records, 17 input variables, binary target (`TargetBuy`).

| | Count | Share |
|---|-------|-------|
| Did not subscribe | 27,945 | 88.30% |
| Subscribed | 3,702 | 11.70% |

![Target distribution](docs/images/target-distribution.png)

**A missing-data problem hiding in plain sight.** The dataset reports zero nulls — but `poutcome` is 81.89% `'unknown'` and `contact` is 28.75% `'unknown'`. These are missing values wearing a category label.

That distinction drives a modelling decision: decision trees can route `'unknown'` down its own branch and treat it as a legitimate category, but logistic regression drops any incomplete row entirely. With 81.89% unknowns on `poutcome`, listwise deletion would have destroyed the dataset. So the regression path needed imputation first; the trees didn't.

![Impute node configuration](docs/images/impute-node.png)

Imputation indicators were kept as **inputs rather than rejected** — because missingness is itself informative. A client with no `pdays` value was never previously contacted, which is a genuinely different situation from one contacted 90 days ago, and the model should be able to learn that.

## Approach

70/30 train/validation split, stratified so the 88.3/11.7 class balance is preserved in both partitions. Seven models across three families:

![SAS EM workflow](docs/images/workflow-diagram.png)

| Model | Configuration |
|-------|---------------|
| Tree 1 | Binary splits, entropy (−Log p) |
| Tree 2 | Binary splits, Gini, leaf size 20, max depth 10 |
| Tree 3 | Three-way splits |
| Logistic regression | Stepwise, validation error criterion |
| Neural networks | MLP with 2, 3 and 6 hidden units |

## Results

| Model | Size | Valid Misclassification | Valid ASE | Avg Profit |
|-------|------|------------------------|-----------|------------|
| **Decision Tree 3** | 36 leaves | **0.09268** | **0.068671** | **0.90732** |
| Decision Tree 2 | 32 leaves | 0.093312 | 0.069264 | 0.906688 |
| Decision Tree 1 | 17 leaves | 0.095945 | 0.070995 | 0.904055 |
| Logistic regression | 34 params | 0.098052 | 0.069829 | 0.901948 |
| Neural network (6) | 265 params | 0.100474 | 0.100824 | 0.899526 |
| Neural network (3) | 133 params | 0.101001 | 0.101685 | 0.898999 |
| Neural network (2) | 89 params | 0.102896 | 0.101466 | 0.897104 |

![Model comparison node output](docs/images/model-comparison.png)

**Tree 3 wins on every metric.** The gain comes from the three-way split on call duration — short (<242.5s), medium (242.5–605.5s), long (≥605.5s). Separating medium-length calls into their own branch lets the model apply different rules to that borderline group, which a binary split would have lumped in with one extreme or the other.

![Decision Tree 3](docs/images/tree3.png)

**Why the ROC curve matters more than the accuracy number here.** ROC shows performance across every decision threshold, not just the default 0.5 cutoff. A targeted campaign only ever contacts the top-ranked slice of clients, so the region that counts is the 0–0.3 range on the x-axis — and that's exactly where Tree 3 separates from the rest. The neural networks lag hardest in precisely the zone the business would operate in.

**Neural networks lost, and the pattern was consistent.** 2 units underfit at 89 parameters; 6 units did best at 265 parameters and still finished behind every tree. More parameters, worse performance, no interpretability — nothing to recommend them on this dataset.

## What the models found

Duration dominated from the start. It was the top variable by Chi-Square worth (0.035109), the first split in all three trees at the same 492.5-second threshold, and the strongest regression predictor (Wald Chi-Square 2578.79). That it appears first regardless of splitting criterion is reassuring — it isn't an artefact of how impurity is measured.

![Variable worth](docs/images/variable-worth.png)

Logistic regression gave the effect sizes the trees couldn't:

![Odds ratio estimates](docs/images/odds-ratios.png)

| Factor | Odds ratio | Reading |
|--------|-----------|---------|
| Previous campaign success | 8.894 | Nearly 9× more likely to subscribe again |
| Cellular contact | 5.467 | Having a reachable mobile number matters enormously |
| March vs September | 2.052 | Roughly double |
| January vs September | 0.112 | The worst month to call |
| Blue-collar occupation | 0.723 | ~28% less likely |

Clients with housing or personal loans subscribe less — less free capital to lock into a term deposit. None of this is surprising, which is the point: the model is picking up real behaviour rather than noise.

### Segments from Tree 3's structure

| Segment | Subscription rate | vs 11.7% baseline |
|---------|------------------|-------------------|
| Long call + prior success | 87.10% | 7.4× |
| Long call in Mar/Oct/Dec/Sep | 40.20% | 3.4× |
| Short call, no prior success | 5.84% | 0.5× |
| Short call, wrong months | 4.49% | 0.4× |

The last two groups are the largest — 8,099 and 7,793 validation records. That's where most of the bank's current calling effort goes, and it's where almost none of the return comes from.

## Scoring

The champion model was applied to 13,564 unseen clients.

![Scoring output](docs/images/scoring-output.png)

- **1,297 clients (9.56%)** flagged as likely subscribers
- **12,267 clients (90.44%)** flagged not to call

Working the flagged list instead of the full file is roughly a **90% reduction in outbound calls** while retaining most likely subscribers. The `P_TargetBuy1` probability column is more useful than the binary flag in practice — it lets the bank rank all 13,564 clients and work down as far as budget allows, or lower the 0.5 threshold to trade precision for coverage.

## Limitations

Three things I'd raise before anyone deployed this.

**Duration is only known after the call.** This is the significant one. The model's strongest predictor doesn't exist at the moment you decide whom to call, so this model works for *re-contact* decisions but cannot prioritise cold calls. A separate model excluding duration would be needed for that.

**Accuracy hides deterioration on an imbalanced target.** At an 11.7% event rate, overall accuracy can look healthy while the model quietly gets worse at finding actual subscribers. Precision and recall for the positive class need tracking separately, with PSI monitored monthly for input drift.

**Learned cutoffs are economically contingent.** A 492.5-second threshold reflects the conditions in the training data. Interest rate or consumer confidence shifts would move it. Quarterly review, annual retrain.

## Tech stack

`SAS Enterprise Miner` · decision trees · logistic regression · multilayer perceptron · stepwise selection · ROC analysis · model scoring

---

*Built for BUS5PA Predictive Analytics, La Trobe University. Bank marketing dataset.*
