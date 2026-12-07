---
title: "Tree-Based Methods: Basics"
date: 2021-11-14
permalink: /posts/2021/10/Tree-based-methods/
excerpt: "A mathematical introduction to tree-based methods: decision trees, cost-complexity pruning, bagging, out-of-bag error, random forests, and boosting (AnyBoost, GBRT, and AdaBoost)."
tags:
  - Decision Trees
  - CART
  - Regression Trees
  - Classification Trees
  - Bagging
  - Random Forests
  - Boosting
---

<figure class="figure--hero">
<img src="/images/Random_Forest.gif" alt="Illustration of tree-based ensemble predictions">
</figure>

This post introduces the foundations of **tree-based methods** for supervised learning, covering single decision trees (for both regression and classification), cost-complexity pruning, and the three main ensemble strategies built on top of them: **bagging**, **random forests**, and **boosting** (including generic boosting, Gradient Boosted Regression Trees, and AdaBoost). A printable [PDF cheatsheet](/files/Tree_based_Methods.pdf) of these notes is also available.

<div class="toc-box">
<div class="toc-box__title">Contents</div>
<ol>
<li><a href="#introduction-and-tree-structure">Introduction &amp; Tree Structure</a></li>
<li><a href="#regression-trees">Regression Trees &amp; Pruning</a></li>
<li><a href="#classification-trees">Classification Trees</a></li>
<li><a href="#bagging">Bagging &amp; Out-of-Bag Error</a></li>
<li><a href="#random-forests">Random Forests</a></li>
<li><a href="#boosting">Boosting (AnyBoost, GBRT, and AdaBoost)</a></li>
<li><a href="#learning-resources">Learning Resources &amp; References</a></li>
</ol>
</div>

## Introduction and Tree Structure {#introduction-and-tree-structure}

The core idea of **decision-tree methods** is to stratify or segment the predictor space into a number of simple, non-overlapping regions. Because the set of splitting rules used to partition the feature space can be summarized as a tree, these approaches are straightforward to visualize and interpret.

However, a single decision tree is rarely competitive with the best supervised learning methods in terms of predictive accuracy. To overcome this limitation, ensemble methods—**bagging**, **random forests**, and **boosting**—grow multiple trees and combine them into a single consensus prediction. Aggregating many trees often leads to dramatic gains in prediction accuracy, for both **regression** and **classification** tasks.

<figure class="figure--md">
<img src="/images/tree-based-methods/examples_treess.png" alt="Example of a decision tree for a classification task">
<figcaption>Figure 1: Example of a decision tree for a binary classification task.</figcaption>
</figure>

A decision tree is composed of three kinds of nodes:

- **Root node:** the starting point at the top of the tree representing the full predictor space.
- **Internal nodes:** the points along the tree where the predictor space is split according to a feature threshold.
- **Terminal nodes (or leaf nodes):** the final regions at the bottom of the tree, each associated with a prediction.

<figure class="figure--sm">
<img src="/images/tree-based-methods/Basic-structure-of-a-decision-tree.png" alt="General structure of a decision tree showing root, internal, and leaf nodes">
<figcaption>Figure 2: General structure of a decision tree.</figcaption>
</figure>

---

## Regression Trees {#regression-trees}

We first focus on regression problems, where the response $$y_i \in \mathbb{R}$$. Building a regression tree consists of two conceptual steps:

1. Divide the predictor space—the set of possible values for $$X_1, X_2, \dots, X_p$$—into $$J$$ distinct, non-overlapping regions $$R_1, R_2, \dots, R_J$$.
2. For every observation that falls into region $$R_j$$, output the same prediction: the mean of the response values of the training observations in $$R_j$$, denoted $$\hat{y}_{R_j}$$.

In theory, the regions $$R_1, \dots, R_J$$ could have arbitrary shapes. For simplicity and interpretability, we restrict them to **high-dimensional rectangles (or boxes)**. The goal is to find the boxes $$R_1, \dots, R_J$$ that minimize the **Residual Sum of Squares (RSS)**:

$$
\sum_{j=1}^{J} \sum_{i:\, x_i \in R_j} \left(y_i - \hat{y}_{R_j}\right)^2,
$$

where $$\hat{y}_{R_j}$$ is the mean response among training observations in region $$R_j$$.

### Recursive Binary Splitting

Because it is **computationally infeasible** to evaluate every possible partition of the feature space into $$J$$ boxes, we adopt a **top-down, greedy** procedure known as **recursive binary splitting**.

- *Top-down:* we start at the top of the tree (where all observations belong to a single region) and successively split the predictor space into two new branches at each step.
- *Greedy:* at each step we choose the best immediate split rather than looking ahead to find a globally optimal tree.

Concretely, at each step we consider every predictor $$X_j$$ and every candidate cutpoint $$s$$ (with $$n$$ observations, there are at most $$n - 1$$ distinct cutpoints per feature) to partition the current region into $$\{X \mid X_j < s\}$$ and $$\{X \mid X_j \ge s\}$$, selecting the pair $$(j, s)$$ that produces **the greatest reduction in RSS**. We then repeat the process on one of the resulting regions until a stopping criterion is met. For a new test observation, the prediction is simply the mean response of the terminal region to which it belongs.

<figure>
<img src="/images/tree-based-methods/decision_tree_steps.png" alt="Step-by-step illustration of recursive binary splitting with two features">
<figcaption>Figure 3: Recursive binary splitting in a two-dimensional predictor space.</figcaption>
</figure>

### Overfitting and Cost-Complexity Pruning

When should we stop growing a tree? Growing the tree as large as possible—for instance, until each leaf contains very few observations—yields low training error but typically suffers from severe **overfitting**. Smaller trees with fewer splits generally achieve *lower variance* and *better interpretability*, at the expense of a small increase in bias.

A naive stopping rule is to split a node only when the decrease in RSS exceeds some fixed threshold. This strategy is short-sighted: an apparently weak split early on can unlock a highly informative split one level deeper.

A much better approach is **pruning**: first grow a very large tree $$T_0$$, and then prune it back to obtain an optimal subtree. This is accomplished via **cost-complexity pruning** (also called **weakest link pruning**). For each nonnegative tuning parameter $$\alpha \ge 0$$, we find the subtree $$T \subset T_0$$ that minimizes the penalized objective:

$$
\sum_{m=1}^{\lvert T \rvert} \sum_{i:\, x_i \in R_m} \left(y_i - \hat{y}_{R_m}\right)^2 + \alpha \lvert T \rvert,
$$

where $$\lvert T \rvert$$ denotes the number of terminal nodes of $$T$$ (measuring tree complexity). As $$\alpha$$ increases from $$0$$, branches are pruned in a nested sequence, trading off training fit against tree size. The optimal value of $$\alpha$$ is selected via **cross-validation**.

<figure>
<img src="/images/tree-based-methods/links_tree_space.png" alt="A regression tree alongside the corresponding rectangular partition of the 2D feature space">
<figcaption>Figure 4: Correspondence between a decision tree (left) and the partitioned predictor space (right).</figcaption>
</figure>

---

## Classification Trees {#classification-trees}

Classification trees share the exact same structure and recursive binary splitting procedure as regression trees, with two key adaptations:

1. **Prediction rule:** for each observation, we predict **the most commonly occurring class** among the training observations in its terminal region.
2. **Splitting criterion:** RSS is no longer appropriate for categorical outcomes; instead, we measure node impurity using **Gini impurity** or **cross-entropy (deviance)**.

Let $$\hat{p}_{mk}$$ denote the proportion of training observations in region $$R_m$$ belonging to the $$k$$-th class (for $$k = 1, \dots, K$$).

### Gini Impurity

$$
G = \sum_{k=1}^{K} \hat{p}_{mk}(1 - \hat{p}_{mk}).
$$

The Gini index measures total variance across the $$K$$ classes. It takes small values whenever the class proportions $$\hat{p}_{mk}$$ are close to $$0$$ or $$1$$—that is, when a node is "pure" and dominated by a single class.

### Cross-Entropy (Deviance)

$$
D = - \sum_{k=1}^{K} \hat{p}_{mk} \log(\hat{p}_{mk}).
$$

Since $$0 \le \hat{p}_{mk} \le 1$$, we have $$-\hat{p}_{mk} \log(\hat{p}_{mk}) \ge 0$$, and $$D$$ is likewise close to zero when a single class predominates in region $$R_m$$. In practice, Gini impurity and cross-entropy behave very similarly when growing a tree.

<figure class="figure--sm">
<img src="/images/tree-based-methods/example_classification.png" alt="Example of a 2D classification tree partitioning apples and pears">
<figcaption>Figure 5: Example of a classification tree separating two classes using axis-aligned splits.</figcaption>
</figure>

### Trees vs. Linear Models

Decision trees are easy to explain, can be displayed graphically, naturally handle qualitative predictors, and loosely mirror human decision-making. Yet single trees are not always the right tool. Because every split is axis-aligned, a tree struggles to approximate a simple diagonal linear boundary, whereas it easily captures rectangular decision regions that linear models miss:

<figure class="figure--md">
<img src="/images/tree-based-methods/trees_vs_linear.png" alt="Comparison of linear decision boundaries and axis-aligned tree boundaries">
<figcaption>Figure 6: Linear models excel on linear decision boundaries (top), while decision trees excel on axis-aligned rectangular boundaries (bottom). From Hastie, Tibshirani, and Friedman, <em>The Elements of Statistical Learning</em>.</figcaption>
</figure>

Because single trees suffer from high variance and limited predictive accuracy, we next turn to ensemble methods that **aggregate many decision trees** to achieve much stronger generalization.

---

## Bagging {#bagging}

**Bagging** (**b**ootstrap **agg**regat**ing**) is a general-purpose procedure for **reducing the variance** of a high-variance statistical learning method, and it is especially effective for decision trees.

Given an original training set $$D$$ of size $$n$$:

1. Generate $$B$$ bootstrap training sets $$D_1, \dots, D_B$$, each of size $$n$$, by sampling observations from $$D$$ **with replacement**.
2. Fit a deep (typically unpruned) decision tree on each bootstrap sample $$D_b$$, obtaining prediction function $$\hat{f}^{*b}(x)$$ for $$b = 1, \dots, B$$.
3. Combine the individual predictions:
   - For **regression**, average the predictions across all $$B$$ trees:
     $$
     \hat{f}_{\text{bag}}(x) = \frac{1}{B} \sum_{b=1}^{B} \hat{f}^{*b}(x).
     $$
   - For **classification**, take the **majority vote** across the $$B$$ trees.

Each individual unpruned tree has high variance and low bias; averaging across $$B$$ trees substantially reduces variance without increasing bias.

### Out-of-Bag (OOB) Error Estimation

Bagging comes with a convenient, built-in way to **estimate test error** without needing a separate validation set or cross-validation.

Let $$D = \{x_1, \dots, x_n\}$$. For any observation $$x_i$$, the probability that it is selected at least once in a bootstrap sample of size $$n$$ is

$$
1 - \left(1 - \frac{1}{n}\right)^n \xrightarrow[n \to \infty]{} 1 - e^{-1} \approx 0.632.
$$

This limit is approached very quickly as $$n$$ grows. Consequently, each tree uses roughly two-thirds of the observations, and the remaining one-third—the **out-of-bag (OOB) observations**—were never seen when fitting that tree.

To predict the response for observation $$i$$, we aggregate (by averaging or majority vote) only the predictions from the roughly $$B/3$$ trees for which $$i$$ was OOB. Computing the resulting error across all $$n$$ observations yields the **OOB error**, a valid and computationally free estimate of the bagged model's test error.

---

## Random Forests {#random-forests}

**Random forests** improve upon bagged trees through a small but crucial tweak that **decorrelates the trees**, further reducing variance when their predictions are averaged.

In standard bagging, if one or two predictors are very strong, almost every bootstrap tree will choose those same predictors for its top splits. The resulting trees look quite similar—their predictions are highly correlated—and averaging correlated quantities yields a smaller variance reduction than averaging uncorrelated ones.

Random forests address this directly: at **every split** of every tree, instead of considering all $$M$$ predictors, **only a random subset of $$m < M$$ predictors** is considered as split candidates. A standard default choice is $$m \approx \sqrt{M}$$ (and $$m$$ can also be tuned via the OOB error).

<figure class="figure--md">
<img src="/images/tree-based-methods/rf_bagging.png" alt="Comparison between Random Forests (random subset of m features per split) and Bagging (all M features per split)">
<figcaption>Figure 7: Random forests consider a random subset of <em>m &lt; M</em> features at each split, whereas bagging considers all <em>M</em> features.</figcaption>
</figure>

---

## Boosting {#boosting}

Boosting originated from a theoretical question posed by Michael Kearns in 1988: ***can a set of weak learners be combined to create a single strong learner?*** In 1990, Robert Schapire gave an affirmative answer by constructing an **additive ensemble iteratively**:

$$
H_T(x) = \sum_{t=1}^{T} \alpha_t h_t(x).
$$

### How Boosting Differs from Bagging and Random Forests

Like bagging and random forests, boosting combines many base learners (typically shallow trees). The fundamental difference is that **boosting builds trees sequentially**: starting from $$H_0 = 0$$, each new learner $$\alpha_t h_t(x)$$ is trained to correct the mistakes of the current ensemble $$H_{t-1}$$.

Because boosting learns slowly and additively, it reduces bias as well as variance—and it applies naturally to both classification and regression. However, unlike bagging and random forests, **boosting can overfit** if the number of trees $$T$$ is chosen too large, so $$T$$ (along with the step size $$\alpha$$ and tree depth) must be tuned carefully.

### General Mathematical Formulation (AnyBoost)

Consider a **convex and differentiable** empirical loss function

$$
\ell(H) = \frac{1}{n} \sum_{i=1}^{n} \ell\big(H(x_i), y_i\big).
$$

At iteration $$t$$, given a small step size $$\alpha > 0$$, we seek the base learner $$h \in \mathbb{H}$$ that best reduces the loss when added to the current ensemble $$H_t$$:

$$
h_{t+1} = \operatorname*{arg\,min}_{h \in \mathbb{H}} \, \ell(H_t + \alpha h),
$$

and then update $$H_{t+1} := H_t + \alpha h_{t+1}$$.

Treating $$\ell(H)$$ as a function of the vector of predictions $$\big(H(x_1), \dots, H(x_n)\big)$$, a first-order Taylor expansion for sufficiently small $$\alpha$$ gives:

$$
\ell(H_t + \alpha h) \approx \ell(H_t) + \langle \nabla \ell(H_t), \alpha h \rangle.
$$

Minimizing this linear approximation over $$h \in \mathbb{H}$$ simplifies to:

$$
\operatorname*{arg\,min}_{h \in \mathbb{H}} \, \ell(H_t + \alpha h)
\approx \operatorname*{arg\,min}_{h \in \mathbb{H}} \sum_{i=1}^{n} \frac{\partial \ell}{\partial H(x_i)} \, \alpha h(x_i)
= \operatorname*{arg\,min}_{h \in \mathbb{H}} \sum_{i=1}^{n} r_i \, h(x_i),
$$

where $$r_i := \frac{\partial \ell}{\partial H(x_i)}\big\vert_{H = H_t}$$ is the functional gradient evaluated at $$x_i$$.

<div class="callout">
<p><strong>Remark (Descent condition):</strong> We make progress—meaning the loss decreases—as long as the inner product \(\sum_{i=1}^{n} r_i h(x_i) \lt 0\).</p>
<p><strong>Example (Squared loss):</strong> For \(\ell(H) = \frac{1}{2} \sum_{i=1}^{n} (H(x_i) - y_i)^2\), we have \(r_i = H(x_i) - y_i\). Making \(\sum_{i=1}^n r_i h(x_i)\) negative means choosing \(h\) to move \(H(x_i)\) closer to \(y_i\).</p>
</div>

Assuming we have a weak-learning oracle $$\mathbb{A}$$ that solves $$\mathbb{A}\big(\{(x_1, r_1), \dots, (x_n, r_n)\}\big) = \operatorname*{arg\,min}_{h \in \mathbb{H}} \sum_{i=1}^{n} r_i h(x_i)$$, we obtain the generic boosting algorithm (**AnyBoost**):

<div class="algorithm">
<div class="algorithm__title">Algorithm 1: Generic Boosting (AnyBoost)</div>
<div class="algorithm__body">
<p><strong>Input:</strong> loss \(\ell\), step sizes \(\alpha\), dataset \(\{(x_i, y_i)\}_{i=1}^n\), weak learner \(\mathbb{A}\)</p>
<p>\(H_0 \leftarrow 0\)</p>
<p><strong>for</strong> \(t = 0, \dots, T - 1\) <strong>do</strong></p>
<div class="algorithm__block">
<p>\(\forall i \in \{1, \dots, n\}: \quad r_i \leftarrow \dfrac{\partial \ell\big((H_t(x_1), y_1), \dots, (H_t(x_n), y_n)\big)}{\partial H(x_i)}\)</p>
<p>\(h_{t+1} \leftarrow \mathbb{A}\big(\{(x_1, r_1), \dots, (x_n, r_n)\}\big) = \operatorname*{arg\,min}_{h \in \mathbb{H}} \sum_{i=1}^{n} r_i h(x_i)\)</p>
<p><strong>if</strong> \(\sum_{i=1}^{n} r_i h_{t+1}(x_i) \lt 0\) <strong>then</strong></p>
<div class="algorithm__block">
<p>\(H_{t+1} \leftarrow H_t + \alpha_{t+1} h_{t+1}\)</p>
</div>
<p><strong>else</strong></p>
<div class="algorithm__block">
<p><strong>return</strong> \(H_t\)</p>
</div>
<p><strong>end if</strong></p>
</div>
<p><strong>end for</strong></p>
<p><strong>return</strong> \(H_T\)</p>
</div>
</div>

### Gradient Boosted Regression Trees (GBRT)

Gradient Boosted Regression Trees specialize the framework above to regression trees—widely used in tabular prediction and ranking systems (such as search engines).

- **Setting:** targets $$y_i \in \mathbb{R}$$ (applicable to regression or classification via a suitable loss); base learners $$h \in \mathbb{H}$$ are fixed-depth regression trees (typically depth $$d \in \{4, 6\}$$); step size $$\alpha$$ is fixed to a small constant.
- **Normalization assumption:** since we only care about the descent *direction*, we assume $$\sum_{i=1}^{n} h(x_i)^2 = \text{const}$$ (in practice, predictions can be normalized).

Define the negative gradients (pseudo-residuals) $$t_i := -r_i = -\frac{\partial \ell}{\partial H(x_i)}$$. Using the constant-norm assumption, minimizing the inner product is equivalent to fitting a least-squares regression tree to the pseudo-residuals $$\{(x_i, t_i)\}_{i=1}^n$$:

$$
\begin{aligned}
\operatorname*{arg\,min}_{h \in \mathbb{H}} \sum_{i=1}^{n} r_i h(x_i)
&= \operatorname*{arg\,min}_{h \in \mathbb{H}} \left\{ -2 \sum_{i=1}^{n} t_i h(x_i) \right\} \\
&= \operatorname*{arg\,min}_{h \in \mathbb{H}} \sum_{i=1}^{n} \left( t_i^2 - 2 t_i h(x_i) + h(x_i)^2 \right) \\
&= \operatorname*{arg\,min}_{h \in \mathbb{H}} \sum_{i=1}^{n} \big(h(x_i) - t_i\big)^2.
\end{aligned}
$$

In the special case of squared loss $$\ell(H) = \frac{1}{2}\sum_{i=1}^n (H(x_i) - y_i)^2$$, the pseudo-residuals are simply the ordinary residuals $$t_i = y_i - H(x_i)$$. Each new tree therefore fits the remaining errors of the ensemble so far:

<div class="algorithm">
<div class="algorithm__title">Algorithm 2: Gradient Boosted Regression Trees (GBRT, Squared Loss)</div>
<div class="algorithm__body">
<p><strong>Input:</strong> step size \(\alpha\), dataset \(\{(x_i, y_i)\}_{i=1}^n\), regression-tree class \(\mathbb{H}\)</p>
<p>\(H \leftarrow 0\)</p>
<p><strong>for</strong> \(t = 1, \dots, T\) <strong>do</strong></p>
<div class="algorithm__block">
<p>\(\forall i \in \{1, \dots, n\}: \quad t_i \leftarrow y_i - H(x_i)\)</p>
<p>\(h \leftarrow \operatorname*{arg\,min}_{h \in \mathbb{H}} \sum_{i=1}^{n} \big(h(x_i) - t_i\big)^2\)</p>
<p>\(H \leftarrow H + \alpha h\)</p>
</div>
<p><strong>end for</strong></p>
<p><strong>return</strong> \(H\)</p>
</div>
</div>

### AdaBoost (Adaptive Boosting)

AdaBoost recovers another classic boosting algorithm from the exact same functional-gradient view by choosing the **exponential loss** for binary classification.

- **Setting:** binary labels $$y_i \in \{-1, +1\}$$; binary weak classifiers $$h(x_i) \in \{-1, +1\}$$; step size $$\alpha$$ chosen via exact line search after finding $$h$$; loss function:
  $$
  \ell(H) = \sum_{i=1}^{n} e^{-y_i H(x_i)}.
  $$

Computing the gradient with respect to $$H(x_i)$$ gives

$$
r_i := \frac{\partial \ell}{\partial H(x_i)} = -y_i e^{-y_i H(x_i)}.
$$

Define the normalization constant $$Z := \sum_{i=1}^{n} e^{-y_i H(x_i)}$$ and normalized sample weights $$w_i := \frac{1}{Z} e^{-y_i H(x_i)}$$, so that $$\sum_{i=1}^{n} w_i = 1$$. Intuitively, $$w_i$$ measures **the relative contribution of training point $$(x_i, y_i)$$ to the overall loss**—misclassified points receive higher weight.

#### Step 1: Finding the weak learner $$h$$

Minimizing $$\sum_{i=1}^{n} r_i h(x_i)$$ is equivalent to minimizing $$-\sum_{i=1}^{n} w_i y_i h(x_i)$$. Because $$y_i h(x_i) = +1$$ when $$h(x_i) = y_i$$ and $$-1$$ when $$h(x_i) \neq y_i$$:

$$
\begin{aligned}
\operatorname*{arg\,min}_{h \in \mathbb{H}} \left\{ -\sum_{i=1}^{n} w_i y_i h(x_i) \right\}
&= \operatorname*{arg\,min}_{h \in \mathbb{H}} \left\{ \sum_{i:\, h(x_i) \neq y_i} w_i - \sum_{i:\, h(x_i) = y_i} w_i \right\} \\
&= \operatorname*{arg\,min}_{h \in \mathbb{H}} \sum_{i:\, h(x_i) \neq y_i} w_i,
\end{aligned}
$$

which is simply the **weighted classification error**:

$$
\epsilon := \sum_{i:\, h(x_i) \neq y_i} w_i.
$$

From the Taylor descent condition, the inner product is strictly negative whenever $$\epsilon - (1 - \epsilon) < 0$$, i.e., **whenever $$\epsilon < \frac{1}{2}$$** (the weak learner only needs to perform slightly better than random guessing on the weighted dataset).

#### Step 2: Finding the optimal step size $$\alpha$$

With $$h$$ fixed, AdaBoost finds $$\alpha$$ by exact line search:

$$
\alpha = \operatorname*{arg\,min}_{\alpha} \, \ell(H_t + \alpha h).
$$

Differentiating $$\ell(H_t + \alpha h) = Z \left[ (1 - \epsilon) e^{-\alpha} + \epsilon e^{\alpha} \right]$$ with respect to $$\alpha$$ and setting the derivative to zero yields the closed-form solution:

$$
\alpha = \frac{1}{2} \ln\!\left(\frac{1 - \epsilon}{\epsilon}\right).
$$

Updating $$H_{t+1} = H_t + \alpha h$$ and re-normalizing the exponential weights gives the standard AdaBoost update rule:

<div class="algorithm">
<div class="algorithm__title">Algorithm 3: AdaBoost</div>
<div class="algorithm__body">
<p><strong>Input:</strong> dataset \(\{(x_i, y_i)\}_{i=1}^n\) with \(y_i \in \{-1, +1\}\), weak learner \(\mathbb{A}\)</p>
<p>\(H_0 \leftarrow 0\), &nbsp; \(\forall i: w_i \leftarrow \dfrac{1}{n}\)</p>
<p><strong>for</strong> \(t = 0, \dots, T - 1\) <strong>do</strong></p>
<div class="algorithm__block">
<p>\(h \leftarrow \operatorname*{arg\,min}_{h \in \mathbb{H}} \sum_{i:\, h(x_i) \neq y_i} w_i \quad \big[\text{via } \mathbb{A}\big(\{(w_i, x_i, y_i)\}_{i=1}^n\big)\big]\)</p>
<p>\(\epsilon \leftarrow \sum_{i:\, h(x_i) \neq y_i} w_i\)</p>
<p><strong>if</strong> \(\epsilon \lt \dfrac{1}{2}\) <strong>then</strong></p>
<div class="algorithm__block">
<p>\(\alpha \leftarrow \dfrac{1}{2} \ln\!\left(\dfrac{1 - \epsilon}{\epsilon}\right)\)</p>
<p>\(H_{t+1} \leftarrow H_t + \alpha h\)</p>
<p>\(\forall i: \quad w_i \leftarrow \dfrac{w_i e^{-\alpha h(x_i) y_i}}{2\sqrt{\epsilon(1 - \epsilon)}}\)</p>
</div>
<p><strong>else</strong></p>
<div class="algorithm__block">
<p><strong>return</strong> \(H_t\)</p>
</div>
<p><strong>end if</strong></p>
</div>
<p><strong>end for</strong></p>
<p><strong>return</strong> \(H_T\)</p>
</div>
</div>

---

## Key Terms {#key-terms}

Decision tree, CART, regression tree, classification tree, recursive binary splitting, greedy algorithm, cost-complexity pruning, Gini impurity, cross-entropy / deviance, bootstrapping, bagging, out-of-bag (OOB) error, random forest, boosting, AnyBoost, Gradient Boosted Regression Trees (GBRT), AdaBoost.

---

## Learning Resources & References {#learning-resources}

- **Stanford Online — Statistical Learning** (Chapter 8): [course page](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning) and [YouTube lectures](https://www.youtube.com/watch?v=XvdLKUOldkE&list=PLOg0ngHtcqbPTlZzRHA2ocQZqB1D_qZ5V&index=48).
- **Textbooks:** [*An Introduction to Statistical Learning*](https://web.stanford.edu/~hastie/ISLR2/ISLRv2_website.pdf) (James, Witten, Hastie, and Tibshirani) and [*The Elements of Statistical Learning*](https://web.stanford.edu/~hastie/Papers/ESLII.pdf) (Hastie, Tibshirani, and Friedman).
- **Kilian Weinberger (Cornell CS 4780):** [YouTube lectures](https://www.youtube.com/channel/UC7p_I0qxYZP94vhesuLAWNA/videos) (Lectures 28–34) and [written lecture notes](http://www.cs.cornell.edu/courses/cs4780/2018fa/lectures/lecturenote17.html) (Notes 17–19, including boosting derivations and pseudocode).
- **Random forest tree count:** [ResearchGate discussion on determining the number of trees in a random forest](https://www.researchgate.net/post/How_to_determine_the_number_of_trees_to_be_generated_in_Random_Forest_algorithm).
