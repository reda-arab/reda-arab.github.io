---
title: "PCA: An Intuitive Mathematical Explanation"
date: 2021-10-05
permalink: /posts/2021/10/PCA-explanation/
excerpt: "An intuitive yet rigorous mathematical derivation of Principal Component Analysis (PCA) using Singular Value Decomposition and orthogonal projections."
tags:
  - PCA
  - Dimension Reduction
  - Data Compression
---

<figure class="figure--hero">
<img src="/images/PCA.jpg" alt="Illustration of Principal Component Analysis">
</figure>

This post builds an intuitive, self-contained mathematical derivation of **Principal Component Analysis (PCA)**—from basic orthogonal projections and Singular Value Decomposition (SVD) to choosing the reduced dimension $$k$$ and understanding why principal components are decorrelated. Printable PDF versions are also available in [English](/files/PCA_explanation_english.pdf) and [French](/files/PCA_Explication_intuitive_francais.pdf).

<div class="toc-box">
<div class="toc-box__title">Contents</div>
<ol>
<li><a href="#goal-and-notation">Goal &amp; Notation</a></li>
<li><a href="#preliminary-mathematics">Preliminary Mathematics (SVD &amp; Projections)</a></li>
<li><a href="#pca-in-one-dimension">PCA Intuition: Projecting onto 1D</a></li>
<li><a href="#general-formulation">General Formulation in <em>k</em> Dimensions</a></li>
<li><a href="#resolution-and-choice-of-k">Resolution, Choice of <em>k</em>, and Properties</a></li>
<li><a href="#learning-resources">Further Reading &amp; Resources</a></li>
</ol>
</div>

## Goal and Notation {#goal-and-notation}

The goal of **Principal Component Analysis (PCA)** is to transform a feature space of dimension $$p$$ into a lower-dimensional space of dimension $$k < p$$. Common uses include:

- **Visualization** (projecting high-dimensional data into $$k = 2$$ or $$3$$ dimensions),
- **Data compression** and **computational speedup** (fewer features to store and process),
- **Decorrelation:** constructing new **uncorrelated features** (principal components).

<div class="callout">
<p><strong>Core Principle:</strong> Project our data \(x_1, x_2, \dots, x_n \in \mathbb{R}^p\) onto a \(k\)-dimensional subspace (\(k \lt p\)) such that the <em>total variance</em>—the spread of the projected data—is maximized.</p>
</div>

### Notation and Preprocessing

We stack our $$n$$ observations (each with $$p$$ features) into the data matrix $$X \in \mathbb{R}^{n \times p}$$:

$$
X = \begin{pmatrix} x_1^T \\ x_2^T \\ \vdots \\ x_n^T \end{pmatrix} = \begin{pmatrix} X_1 & X_2 & \dots & X_p \end{pmatrix}.
$$

In practice, we **center and standardize** each feature before applying PCA:

$$
x \longmapsto \frac{x - \bar{x}}{\sigma_x}.
$$

Centering simplifies the algebra (making the mean zero), while standardizing prevents a single feature measured on a much larger numerical scale from dominating the total variance.

---

## Preliminary Mathematics {#preliminary-mathematics}

### Singular Value Decomposition (SVD)

<div class="callout">
<p><strong>Theorem (SVD):</strong> Any real matrix \(X \in \mathbb{R}^{n \times p}\) can be factored as \(X = U D V^T\), where \(U \in \mathbb{R}^{n \times n}\) and \(V \in \mathbb{R}^{p \times p}\) are orthogonal matrices, and \(D \in \mathbb{R}^{n \times p}\) is a diagonal matrix with nonnegative singular values \(D_{11} \ge D_{22} \ge \dots \ge D_{mm} \ge 0\), where \(m = \min(n, p)\).</p>
</div>

For example, when $$n > p$$ (so $$m = p$$), $$D$$ takes the form:

$$
D = \begin{pmatrix}
D_{11} & 0 & \dots & 0 \\
0 & D_{22} & \dots & 0 \\
\vdots & & \ddots & \vdots \\
0 & \dots & 0 & D_{mm} \\
0 & \dots & \dots & 0
\end{pmatrix}.
$$

*(See the [Wikipedia article on SVD](https://en.wikipedia.org/wiki/Singular_value_decomposition) for visual geometric diagrams of this factorization.)*

From $$X = U D V^T$$ and $$U^T U = I$$, we immediately obtain the eigendecomposition of $$X^T X$$:

$$
X^T X = (U D V^T)^T (U D V^T) = V D^T D V^T = V \Lambda V^T.
$$

Here:
- $$\Lambda = D^T D$$ is a diagonal matrix containing the **eigenvalues** of $$X^T X$$—namely the squared singular values $$D_{ii}^2 \ge 0$$.
- The columns $$V_1, \dots, V_p$$ of $$V$$ are the corresponding **eigenvectors**, forming an orthonormal basis of $$\mathbb{R}^p$$.

### Inner Product and Projection onto a Line

<figure class="figure--sm">
<img src="/images/pca/projection_vecteurs.png" alt="Geometric diagram of the orthogonal projection of x onto vector u">
<figcaption>Figure 1: Orthogonal projection of a vector <em>x</em> onto the direction of <em>u</em>.</figcaption>
</figure>

Let $$p_u(x)$$ be the signed length of the orthogonal projection of $$x$$ onto the line spanned by $$u$$. From basic trigonometry,

$$
\cos(\alpha) = \frac{p_u(x)}{\Vert x\Vert_2} \implies \langle x, u \rangle = \Vert x\Vert_2 \Vert u\Vert_2 \cos(\alpha) = \Vert u\Vert_2 \, p_u(x).
$$

Whenever $$u$$ is a **unit vector** ($$\Vert u\Vert_2 = 1$$), the projection coordinate is simply the inner product:

$$
p_u(x) = \langle x, u \rangle = x^T u.
$$

<figure>
<img src="/images/pca/Projection_unit_Ryan.png" alt="Projections of 50 2D data points onto two different unit vectors v1 and v2">
<figcaption>Figure 2: Projections and 1D scores along two unit vectors <em>v</em><sub>1</sub> and <em>v</em><sub>2</sub>. From Ryan Tibshirani's CMU Data Mining lectures (<a href="/files/07-dim1.pdf">07-dim1.pdf</a>).</figcaption>
</figure>

### Orthogonal Projection onto a Plane and a $$k$$-Dimensional Subspace

Recall that for a plane $$P$$, the orthogonal projection $$\Pi_P(x)$$ is the unique point in $$P$$ closest to $$x$$:

$$
\Pi_P(x) = \operatorname*{arg\,min}_{y \in P} \Vert y - x\Vert_2^2.
$$

Let $$(v_1, v_2)$$ be an orthonormal basis of $$P$$. Every $$y \in P$$ can be written as $$y = \lambda_1 v_1 + \lambda_2 v_2$$, so

$$
\begin{aligned}
\Vert y - x\Vert_2^2 &= \Vert x\Vert_2^2 - 2\langle x, y \rangle + \Vert y\Vert_2^2 \\
&= \Vert x\Vert_2^2 - 2\lambda_1 \langle x, v_1 \rangle - 2\lambda_2 \langle x, v_2 \rangle + \lambda_1^2 + \lambda_2^2.
\end{aligned}
$$

Defining $$\phi(\lambda_1, \lambda_2) = -2\lambda_1 \langle x, v_1 \rangle - 2\lambda_2 \langle x, v_2 \rangle + \lambda_1^2 + \lambda_2^2$$, we compute:

- $$\dfrac{\partial \phi}{\partial \lambda_i} = -2\langle x, v_i \rangle + 2\lambda_i \quad (i = 1, 2)$$,
- $$\dfrac{\partial^2 \phi}{\partial \lambda_i^2} = 2 \quad (i = 1, 2), \qquad \dfrac{\partial^2 \phi}{\partial \lambda_1 \partial \lambda_2} = 0$$.

The Hessian $$\nabla^2 \phi = 2I \succ 0$$ is strictly positive definite, so $$\phi$$ is strictly convex and attains its unique global minimum where $$\nabla \phi = 0$$, giving $$\lambda_i = \langle x, v_i \rangle$$ and

$$
\Pi_P(x) = \langle x, v_1 \rangle v_1 + \langle x, v_2 \rangle v_2.
$$

This generalizes immediately to any $$k$$-dimensional subspace $$E_k$$ with orthonormal basis $$(v_1, \dots, v_k)$$:

$$
\Pi_{E_k}(x) = \sum_{l=1}^{k} \langle x, v_l \rangle v_l = \sum_{l=1}^{k} (x^T v_l) v_l.
$$

---

## PCA Intuition: Projecting onto 1D {#pca-in-one-dimension}

Because the data points are centered ($$\bar{x} = 0$$), the **total sample variance** is

$$
\frac{1}{n} \sum_{i=1}^{n} \Vert x_i - \bar{x}\Vert_2^2 = \frac{1}{n} \sum_{i=1}^{n} \Vert x_i\Vert_2^2 = \frac{1}{n} \sum_{j=1}^{p} \Vert X_j\Vert_2^2.
$$

The factor $$\frac{1}{n}$$ does not affect optimization, so maximizing total variance means finding a $$k$$-dimensional subspace whose projected points $$y_1, \dots, y_n \in \mathbb{R}^k$$ maximize $$\sum_{i=1}^{n} \Vert y_i\Vert_2^2$$.

To build intuition, consider compressing 2D data into a single 1D direction. Choosing a direction aligned with the data's spread preserves most of the variance, whereas choosing an orthogonal direction collapses the points together:

<div class="figure-row">
<figure>
<img src="/images/pca/PCA_datapoints.png" alt="Original centered 2D data points">
<figcaption>Figure 3a: Centered 2D data.</figcaption>
</figure>
<figure>
<img src="/images/pca/PCA_good_use.png" alt="Projection along the axis of maximum variance">
<figcaption>Figure 3b: High-variance projection (good).</figcaption>
</figure>
<figure>
<img src="/images/pca/PCA_bad_use.png" alt="Projection along the axis of minimum variance">
<figcaption>Figure 3c: Low-variance projection (poor).</figcaption>
</figure>
</div>

Restricting to unit vectors $$\Vert v\Vert_2 = 1$$, the vector of projected coordinates is

$$
X v = \begin{pmatrix} x_1^T v \\ x_2^T v \\ \vdots \\ x_n^T v \end{pmatrix}.
$$

Note that the projected points remain centered, since $$\sum_{i=1}^n x_i^T v = \big(\sum_{i=1}^n x_i^T\big) v = 0$$. Their total variance (up to $$1/n$$) is therefore $$\sum_{i=1}^{n} (x_i^T v)^2 = \Vert X v\Vert_2^2$$, and our optimization problem in $$\mathbb{R}^p$$ is:

$$
u = \operatorname*{arg\,max}_{v \in \mathbb{R}^p,\; \Vert v\Vert_2 = 1} \Vert X v\Vert_2^2.
$$

Using the SVD $$X = U D V^T$$, we write:

$$
\Vert X v\Vert_2^2 = v^T X^T X v = v^T V D^T D V^T v.
$$

Setting $$a := V^T v$$, orthogonality of $$V$$ guarantees $$\Vert a\Vert_2 = \Vert V^T v\Vert_2 = \Vert v\Vert_2 = 1$$, and therefore:

$$
\Vert X v\Vert_2^2 = a^T D^T D a = \sum_{i=1}^{m} a_i^2 D_{ii}^2 \le D_{11}^2 \sum_{i=1}^{m} a_i^2 = D_{11}^2.
$$

Equality is attained at $$a = (1, 0, \dots, 0)^T$$, which corresponds to

$$
u = V a = V_1,
$$

the **first eigenvector of $$X^T X$$** (associated with the largest eigenvalue $$D_{11}^2$$), achieving maximum variance $$\Vert X V_1\Vert_2^2 = \Vert D_{11} U_1\Vert_2^2 = D_{11}^2$$.

### Remark: PCA vs. Linear Regression

Although both methods fit a line through a cloud of points, **PCA and linear regression minimize different quantities**:

<figure class="figure--sm">
<img src="/images/pca/PCA_vs_LR.png" alt="Linear regression minimizes vertical residuals rather than orthogonal distances">
<figcaption>Figure 4: Linear regression minimizes vertical prediction errors (red segments), whereas PCA minimizes orthogonal projection distances (compare with Figure 3b).</figcaption>
</figure>

---

## General Formulation in $$k$$ Dimensions {#general-formulation}

Now suppose we project onto a $$k$$-dimensional subspace $$E_k$$ with orthonormal basis $$(v_1, \dots, v_k)$$. For each point $$x_i$$, its projection is $$\Pi_{E_k}(x_i) = \sum_{l=1}^{k} (x_i^T v_l) v_l$$, and by orthonormality:

$$
\sum_{i=1}^{n} \Vert \Pi_{E_k}(x_i)\Vert_2^2 = \sum_{i=1}^{n} \sum_{l=1}^{k} (x_i^T v_l)^2 = \sum_{l=1}^{k} \Vert X v_l\Vert_2^2.
$$

In the new basis, the matrix of projected coordinates is

$$
Y = \begin{pmatrix} y_1^T \\ y_2^T \\ \vdots \\ y_n^T \end{pmatrix}
= \begin{pmatrix} x_1^T v_1 & x_1^T v_2 & \dots & x_1^T v_k \\ \vdots & \vdots & \ddots & \vdots \\ x_n^T v_1 & x_n^T v_2 & \dots & x_n^T v_k \end{pmatrix}
= \begin{pmatrix} X v_1 & X v_2 & \dots & X v_k \end{pmatrix}.
$$

The $$k$$-dimensional PCA problem can therefore be stated compactly as:

$$
\operatorname*{arg\,max}_{v_1, \dots, v_k \in \mathbb{R}^p} \sum_{l=1}^{k} \Vert X v_l\Vert_2^2 \qquad \text{subject to} \quad v_i^T v_j = \delta_{i, j}.
$$

---

## Resolution, Choice of $$k$$, and Properties {#resolution-and-choice-of-k}

### Sequential Solution

Because the objective is a sum over orthonormal directions, we can solve it **direction by direction**:

1. Start with $$v^{(1)} = V_1$$, the first principal direction from Section 3.
2. For each $$j = 2, \dots, k$$, find $$v^{(j)}$$ maximizing $$\Vert X v\Vert_2$$ subject to $$\Vert v\Vert_2 = 1$$ and $$(v^{(l)})^T v = 0$$ for all $$l < j$$.

Using the same change of variables $$a = V^T v$$ (where orthogonality to $$V_1, \dots, V_{j-1}$$ forces $$a_1 = \dots = a_{j-1} = 0$$), the maximum at step $$j$$ is achieved by $$v^{(j)} = V_j$$.

Thus the optimal basis is $$(V_1, \dots, V_k)$$, the **top $$k$$ eigenvectors of $$X^T X$$** associated with $$D_{11}^2 \ge D_{22}^2 \ge \dots \ge D_{kk}^2 \ge 0$$. The resulting reduced data matrix is:

$$
Y = \begin{pmatrix} X V_1 & X V_2 & \dots & X V_k \end{pmatrix}
= \begin{pmatrix} D_{11} U_1 & D_{22} U_2 & \dots & D_{kk} U_k \end{pmatrix}.
$$

### Choosing the Number of Components $$k$$

The total variance retained by the top $$k$$ principal components is $$\sum_{l=1}^{k} \Vert D_{ll} U_l\Vert_2^2 = \sum_{l=1}^{k} D_{ll}^2$$, out of an initial total variance of $$\sum_{l=1}^{m} D_{ll}^2$$. A standard rule is to choose the smallest $$k$$ explaining at least a target fraction $$a$$ (e.g., $$a = 0.80, 0.90,$$ or $$0.95$$) of the total variance:

$$
k = \min \left\{ k' \;\middle\vert\; \frac{\sum_{l=1}^{k'} D_{ll}^2}{\sum_{l=1}^{m} D_{ll}^2} \ge a \right\}.
$$

### Key Properties of the Transformed Features

- **Centered:** the projected features retain mean zero.
- **Decorrelated:** for any $$i \neq j$$, the inner product between two distinct principal components vanishes:
  $$
  (X V_i)^T (X V_j) = V_i^T (X^T X) V_j = V_i^T (V \Lambda V^T) V_j = 0.
  $$
- **Trade-off in interpretability:** because each principal component is a linear combination of all original features, the transformed features are generally less directly interpretable.
- **Core takeaway:** PCA reduces dimensionality by preserving as much of the data's **spread (variance)** as possible.

<figure class="figure--md">
<img src="/images/pca/pca_algorithm_3d.jpg" alt="Visual illustration of PCA projecting a 3D point cloud onto its top two principal components in 2D">
<figcaption>Figure 5: Projecting a 3D cloud of observations onto the 2D plane spanned by PC<sub>1</sub> and PC<sub>2</sub>. Source: <a href="https://www.davidzeleny.net/anadat-r/doku.php/en:pca">David Zelený</a>.</figcaption>
</figure>

---

## Further Reading & Resources {#learning-resources}

### Downloadable Summaries
- [PCA: Intuitive Mathematical Explanation (English PDF)](/files/PCA_explanation_english.pdf)
- [Explication intuitive de l'ACP (French PDF)](/files/PCA_Explication_intuitive_francais.pdf)

### Online Discussions
- [Making sense of principal component analysis, eigenvectors & eigenvalues](https://stats.stackexchange.com/questions/2691/making-sense-of-principal-component-analysis-eigenvectors-eigenvalues) on Cross Validated (classic top answer introducing PCA with wine bottle characteristics).
- [Relationship between SVD and PCA — how to use SVD to perform PCA](https://stats.stackexchange.com/questions/134282/relationship-between-svd-and-pca-how-to-use-svd-to-perform-pca) on Cross Validated.

### Academic Notes
- Ryan Tibshirani's CMU Data Mining lectures: [Part I](/files/07-dim1.pdf), [Part II](/files/08-dim2.pdf), and [Part III](/files/09-dim3.pdf) ([full course](https://www.stat.cmu.edu/~ryantibs/datamining/lectures/)).
- MIT 18.650 (*Statistics for Applications*): [Chapter 9 lecture slides on PCA](https://ocw.mit.edu/courses/mathematics/18-650-statistics-for-applications-fall-2016/lecture-slides/MIT18_650F16_PCA.pdf).

### Videos & Concrete Examples
- [StatQuest: Principal Component Analysis (PCA), Step-by-Step](https://www.youtube.com/watch?v=FgakZw6K1QQ) on YouTube.
- [PCA for Data Science](https://pca4ds.github.io/) by Tomas Aluja-Banet, Alain Morineau, and Gaston Sanchez.
