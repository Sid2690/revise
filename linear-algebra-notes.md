# Linear algebra, from arrows to PCA

**A worked notebook for the MBZUAI PhD Machine Learning screening exam**  
[Start from zero](#1-vectors) · [Exam-day route](#exam-day-route) · [Practice](#practice) · [Formula card](#formula-card) · [Companion exam guide](mbzuai_screening_exam_guide.md)

**Prefer the full-length edition?** Read the [expanded reference](handbooks/linear-algebra-reference.md) for the original detailed notes, row-by-row examples, and ML extensions. The same material is available as the [Vector Atlas HTML reader](docs/index.html) (download to open offline).

A matrix can turn a square into a parallelogram, flatten it onto a line, or rotate it without changing its size. Those three pictures explain much of what follows: **determinant** measures the change in area, **rank** counts the directions that survive, and **singular values** tell you how much the matrix stretches in each principal direction.

You don't need to know any of those words yet. Start with two numbers and an arrow.

## Exam-day route

| Time to study | What to do | Your stopping test |
|:---|:---|:---|
| **15 minutes** | Read the worked examples in [rank](#3-systems-and-rank), [eigenvalues](#6-eigenvalues) and [PCA](#8-svd-and-pca). Then try questions 5, 9 and 13. | Can you explain why a covariance **eigenvector** and its **eigenvalue** answer different questions? |
| **45–60 minutes** | If rusty, start at §1. Otherwise work §§3–8 with a pen, then try the mixed questions without the formula card. | For each answer, can you give a second check: shape, substitution, orthogonality, trace or units? |
| **Learning from scratch** | Work §§1–4 in one sitting and §§5–8 in another. Unfold the checkpoints *after* writing a prediction. | Can you reproduce each worked example with one number changed? |

**Scope.** MBZUAI explicitly lists linear algebra under mathematics and dimensionality reduction under machine learning. The sequence and drills here are study recommendations, not official question frequencies or past exam questions. [Program syllabus](https://mbzuai.ac.ae/academics/phd-programs/phd-in-ai-machine-learning) · [University-recommended linear algebra course](https://www.coursera.org/learn/linear-algebra-machine-learning)

---

## 1. Vectors

An item costs ₹3 for material and ₹4 for labour. The pair $(3,4)$ remembers *which cost is which*. Draw it by walking three units right and four up. The arrow from the origin to your endpoint is a **vector**. Multiplying by 2 doubles both entries; adding a vector adds the corresponding entries. Coordinates only make sense relative to a choice of axes.

| Symbol | Read it as | Example |
|---|---|---|
| $x$ | A column vector unless stated otherwise | $x=(3,4)^T$ |
| $x^T$ | Transpose: turn the column into a row | $x^T=(3,4)$ |
| $x^Ty$ | Dot product: multiply corresponding entries, then add | $(3,4)\cdot(2,-1)=6-4=2$ |
| $\|x\|_2$ | Euclidean length | $\sqrt{3^2+4^2}=5$ |
| $x/\|x\|_2$ | Same direction, length one | $(3/5,4/5)^T$ |

**Why a dot product measures alignment.** For two nonzero vectors, $x^Ty=\|x\|_2\|y\|_2\cos\theta$. A positive result means an acute angle, zero means perpendicular, and a negative result means an obtuse angle. Scaling either vector changes the dot product, even if the angle stays the same. Divide by both lengths for **cosine similarity**.

**ML connection.** A linear model with weights $(2,-1)$ gives the observation $(3,4)$ a score of $2$. That's a dot product. The model weights and observation must describe the features in the same order.

<details><summary><strong>Checkpoint · Is the vector with the larger dot product always better aligned?</strong></summary>

No. With $x=(1,0)$, compare $u=(1,0)$ and $v=(2,2)$. Their dot products with $x$ are 1 and 2, but $u$ is perfectly aligned; $v$ makes a 45° angle. Also distinguish lengths: for $v$, the L1 norm is 4, L2 is $\sqrt8$, and the maximum absolute entry (L∞ norm) is 2.

</details>

## 2. Matrices as maps

For a matrix with **two rows and three columns**, think “three numbers in, two numbers out.” In general an $m\times n$ matrix maps an $n$-component input to an $m$-component output. An identity matrix $I$ leaves every input unchanged.

### One multiplication, two ways to see it

$$
A=\begin{pmatrix}2&1\\1&2\end{pmatrix},\qquad x=\begin{pmatrix}3\\1\end{pmatrix},\qquad Ax=\begin{pmatrix}7\\5\end{pmatrix}.
$$

- **Row view — compute outputs.** The first output is $2(3)+1(1)=7$; the second is $1(3)+2(1)=5$.
- **Column view — combine directions.** Take three copies of the first column and one of the second: $3(2,1)+(1,2)=(7,5)$. This view is the key to solving equations and understanding rank.

The columns also tell you where the unit axis arrows land: $A(1,0)^T=(2,1)^T$ and $A(0,1)^T=(1,2)^T$. Knowing those two images determines the image of every vector in the plane.

### Composition and the shape test

$ABx$ means apply $B$ **first**, then $A$. An $(m\times n)(n\times p)$ product has shape $m\times p$. Its $(i,j)$ entry is row $i$ of the left matrix dotted with column $j$ of the right one. Swapping the order can change the result or make the product impossible. Transposing reverses the order: $(AB)^T=B^TA^T$.

**Worked shape check.** Let $X$ contain 80 observations and 5 features, one observation per row. Then $X$ is $80\times5$, $w$ is $5\times1$, and $Xw$ makes 80 predictions. $X^TX$ is $5\times5$ (feature by feature); $XX^T$ is $80\times80$ (observation by observation). They are not interchangeable.

<details><summary><strong>Checkpoint · Why isn't a dot product the same as an outer product?</strong></summary>

For a column $x=(1,2)^T$, $x^Tx=5$ is a scalar. But $xx^T$ has rows $(1,2)$ and $(2,4)$: it is a $2\times2$ matrix. Shape alone rules out many wrong answers.

</details>

## 3. Systems and rank

Solving $Ax=b$ means asking: **which mixture of the columns of $A$ makes $b$?** First check whether such a mixture exists. Only then ask whether it is unique.

**Worked elimination.** Suppose $x+y=5$ and $x-y=1$. Subtract the second equation from the first: $2y=4$. So $y=2$ and $x=3$. Substituting into *both* equations verifies the solution. On a larger system we do the same arithmetic on a grid, carrying the right-hand side along. Swapping rows, scaling a row by a nonzero number, and adding a multiple of one row to another preserve the solution set.

### One family of equations explains all three outcomes

| Equations | What elimination says | Geometry |
|---|---|---|
| $x+y=5$, $x-y=1$ | Two leading unknowns (**pivots**); no free choice | Two lines cross once |
| $x+y=5$, $2x+2y=10$ | Subtract twice row 1: $0=0$. Pick $y=t$, then $x=5-t$ | Same line; infinitely many points |
| $x+y=5$, $2x+2y=11$ | Subtract twice row 1: $0=1$ | Parallel lines; no solution |

### The vocabulary behind the picture

- **Span:** all linear combinations of a collection of vectors. **Independent:** the only combination giving zero uses all-zero coefficients. A **basis** is an independent set spanning the space; its size is the dimension.
- **Column space:** the set of reachable outputs. Its dimension is **rank**, also the number of pivots after elimination. To find a column-space basis, locate pivot *indices* in the reduced matrix and take those columns of the **original** matrix.
- **Null space:** inputs the map sends to zero. Its dimension, **nullity**, counts the independent input directions the map loses. Rank + nullity = **number of columns**, not rows.

**Example.** For $B=\begin{pmatrix}1&2&0\\0&0&1\end{pmatrix}$, the middle column is twice the first. Columns 1 and 3 span the output plane, so rank is 2. The input has three coordinates: one direction must disappear. Indeed $B(-2,1,0)^T=0$. Every solution of $Bx=b$ can be shifted by any multiple of that vector without changing its output.

| For an $m\times n$ real matrix of rank $r$ | Ambient space | Dimension |
|---|---:|---:|
| Column space: reachable outputs | $\mathbb R^m$ | $r$ |
| Left null space: outputs perpendicular to every column | $\mathbb R^m$ | $m-r$ |
| Row space: span of the rows | $\mathbb R^n$ | $r$ |
| Null space: inputs perpendicular to every row | $\mathbb R^n$ | $n-r$ |

> **Decision rule:** If the augmented matrix $[A\mid b]$ has higher rank than $A$, there is no solution. If the ranks match, there is exactly one solution when $r=n$, infinitely many when $r<n$ (over the reals). Full column rank alone does **not** prove existence.

## 4. Determinants and inverses

Start with the unit square. Under a $2\times2$ matrix its edges become the two columns of the matrix. The **absolute determinant** is the new parallelogram's area. Its sign tells you whether orientation flipped. If the area is zero, two independent directions have collapsed into fewer than two. You cannot undo that collapse.

$$
A=\begin{pmatrix}a&b\\c&d\end{pmatrix},\qquad \det A=ad-bc,\qquad A^{-1}=\frac1{ad-bc}\begin{pmatrix}d&-b\\-c&a\end{pmatrix}\quad(ad-bc\ne0).
$$

**Return to §2.** The matrix with rows $(2,1)$ and $(1,2)$ has determinant $4-1=3$. Its inverse has rows $(2,-1)/3$ and $(-1,2)/3$. Apply it to $(7,5)$: you get $((14-5)/3,(-7+10)/3)=(3,1)$, our original input. If the columns had been parallel, there would be no two-sided inverse.

**Larger matrices.** For a triangular matrix, multiply the diagonal entries. Otherwise, eliminate to triangular form: adding a multiple of another row leaves the determinant unchanged; a swap flips the sign; multiplying a row by $c$ multiplies the determinant by $c$. To obtain an inverse by elimination, row-reduce $[A\mid I]$ to $[I\mid A^{-1}]$. If the left side cannot become the identity, stop: the matrix is singular.

<details><summary><strong>Worked 3 × 3 · A row operation beats cofactor expansion here</strong></summary>

Start with rows $(1,2,0)$, $(2,5,1)$, $(0,0,3)$. Subtract twice row 1 from row 2 to get $(0,1,1)$. The result is upper triangular and no swap or scaling was used, so the original determinant is $1\cdot1\cdot3=3$.

</details>

**Two shortcuts with conditions:** For square matrices of the same size, $\det(AB)=\det A\det B$. For $n\times n$ matrices, $\det(cA)=c^n\det A$, because **every** row is scaled. For invertible matrices, $(AB)^{-1}=B^{-1}A^{-1}$: undo the last operation first.

## 5. Projection and least squares

Suppose $b=(3,1)^T$ but your model can output only multiples of $a=(1,1)^T$. No multiple hits $b$ exactly. **Projection** chooses the point on the line closest to $b$. At that point the leftover error is perpendicular to the line; otherwise, you could move along it and get closer.

$$
\hat b=ta,\qquad a^T(b-ta)=0\quad\Longrightarrow\quad t=\frac{a^Tb}{a^Ta}.
$$

Here $t=4/2=2$, so the closest point is $(2,2)^T$. The residual $b-\hat b=(1,-1)^T$ has dot product zero with $(1,1)^T$. **The coefficient is 2; the projection is the vector $(2,2)^T$.**

### From one direction to linear regression

When a model can combine several columns of $X$, the best prediction is the projection of $y$ onto their **column space**. Least squares chooses $w$ minimizing $\|Xw-y\|_2^2$. Its residual must be perpendicular to *every* column:

$$
X^T(y-X\hat w)=0 \quad\Longleftrightarrow\quad X^TX\hat w=X^Ty.
$$

These are the **normal equations**. If the columns of $X$ are independent, $X^TX$ is invertible and the coefficient vector is unique. With dependent columns the best *prediction* is still unique, but different coefficients can give it. Numerically, prefer a least-squares solver (QR or SVD) to explicitly forming an inverse.

<details><summary><strong>Checkpoint · Why does a constant-only regression predict the mean?</strong></summary>

For observations $y=(2,4,9)^T$, set the single feature column to $a=(1,1,1)^T$. The coefficient is $a^Ty/a^Ta=15/3=5$. Residuals $(-3,-1,4)$ sum to zero: they are perpendicular to the constant column. The mean is a projection coefficient, not an arbitrary convention.

</details>

## 6. Eigenvalues

Most arrows change direction when you apply a matrix. An **eigenvector** is a nonzero arrow that stays on its original **line**: it may stretch, shrink, reverse, or collapse to zero. The **eigenvalue** is the signed factor. The defining check is $Av=\lambda v$, not “$v$ has length one.”

**We already know an example.** For $A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$, the arrow $(1,1)^T$ becomes $(3,3)^T$: eigenvalue 3. The arrow $(1,-1)^T$ stays $(1,-1)^T$: eigenvalue 1. What about $(3,1)^T$? It became $(7,5)^T$, which is not a multiple, so it is **not** an eigenvector.

### How to find them without guessing

1. Rearrange $Av=\lambda v$ as $(A-\lambda I)v=0$. A nonzero solution requires $A-\lambda I$ to be singular.
2. Solve its characteristic equation. For **2 × 2** matrices this is $\lambda^2-\operatorname{tr}(A)\lambda+\det A=0$. Trace means the sum of the diagonal entries. Here $\lambda^2-4\lambda+3=(\lambda-1)(\lambda-3)$.
3. For each root solve the smaller system. At $\lambda=3$, the first row of $A-3I$ gives $-x+y=0$: take $(1,1)^T$. Eigenvectors can be rescaled by any nonzero number.
4. Check: eigenvalues add to the trace (4) and multiply to the determinant (3), counting multiplicity.

**Diagonalization** is switching to axes on which the transformation acts by scaling alone. Put independent eigenvectors in the columns of $P$ and matching eigenvalues on the diagonal of $D$. Then $AP=PD$, so $A=PDP^{-1}$ and $A^k=PD^kP^{-1}$. For our $A$, $(3,1)=2(1,1)+(1,-1)$. Therefore $A^2(3,1)=2\cdot9(1,1)+(1,-1)=(19,17)$. No matrix squaring required.

<details><summary><strong>Counterexample · A repeated eigenvalue does not settle diagonalizability</strong></summary>

The identity has repeated eigenvalue 1 and two independent eigenvectors in the plane. By contrast, the matrix with rows $(1,1)$ and $(0,1)$ has the same eigenvalues, but $(A-I)v=0$ forces the second coordinate to vanish. Only one independent eigendirection survives. The test is **enough independent eigenvectors**, not merely the list of roots.

</details>

## 7. Special matrices

| If the question says… | Translate it into… | Useful consequence or trap |
|---|---|---|
| **Real symmetric** | $A=A^T$ | Real eigenvalues and an orthonormal eigenbasis. Symmetry alone does **not** imply positive eigenvalues. |
| **Hermitian** | $A=A^*$, where the star transposes **and** complex-conjugates | Complex analogue of real symmetry; eigenvalues are real. |
| **Orthogonal** (square, real) | $Q^TQ=I$ | Preserves lengths and angles; $Q^{-1}=Q^T$; determinant may be **+1 or −1**. |
| **Idempotent** | $P^2=P$ | Applying it twice adds nothing. Eigenvalues are 0 or 1; rank = trace. An **orthogonal** projector is also symmetric. |
| **Nilpotent** | $N^k=0$ for some positive integer $k$ | Every eigenvalue is zero. A nonzero nilpotent matrix cannot be diagonalizable. Its **rank need not be zero**. |
| **Positive (semi)definite** (real symmetric) | $x^TAx>0$ (or $\ge0$) for every nonzero $x$ | All eigenvalues are positive (or nonnegative). **Not** a statement about signs of individual entries. |

**Why $X^TX$ matters.** For any real $X$, $v^TX^TXv=\|Xv\|_2^2\ge0$, so $X^TX$ is always positive semidefinite. It is positive **definite** precisely when no nonzero $v$ is sent to zero: full column rank. This one line explains the invertibility condition in least squares and why covariance eigenvalues cannot be negative.

## 8. SVD and PCA

Eigendecomposition uses the same space for inputs and outputs. But a data matrix with 80 rows and 5 columns does not even map between spaces of the same dimension. **Singular value decomposition (SVD)** still gives a direction-by-direction picture.

$$
X=U\Sigma V^T,\qquad Xv_i=\sigma_i u_i.
$$

Read right to left: express the input in the orthonormal **right** directions $v_i$; stretch each by a nonnegative singular value $\sigma_i$; express the output along the **left** directions $u_i$. For full SVD of an $m\times n$ matrix, the shapes are $(m\times m)(m\times n)(n\times n)$. Rank is the number of **positive** singular values. Their squares are the nonzero eigenvalues of both $X^TX$ and $XX^T$, counting multiplicities; those two matrices can have different numbers of zero eigenvalues.

**Small example.** If $X$ has rows $(3,0)$ and $(4,0)$, it sends $(1,0)$ to $(3,4)$, a vector of length 5, and kills $(0,1)$. Thus its singular values are 5 and 0. Its eigenvalues, however, are 3 and 0 (triangular matrix). **Singular values are not generally absolute eigenvalues.**

### A whole PCA calculation, from three observations to one feature

Imagine two measurements of each of three items. The cloud lies along a diagonal line. Can one number locate each item along that line?

| Item | Raw features | Subtract the feature means $(4,2)$ | Score on $v=(1,1)^T/\sqrt2$ |
|---|---|---|---:|
| A | $(3,1)$ | $(-1,-1)$ | $-\sqrt2$ |
| B | $(4,2)$ | $(0,0)$ | $0$ |
| C | $(5,3)$ | $(1,1)$ | $\sqrt2$ |

1. Stack the centered rows into $X_c$. For $n=3$ observations the **sample covariance** is $C=X_c^TX_c/(n-1)=\begin{pmatrix}1&1\\1&1\end{pmatrix}$.
2. $C(1,1)^T=2(1,1)^T$; $C(1,-1)^T=0$. The **first principal axis** is the unit vector $v$ above. The corresponding eigenvalue, 2, is variance **along** that axis.
3. A **score** is a coordinate: multiply a centered row by $v$. The last column gives the one-dimensional representation. You could reverse the sign of $v$ and every score would reverse, without changing the fitted line.
4. Retained variance is $2/(2+0)=100\%$. Reconstruct item C: mean + score × direction $=(4,2)+\sqrt2(1,1)/\sqrt2=(5,3)$. With off-line noise the second eigenvalue would be positive and one-axis reconstruction would generally lose information.

**SVD shortcut.** For centered data, the columns of $V$ are the principal axes and $\lambda_i=\sigma_i^2/(n-1)$ for sample covariance. Keep the top $k$ singular directions for the best rank-*at-most*-*k* approximation in squared reconstruction error. If the question gives **singular values**, square them *before* computing variance fractions. Standardizing features as well as centering them can change the axes: choose based on whether different feature scales should matter.

<details><summary><strong>Checkpoint · Singular values 4 and 2: does the first axis explain two thirds?</strong></summary>

No. For centered data the first axis explains $4^2/(4^2+2^2)=16/20=80\%$. If 4 and 2 had instead been the **covariance eigenvalues**, the answer would have been $4/(4+2)=2/3$. Read the noun before doing the arithmetic.

</details>

---

## Practice

Original questions, ordered by the kind of reasoning required. Try them on paper before opening the keys. A correct guess doesn't count as mastery: give a check in one line.

### Round A · Read the objects

1. For $u=(-3,4)^T$, give its L1 norm, L2 norm and unit vector.
2. $A$ is $3\times2$, $B$ is $2\times4$. Which of $AB$, $BA$, $A^TB^T$ exist? Give their shapes.
3. For $x=(1,2)^T$, $y=(2,-1)^T$, compute $x^Ty$. What is the rank of $xy^T$?
4. A $3\times3$ matrix has determinant $-2$. What is the determinant after multiplying the **whole matrix** by 3? What if only one row is tripled?

<details><summary><strong>Round A · Worked answers</strong></summary>

1. $7$, $5$, and $(-3/5,4/5)^T$. Dividing by 7 would normalize the L1 length, not the Euclidean length.
2. Only $AB$ exists: $3\times4$. For $BA$ the inner dimensions are 4 and 3; for $A^TB^T$ they are 3 and 4. It is $B^TA^T$ that equals $(AB)^T$.
3. $2-2=0$. The outer product still has rank **one**: all its columns are multiples of nonzero $x$, and at least one is nonzero.
4. $3^3(-2)=-54$ versus $3(-2)=-6$. Count the number of scaled rows.

</details>

### Round B · Choose the right test

5. A $4\times6$ real matrix has rank 4. For every $b\in\mathbb R^4$, does $Ax=b$ have zero, one or infinitely many solutions? How many free parameters?
6. A $5\times3$ matrix has rank 3. A student concludes that every $b\in\mathbb R^5$ has a unique preimage. Which half of that claim fails?
7. Project $(4,2)^T$ onto the line spanned by $(1,1)^T$. Check the residual.
8. A symmetric matrix has eigenvalues $-2,-3$. Its determinant is positive. Is it positive definite?
9. Find the eigenvalues of the matrix with rows $(4,1)$ and $(2,3)$. Verify an eigenvector for the larger eigenvalue.
10. If a nonzero $2\times2$ matrix $N$ satisfies $N^2=0$, can its rank be 2? Can its rank be 1? Give an example.

<details><summary><strong>Round B · Worked answers</strong></summary>

5. **Infinitely many; two free parameters.** Four independent output directions span all of $\mathbb R^4$, so existence is guaranteed. Nullity is $6-4=2$.
6. **Existence for every target** fails. The column space has dimension 3 inside a 5-dimensional space. If $b$ lies in it, the solution is unique because nullity is zero.
7. Coefficient $6/2=3$; projection $(3,3)^T$; residual $(1,-1)^T$ is perpendicular to $(1,1)^T$.
8. **No.** Both eigenvalues are negative, so this matrix is negative definite. The product of two negatives tells you nothing about positivity of the individual factors.
9. Trace 7, determinant 10, roots of $t^2-7t+10$ are **5 and 2**. The matrix sends $(1,1)^T$ to $(5,5)^T$.
10. Rank 2 is impossible: an invertible matrix cannot square to zero. Rank 1 is possible: the matrix with rows $(0,1)$ and $(0,0)$ sends $(x,y)$ to $(y,0)$, and applying it again gives zero.

</details>

### Round C · Connect it to machine learning

11. Two columns of a regression design matrix are identical. Can the fitted predictions be unique even if the coefficients are not? Explain using column and null spaces.
12. A centered data matrix has 50 rows and 4 columns, rank 3. How many positive covariance eigenvalues are there? If the largest singular value is 14, what is the largest **sample covariance** eigenvalue?
13. A covariance matrix has eigenvalues $9,4,2,1$. What is the smallest number of components retaining **at least 80%** of variance?
14. A student centers validation data using the validation-set mean before applying a PCA model fitted on training data. What should change, and why?
15. An orthogonal projector $P$ onto a plane in $\mathbb R^3$ is applied five times. What are $P^5$, its rank, trace and determinant?
16. For $L(w)=\frac12\|Xw-y\|_2^2$, why can no direction of the Hessian have negative curvature? When is the minimizer unique?

<details><summary><strong>Round C · Worked answers</strong></summary>

11. **Yes.** The projection onto the column space is unique. Adding any null-space vector to a minimizing coefficient vector gives the same prediction. In particular, increasing one duplicate column's coefficient and decreasing the other's by the same amount changes nothing.
12. **Three** positive eigenvalues. The largest is $14^2/(50-1)=196/49=4$. Use the number of observations for the covariance denominator, not the number of features.
13. **Two.** One keeps $9/16=56.25\%$; two keep $13/16=81.25\%$. Don't round before comparing with the threshold.
14. Subtract the **training** mean and use the training axes. A new observation's score must be measured from the same origin as the training scores. Otherwise its representation depends on which other observations happen to share its validation batch.
15. $P^5=P$ because $P^2=P$. The plane contributes two eigenvalues 1 and its perpendicular direction contributes one 0. Rank 2, trace 2, determinant 0.
16. The gradient is $X^T(Xw-y)$ and Hessian is $X^TX$. Its quadratic form is a squared length, so curvature cannot be negative. Full column rank makes it positive definite and the minimizer unique; otherwise there is a flat null-space direction.

</details>

## Formula card

| When you see… | Write this first | Check before using it |
|---|---|---|
| Two vectors | $x^Ty$ for alignment; $\sqrt{x^Tx}$ for length | A dot product is a number; an outer product is a matrix. |
| $Ax=b$ | Compare rank of $A$ and $[A\mid b]$ | Check existence **before** uniqueness. |
| Rank or nullity | $r+\dim\ker A=n$ | $n$ is the input dimension. Also $\operatorname{rank}(AB)\le\min(\operatorname{rank}A,\operatorname{rank}B)$. |
| A square matrix | $\det A=\prod_i\lambda_i$, $\operatorname{tr}A=\sum_i\lambda_i$ | Count algebraic multiplicities; for triangular matrices read the diagonal. |
| A projection onto $a$ | $a(a^Tb)/(a^Ta)$ | $a\ne0$; the residual must be perpendicular to $a$. |
| Least squares | $X^TX\hat w=X^Ty$ | Do not assume the inverse exists. |
| A $2\times2$ eigenproblem | $t^2-\operatorname{tr}(A)t+\det A=0$ | Verify a proposed vector by multiplication. |
| SVD or PCA | $X_c=U\Sigma V^T$; variance fractions use $\sigma_i^2$ | Center features. Covariance eigenvalues already represent variance: don't square them again. |

**Ready to move on?** Explain, without the table, why these are different claims: “the model can fit every target,” “the coefficients are unique,” and “the best prediction is unique.” If your explanation names **column space, null space, and projection**, you're connecting the ideas rather than memorizing them.
