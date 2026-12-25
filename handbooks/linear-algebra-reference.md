# Linear Algebra Notes — Beginner to MBZUAI PhD ML Screening Exam Level

**Scope:** Detailed companion to the [guided notebook](../linear-algebra-notes.md). Linear algebra and dimensionality reduction are on the program syllabus; the examples, study priorities and suggested practice timings are not official exam specifications. Use sections 0–12 for foundations, 13–16 for review and 17–21 for ML extensions.

---

## 0. Notation and shapes (read this first)

- A **scalar** is one number: `2`, `-3.5`, `λ`.
- A **vector** is an ordered list, written as a column unless stated:
  `u = (1, 2, 3)` means the column with entries 1, 2, 3. It lives in ℝ³ ("3 dimensions").
- A **matrix** `A` is a rectangular grid. "A is 2×3" means **2 rows, 3 columns**:
  ```
  A = [[1, 2, 3],
       [4, 5, 6]]
  ```
- `Aᵀ` is the **transpose**: rows become columns. `Aᵀ` of the matrix above is 3×2.
- `I` is the identity matrix (1s on the diagonal, 0s elsewhere); `AI = IA = A`.
- `0` (or O) is the zero matrix/vector of the right shape.
- A **square** matrix has equal rows and columns (n×n). Only square matrices have
  determinants, eigenvalues and inverses.
- `Ax` = matrix `A` times column vector `x`: each entry of the result is
  (row of A)·(column x). This is the single most-used operation in ML.

---

## 1. Vectors: arithmetic, dot product, length, angle

### 1.1 Addition and scaling

Add/scale entry-by-entry. Same length required for addition.

**Example.** `u = (1, 2, 3)`, `v = (4, 5, 6)`. Compute `2u − 3v`.
```
2u   = (2, 4, 6)
3v   = (12, 15, 18)
2u−3v = (2−12, 4−15, 6−18) = (−10, −11, −12)
```

### 1.2 Dot product

`u·v = u₁v₁ + u₂v₂ + … + uₙvₙ`. It is a **scalar**. It measures alignment:
positive = same direction-ish, zero = perpendicular (orthogonal), negative = opposite-ish.

**Example.** `u = (1, 2, 3)`, `v = (4, 5, 6)`:
```
u·v = 1·4 + 2·5 + 3·6 = 4 + 10 + 18 = 32
```

**Example (orthogonality test — a favourite MCQ).** Is `(1, 2)` ⊥ `(2, −1)`?
```
(1)(2) + (2)(−1) = 2 − 2 = 0   →   yes, perpendicular.
```

### 1.3 Length (norms)

- **L2 norm** (Euclidean length): `‖u‖₂ = √(u·u) = √(u₁²+…+uₙ²)`.
- **L1 norm**: `‖u‖₁ = |u₁|+…+|uₙ|`.  **L∞ norm**: largest `|uᵢ|`.

**Example.** `w = (−3, 4)`:
```
‖w‖₂ = √(9+16) = 5        (the 3-4-5 triangle)
‖w‖₁ = 3 + 4 = 7
‖w‖∞ = max(3, 4) = 4
```
ML link: Lasso penalizes the L1 norm; ridge penalizes the **squared** L2 norm (see §19).

### 1.4 Angle between vectors

```
cos θ = (u·v) / (‖u‖ ‖v‖)
```

**Example.** Angle between `(1,0)` and `(1,1)`:
```
u·v = 1,  ‖u‖ = 1,  ‖v‖ = √2   →   cos θ = 1/√2   →   θ = 45°
```

### 1.5 Unit vectors

Divide a vector by its length to make its length 1: `û = u/‖u‖`.
Example: `(−3,4)/5 = (−0.6, 0.8)`. Check: `0.6²+0.8² = 0.36+0.64 = 1`. ✓

**Exam traps in §1:** dot product of perpendicular vectors is 0 (not 1);
‖u‖² = u·u (not u·v); L1/L2/L∞ are different numbers for the same vector.

---

## 2. Matrices: multiplication, transpose, powers

### 2.1 Matrix × matrix

`(AB)ᵢⱼ = (row i of A)·(column j of B)`. **Inner dimensions must match**:
A is m×n, B is n×p → AB is m×p. If they don't match, the product does not exist.

**Example.** `A = [[1,2],[3,4]]`, `B = [[5,6],[7,8]]`:
```
AB = [[1·5+2·7, 1·6+2·8], [3·5+4·7, 3·6+4·8]] = [[19, 22], [43, 50]]
```

### 2.2 Multiplication is NOT commutative

**Example (same A, B as above):**
```
BA = [[5·1+6·3, 5·2+6·4], [7·1+8·3, 7·2+8·4]] = [[23, 34], [31, 44]]  ≠  AB
```
So never swap `AB` → `BA`, and remember the inverse-order rule in §5.3.

### 2.3 Matrix × vector

**Example.** `A = [[1,0,2],[−1,3,1]]` (2×3), `x = (1,2,3)`:
```
Ax = [ 1·1 + 0·2 + 2·3 ]   = [7]
     [ −1·1 + 3·2 + 1·3 ]    [8]
```
Reading: Ax is a weighted combination of A's **columns**:
`Ax = 1·(col1) + 2·(col2) + 3·(col3)`. This sentence is the key to §6.

### 2.4 Transpose rules

`(AB)ᵀ = BᵀAᵀ` (order flips!), `(Aᵀ)ᵀ = A`, `(cA)ᵀ = cAᵀ`.

**Example.** `A=[[1,2],[3,4]]`, `B=[[5,6],[7,8]]`:
`AB=[[19,22],[43,50]]`, `(AB)ᵀ=[[19,43],[22,50]]`.
`BᵀAᵀ = [[5,7],[6,8]]·[[1,3],[2,4]] = [[5+14, 15+28],[6+16, 18+32]] = [[19,43],[22,50]]` ✓

### 2.5 Powers and special products

`A² = AA` (square matrices only). `AᵀA` is always symmetric, and is a key ML object
(least squares, SVD): for `A=[[1,2],[3,4]]`,
```
AᵀA = [[1,3],[2,4]]·[[1,2],[3,4]] = [[1+9, 2+12],[2+12, 4+16]] = [[10,14],[14,20]]
```

---

## 3. Systems of equations Ax = b: elimination and types of solution

### 3.1 Gaussian elimination (row operations)

Allowed moves (they don't change the solution set):
1. swap two rows, 2. multiply a row by a non-zero scalar, 3. add a multiple of one row to another.

Always work on the **augmented matrix** `[A | b]`.

**Example (2 equations).** `x + y = 5`, `x − y = 1`.
```
[1  1 | 5]        subtract row2 from row1:  [0  2 | 4]
[1 −1 | 1]   →                                      [1 −1 | 1]
```
From row 1: `2y = 4 → y = 2`. Back-substitute: `x = 1 + y = 3`. **Solution (3, 2).** ✓ (3+2=5, 3−2=1)

**Example (3 equations).**
```
x + y + z = 6
x − y + z = 2
x + y − z = 0
```
Augmented:
```
[1  1  1 | 6]
[1 −1  1 | 2]
[1  1 −1 | 0]
```
Row2 ← Row2 − Row1: `[0 −2 0 | −4]`. Row3 ← Row3 − Row1: `[0 0 −2 | −6]`.
This is already triangular. From row 3: `−2z = −6 → z = 3`.
Row 2: `−2y = −4 → y = 2`. Row 1: `x = 6 − y − z = 6 − 2 − 3 = 1`.
**Solution (1, 2, 3).** Check eq2: 1−2+3 = 2 ✓; eq3: 1+2−3 = 0 ✓.
The reduced row echelon form (RREF) of this system is
`[[1,0,0,1],[0,1,0,2],[0,0,1,3]]` — one pivot per column, identity on the left.

### 3.2 The three possible outcomes

For `Ax = b` with square A:
- **det A ≠ 0 (§4): exactly one solution** (unique).
- **Inconsistent: no solution.** Elimination produces a row `[0 0 | non-zero]`.

  **Example.** `x + y = 1`, `2x + 2y = 3`. Row2 ← Row2 − 2·Row1 gives `[0 0 | 1]` → `0 = 1`, impossible → **no solution**.
- **Dependent: infinitely many solutions** (free variables remain).

  **Example.** `x + y = 1`, `2x + 2y = 2` → second row becomes `[0 0 | 0]` → free variable:
  set `y = t`, then `x = 1 − t` for any t. **Solution set: (1−t, t).**

Rule of thumb: `#pivots = rank (§6)`. Solutions exist ⇔ every row of zeros in A has 0 in b;
once consistent, unique ⇔ rank = number of unknowns; otherwise free variables = unknowns − rank.

---

## 4. Determinant

The determinant is a single number for a square matrix. Intuition: it is the
**signed volume scaling factor** of the linear map, counts whether the map flips
orientation, and tells you whether A is invertible (§5).

### 4.1 2×2 formula

```
det [[a, b], [c, d]] = ad − bc
```

**Example.** `det [[3,8],[4,6]] = 3·6 − 8·4 = 18 − 32 = −14.`
**Example.** `det [[1,2],[2,4]] = 4 − 4 = 0` → singular; rows are multiples of each other.

### 4.2 3×3 by cofactor expansion along the first row

```
|a b c|        a·det[[e,f],[h,i]] − b·det[[d,f],[g,i]] + c·det[[d,e],[g,h]]
|d e f|   =
|g h i|
```
(signs +, −, + along the first row — expand along any row/column, alternating signs.)

**Example.** `A = [[1,2,3],[0,4,5],[1,0,6]]`:
```
det A = 1·det[[4,5],[0,6]] − 2·det[[0,5],[1,6]] + 3·det[[0,4],[1,0]]
      = 1·(24 − 0) − 2·(0 − 5) + 3·(0 − 4)
      = 24 + 10 − 12 = 22
```
Sanity check by row operation (swap rows flips sign, add-multiple doesn't change det):
R3 ← R3 − R1 gives `[[1,2,3],[0,4,5],[0,−2,3]]`; expand first column:
`1·det[[4,5],[−2,3]] = 12 + 10 = 22` ✓ (same answer, faster).

### 4.3 Shortcuts and properties

- **Triangular** (all entries on one side of the diagonal are 0): det = product of diagonal.
  **Example.** `[[2,0,0],[5,3,0],[1,4,6]]` → `2·3·6 = 36`.
- `det(cA) = cⁿ det(A)` for n×n A. **Example.** `det(2A)` for 2×2 A is `4·det A`, **not** `2·det A`.
- `det(AB) = det(A)·det(B)`; `det(Aᵀ) = det(A)`; `det(A⁻¹) = 1/det(A)`.
- Adding a multiple of one row to another: **det unchanged**. Swapping two rows: **sign flips**.
- A repeated/proportional pair of rows or columns → det = 0.
- **det A = 0 ⇔ A is singular ⇔ no inverse ⇔ columns are linearly dependent.**
- det = product of eigenvalues (counted with algebraic multiplicity) — see §8.4.

**Exam trap:** `det [[a,b],[c,d]]` is `ad − bc`, **minus**. Check that sign before multiplying.

---

## 5. Inverse matrix

`A⁻¹` is the matrix with `A⁻¹A = AA⁻¹ = I`. It exists **iff det A ≠ 0** (square A).

### 5.1 The 2×2 formula (memorise)

```
[[a,b],[c,d]]⁻¹ = 1/(ad−bc) · [[ d, −b], [−c, a ]]
```
(flip the diagonal, negate the off-diagonal, divide by the determinant).

**Example.** `A = [[4,7],[2,6]]`. det = 24−14 = 10.
```
A⁻¹ = (1/10)·[[6,−7],[−2,4]] = [[0.6, −0.7], [−0.2, 0.4]]
```
**Use it to solve** `Ax = b` with `b = (1,2)`:
```
x = A⁻¹b = (0.6·1 − 0.7·2, −0.2·1 + 0.4·2) = (0.6−1.4, −0.2+0.8) = (−0.8, 0.6)
```
Check: `4·(−0.8) + 7·(0.6) = −3.2 + 4.2 = 1` ✓; `2·(−0.8) + 6·(0.6) = −1.6 + 3.6 = 2` ✓.

### 5.2 Inverse by Gauss–Jordan (any size)

Augment A with I and row-reduce until the left side is I; the right side becomes A⁻¹.

**Example.** `A = [[1,1,0],[0,1,1],[1,0,1]]` (det = 2, computed by expansion: `1·1 − 1·(0−1) + 0 = 2`).
```
[1 1 0 | 1 0 0]
[0 1 1 | 0 1 0]
[1 0 1 | 0 0 1]
```
R3 ← R3 − R1 → `[0 −1 1 | −1 0 1]`; R1 ← R1 − R2 → `[1 0 −1 | 1 −1 0]`;
R3 ← R3 + R2 → `[0 0 2 | −1 1 1]`; R3 ← R3/2 → `[0 0 1 | −0.5 0.5 0.5]`;
R2 ← R2 − R3 → `[0 1 0 | 0.5 0.5 −0.5]`; R1 ← R1 + R3 → `[1 0 0 | 0.5 −0.5 0.5]`.

```
A⁻¹ = [[ 0.5, −0.5,  0.5],
       [ 0.5,  0.5, −0.5],
       [−0.5,  0.5,  0.5]]
```
Verify one entry: row1 of A · column1 of A⁻¹ = 1·0.5 + 1·0.5 + 0·(−0.5) = 1 ✓;
row1 · column2 = −0.5 + 0.5 + 0 = 0 ✓.

### 5.3 Inverse rules (order traps!)

- `(AB)⁻¹ = B⁻¹A⁻¹` — **order reverses** ("socks then shoes" rule).
- `(Aᵀ)⁻¹ = (A⁻¹)ᵀ`; `(A⁻¹)⁻¹ = A`; `(cA)⁻¹ = (1/c)A⁻¹`.
- If `Ax = b` then `x = A⁻¹b` — the inverse goes on the **left** of b.

---

## 6. Vector spaces: span, independence, basis, the four subspaces, rank

### 6.1 Span and linear combinations

The **span** of vectors is every vector you can build as `c₁v₁ + c₂v₂ + …`.

**Example.** Span of `(1,2)` and `(2,4)`: any combination is `(c₁+2c₂, 2c₁+4c₂) = s·(1,2)`,
so the span is just the **line** through (1,2) — the second vector adds nothing new.
Span of `(1,0)` and `(0,1)` is the whole plane ℝ².

### 6.2 Linear independence

Vectors are **independent** if the only combination giving 0 is all coefficients 0.
Equivalently: no vector in the set is a combination of the others.

**Example.** `(1,0)`, `(0,1)`: `a(1,0)+b(0,1) = (a,b) = 0` forces a=b=0 → **independent** (they form a basis of ℝ²).
**Example.** `(1,2)`, `(2,4)`: `2·(1,2) − 1·(2,4) = 0` with non-zero coefficients → **dependent.**
Quick test for two 2D vectors: independent ⇔ determinant of the matrix they form ≠ 0
(here `det[[1,2],[2,4]] = 0` → dependent ✓).

A **basis** = independent set that spans the whole space. **Dimension** = number of basis vectors.

### 6.3 The four subspaces of a matrix A (m×n)

| Subspace | Definition | Lives in |
|---|---|---|
| Column space | all `Ax` (combinations of A's columns) | ℝᵐ |
| Row space | span of A's rows | ℝⁿ |
| Null space N(A) | all x with `Ax = 0` | ℝⁿ |
| Left null space N(Aᵀ) | all y with `Aᵀy = 0` | ℝᵐ |

**Example (one matrix, all four).** `A = [[1,2],[2,4]]`:
- Columns: `(1,2)` and `(2,4)` → column space = span{(1,2)} = line `{(s, 2s)}`.
- Rows: `(1,2)` and `(2,4)` → row space = same line.
- Null space: `Ax = (x+2y, 2x+4y) = 0` ⇔ `x + 2y = 0` ⇔ `x = −2y`.
  With `y = t`: null space = `{ (−2t, t) }`.
- Left null space: same condition on y → `{ (−2s, s) }`.

### 6.4 Rank and nullity

- **Rank** = dimension of the column space = number of pivots in RREF = number of non-zero rows in echelon form.
- **Nullity** = dimension of the null space.
- **Rank–Nullity Theorem:** `rank(A) + nullity(A) = number of columns of A`.

**Example.** For `A` above: rank = 1 (one pivot), nullity = 1, and 1+1 = 2 columns ✓.
If A is 5×7 with rank 4, then nullity = 7 − 4 = **3** (seven unknowns, four pivots, three free).

### 6.5 Consistency and uniqueness

- `Ax = b` has a solution **iff b is in the column space** of A.
- For a consistent system the solution is **unique iff rank(A) = number of columns** (nullity 0).
- Homogeneous system `Ax = 0` always has the trivial solution x=0; it has **non-trivial**
  solutions iff columns are dependent iff det=0 (square) iff nullity ≥ 1.

---

## 7. Orthogonality, projection, and least squares

### 7.1 Orthogonal vectors and matrices

Vectors are orthogonal ⇔ dot product 0 (§1.2).
A square matrix Q is **orthogonal** if `QᵀQ = I` — its columns are orthonormal
(unit length, mutually perpendicular). Orthogonal maps preserve lengths and angles.

**Example.** `Q = [[0.6, −0.8],[0.8, 0.6]]` (rotation by ≈53°):
columns `(0.6,0.8)`, `(−0.8,0.6)`: lengths `√(0.36+0.64)=1` ✓; dot `−0.48+0.48=0` ✓; so `QᵀQ=I`.
Also `det Q = 0.36 + 0.64 = 1` (a rotation, no flip/reflection).

### 7.2 Projection of one vector onto another

```
proj_v(u) = ((u·v)/(v·v)) · v
```
"The component of u along v." The difference `u − proj_v(u)` is perpendicular to v.

**Example.** `u = (3,4)`, `v = (1,1)`:
```
u·v = 7,  v·v = 2   →   proj = (7/2)(1,1) = (3.5, 3.5)
residual = u − proj = (−0.5, 0.5);  check ⊥: (−0.5)(1)+(0.5)(1) = 0 ✓
```

### 7.3 Projection onto a line/column, and the projection matrix

Projecting b onto the column space of A gives the **least-squares approximation**:
the point in col(A) closest to b. For a single column direction v, the projection
matrix is `P = vvᵀ/(vᵀv)`.

**Example.** Project `b = (3,1)` onto direction `v = (1,1)`:
```
P = (1/2)[[1,1],[1,1]];   Pb = (1/2)(3+1, 3+1) = (2,2)
```
Properties of any projection matrix P:
`P² = P` (projecting twice changes nothing — check: `P² = (1/4)[[2,2],[2,2]] = P` ✓ here),
and **rank(P) = trace(P)** (here trace = 1 = rank ✓).

### 7.4 Least squares and the normal equations (ML core)

To fit `Ax ≈ b` (over-determined, no exact solution), minimise `‖Ax − b‖²`.
Solution: solve the **normal equations**
```
AᵀA x = Aᵀb        (and x = (AᵀA)⁻¹Aᵀb when AᵀA is invertible)
```
Geometrically: `Ax` is the projection of b onto col(A), so the residual `b − Ax`
is perpendicular to every column of A — which is exactly what `Aᵀ(b − Ax) = 0` says.

**Example (straight-line fit, the ML use-case).** Fit `y ≈ a + bx` to points
(0,1), (1,2), (2,4). Design matrix and target:
```
X = [[1,0],[1,1],[1,2]],   y = (1,2,4)
XᵀX = [[3,3],[3,5]],       Xᵀy = (1+2+4, 0+2+8) = (7, 10)
Normal equations:  3a + 3b = 7 ;  3a + 5b = 10
Subtract: 2b = 3 → b = 1.5. Then 3a = 7 − 4.5 = 2.5 → a = 5/6 ≈ 0.833.
Fit: ŷ = 0.833 + 1.5x.  Predictions: 0.833, 2.333, 3.833.
Residuals: (0.167, −0.333, 0.167) — they sum to 0 and are ⊥ to both columns of X ✓.
```
Ridge regression is the same with `λI` added: `(XᵀX + λI)w = Xᵀy` (also = MAP with a
Gaussian prior on w). See §19 for a numerical example.

---

## 8. Eigenvalues and eigenvectors

### 8.1 Definition and geometric meaning

`v ≠ 0` is an **eigenvector** of A with **eigenvalue λ** if
```
Av = λv
```
"A multiplies v by λ" — the eigenvector's direction is unchanged by A (only stretched/flipped).

### 8.2 How to compute: the characteristic polynomial

```
det(A − λI) = 0   →   solve for λ   →   for each λ, solve (A − λI)v = 0 for v.
```

**Example 1.** `A = [[2,1],[1,2]]`:
```
det[[2−λ, 1],[1, 2−λ]] = (2−λ)² − 1 = λ² − 4λ + 3 = (λ−1)(λ−3) = 0   →   λ = 1, 3
λ=3:  A − 3I = [[−1,1],[1,−1]] → −x + y = 0 → v = (1,1).     Check: A(1,1) = (3,3) = 3(1,1) ✓
λ=1:  A − 1I = [[ 1,1],[1, 1]] →  x + y = 0 → v = (1,−1).   Check: A(1,−1) = (1,−1) = 1·(1,−1) ✓
```

**Example 2.** `A = [[4,1],[2,3]]`:
```
det = (4−λ)(3−λ) − 2 = λ² − 7λ + 10 = (λ−2)(λ−5) = 0   →   λ = 2, 5
λ=5:  [[−1,1],[2,−2]] → y = x → v = (1,1).   Check: A(1,1) = (5,5) ✓
λ=2:  [[ 2,1],[2,1]]  → 2x + y = 0 → v = (1,−2). Check: A(1,−2) = (2,−4) = 2(1,−2) ✓
```

### 8.3 The 2×2 shortcut (use it — it is fast)

For 2×2 A: `λ² − (trace A)λ + det A = 0`, so
```
λ = [ tr(A) ± √(tr(A)² − 4·det(A)) ] / 2
```
**Example.** `A=[[4,1],[2,3]]`: tr = 7, det = 10 → `λ = (7 ± √(49−40))/2 = (7±3)/2 = 5, 2` ✓ (matches §8.2).
And two identities that fall out of this (true for **any** square matrix, eigenvalues
counted with algebraic multiplicity):
```
trace(A) = λ₁ + λ₂ + … + λₙ        det(A) = λ₁·λ₂·…·λₙ
```
Check Example 1: trace 4 = 3+1 ✓; det 3 = 3·1 ✓. Check Example 2: trace 7 = 5+2 ✓; det 10 = 5·2 ✓.
These identities provide independent checks on your roots.

**3×3 speed tricks:** (a) eigenvalues of a **triangular** matrix = its diagonal entries;
(b) if every row sums to the same value s, then s is an eigenvalue with eigenvector (1,1,…,1);
(c) try integer candidates dividing the constant term of the characteristic polynomial.

### 8.4 Scaling and transpose facts

- Eigenvalues of `cA` are `cλ` (same eigenvectors).
  **Example:** 2A for `A=[[2,1],[1,2]]` has eigenvalues 6 and 2.
- `A` and `Aᵀ` have the **same** eigenvalues (eigenvectors differ). Hence trace/det checks agree.
- `A⁻¹` (if it exists) has eigenvalues `1/λ`.

### 8.5 Symmetric and Hermitian matrices

- **Symmetric** (A = Aᵀ, real entries): all eigenvalues are **real**, and eigenvectors for
  distinct eigenvalues are perpendicular. Example 1 above is symmetric (eigenvalues 3, 1 real;
  eigenvectors (1,1)·(1,−1) = 0 ✓).
- **Hermitian** (complex entries, `Aᴴ = conjugate-transpose(A) = A`): eigenvalues also **real**.
  **Example.** `A = [[2, 1+i],[1−i, 3]]`: conjugate-transpose flips `1+i ↔ 1−i` (conjugates)
  and transposes, reproducing A ✓, diagonal entries are real (2, 3) ✓ → eigenvalues real.

- Any real symmetric matrix can be diagonalised by an **orthogonal** matrix (§9).

### 8.6 Repeated eigenvalues and defective matrices

Distinct eigenvalues ⇒ independent eigenvectors ⇒ diagonalisable. The converse needs care:
a **repeated** eigenvalue may have too few eigenvectors (defective), and then A is **not**
diagonalisable.

**Example.** `A = [[1,1],[0,1]]` (a shear):
```
det(A − λI) = (1−λ)² = 0 → λ = 1 (double root, algebraic multiplicity 2)
A − I = [[0,1],[0,0]] → y = 0 → every eigenvector is a multiple of (1,0)  (geometric multiplicity 1)
```
Only **one** independent eigenvector for a 2×2 matrix → **not diagonalisable**.
Its off-diagonal part `N = [[0,1],[0,0]]` is **nilpotent**: `N² = 0`, and nilpotent matrices
have only eigenvalue 0 (here N's characteristic polynomial is λ²). A non-zero nilpotent matrix is never diagonalisable.

---

## 9. Diagonalisation and matrix powers

If A has n independent eigenvectors v₁…vₙ with eigenvalues λ₁…λₙ, put them as **columns**:
```
P = [v₁ … vₙ],   D = diag(λ₁, …, λₙ)   →   A = P D P⁻¹,   and   Aᵏ = P Dᵏ P⁻¹
```
Computing powers this way converts repeated multiplication into raising scalars to powers.

**Example.** `A = [[2,1],[1,2]]`, from §8.2: λ=3 ↔ v=(1,1); λ=1 ↔ v=(1,−1).
```
P = [[1,1],[1,−1]],   D = [[3,0],[0,1]],   P⁻¹ = (1/2)[[1,1],[1,−1]]   (since P² = 2I)
Check A:  PD = [[3,1],[3,−1]];  (PD)P⁻¹ = [[(3+1)/2, (3−1)/2], [(3−1)/2, (3+1)/2]] = [[2,1],[1,2]] ✓
A²:  D² = diag(9,1);  PD² = [[9,1],[9,−1]];  A² = (PD²)P⁻¹ = [[5,4],[4,5]]
     Direct check: A² = [[2,1],[1,2]]² = [[4+1, 2+2],[2+2, 1+4]] = [[5,4],[4,5]] ✓
A³:  diag(27,1) → [[14,13],[13,14]]   ( (27+1)/2 = 14, (27−1)/2 = 13 )
```
Note A is symmetric, so P's columns come out orthogonal — after normalising them
(`(1,1)/√2`, `(1,−1)/√2`) P itself is orthogonal and `P⁻¹ = Pᵀ` (§7.1, §8.5).

---

## 10. Special matrices — the exam checklist

| Type | Definition | Key facts (with micro-example) |
|---|---|---|
| Symmetric | `A = Aᵀ` | Real eigenvalues; orthogonal eigenvectors. `[[2,1],[1,2]]` (§8.2). |
| Hermitian | `Aᴴ = A` (conjugate transpose) | Real eigenvalues. `[[2,1+i],[1−i,3]]` (§8.5). |
| Orthogonal | `QᵀQ = I` | Columns orthonormal; preserves lengths/angles; `Q⁻¹=Qᵀ`. `[[0.6,−0.8],[0.8,0.6]]` (§7.1). |
| Diagonal | non-zero only on the diagonal | Eigenvalues = diagonal entries; det = product; powers are entry-wise. `diag(3,1)`: eigen 3, 1 (§11). |
| Triangular | zeros below (or above) diagonal | Eigenvalues = diagonal entries; det = product of diagonal. |
| Idempotent | `P² = P` | Projection matrices. rank(P) = trace(P). `½[[1,1],[1,1]]` (§7.3). |
| Nilpotent | `Nᵏ = 0` for some k | All eigenvalues 0; trace 0; det 0; non-zero nilpotent not diagonalisable. `[[0,1],[0,0]]`, N²=0 (§8.6). |
| Positive definite | symmetric and `xᵀAx > 0` for all x≠0 | ⇔ all eigenvalues > 0. `[[2,1],[1,2]]`: eigen 1, 3 ✓ (also `xᵀAx = x²+(x+y)²+y² > 0`). |
| Positive semidefinite | symmetric and `xᵀAx ≥ 0` | ⇔ all eigenvalues ≥ 0. `AᵀA` for any A is always PSD. |
| Singular | det = 0 | No inverse; dependent columns; `Ax=0` has non-trivial solutions. |

**Micro-example (positive definite test).** Is `[[2,1],[1,2]]` positive definite?
Eigenvalues 1 and 3, both > 0, and the matrix is symmetric → **yes**.
Is `[[1,2],[2,1]]`? Eigenvalues: tr=2, det=1−4=−3 → λ²−2λ−3=0 → λ=3, −1 → **no** (indefinite).

---

## 11. SVD and the bridge to PCA / dimensionality reduction

### 11.1 Singular Value Decomposition

Every real m×n matrix A can be written
```
A = U Σ Vᵀ
```
where U, V are **orthogonal** and Σ is diagonal with **singular values**
`σ₁ ≥ σ₂ ≥ … ≥ 0` on its diagonal. Facts to know cold:

- Singular values are the **square roots of the eigenvalues of AᵀA**:
  the **nonzero** eigenvalues of AᵀA and AAᵀ match with multiplicity. Their numbers of zero eigenvalues may differ.
- **Rank = number of non-zero singular values.**
- `A` is invertible (square) ⇔ all σᵢ > 0.

**Example (diagonal).** `A = diag(3,1)`: `AᵀA = diag(9,1)` → σ = 3, 1; U = V = I.
**Example (rank 1).** `A = [[3,0],[4,0]]`:
```
AᵀA = [[25,0],[0,0]]  →  eigenvalues 25, 0  →  σ₁ = 5, σ₂ = 0  →  rank 1 ✓
v₁ = (1,0);  u₁ = Av₁/σ₁ = (3,4)/5.   Reconstruction: σ₁·u₁v₁ᵀ = 5·(3/5, 4/5)ᵀ(1, 0) = [[3,0],[4,0]] = A ✓
```

### 11.2 PCA in four steps (now it is just §8 applied to covariance)

1. **Centre** the data (subtract each feature's mean). (Also scale features if units differ wildly.)
2. Form the **covariance matrix** C (symmetric ⇒ real eigenvalues, orthogonal eigenvectors, §8.5).
3. Eigen-decompose C. The eigenvector with the **largest eigenvalue** is the first principal
   component — the direction of **maximum variance**.
4. Variance explained by the top-k components = `(λ₁+…+λ_k)/(λ₁+…+λ_all)`.

**Example.** `C = [[2,1],[1,2]]` (already centred data): eigenvalues 3 (direction (1,1)) and 1 (direction (1,−1)).
First PC explains `3/(3+1) = 75%` of the variance; project data onto (1,1)/√2 to reduce 2D → 1D.
(SVD of the centred data matrix gives the same directions — PCs are the columns of V in §11.1.)

**Low-rank approximation intuition:** keeping only the top σ's in `A = UΣVᵀ` gives the
closest lower-rank matrix (best rank-k approximation). This is the linear-algebra engine
under dimensionality reduction — practise both definitions and "rank = #non-zero σ".

---

## 12. Rank inequalities and theorem bank (one-line answers)

- `rank(AB) ≤ min(rank A, rank B)` — multiplying cannot create new independent directions.
- `rank(Aᵀ) = rank(A)` and `rank(AᵀA) = rank(A)`.
- `rank + nullity = #columns` (§6.4).
- `Ax = b` solvable ⇔ b ∈ col(A) ⇔ rank(A) = rank([A|b]).
- Unique solution ⇔ consistency and rank = #columns (for homogeneous: only x=0 ⇔ nullity 0).
- `tr(A) = Σλᵢ`, `det(A) = Πλᵢ` (§8.3).
- `det(cA) = cⁿdetA`, `det(AB) = detA·detB`, `det(Aᵀ)=detA`, `det(A⁻¹)=1/detA` (§4.3).
- `(AB)⁻¹ = B⁻¹A⁻¹`, `(AB)ᵀ = BᵀAᵀ` — both reverse order (§2.4, §5.3).
- Symmetric/Hermitian ⇒ real eigenvalues (§8.5). Nilpotent ⇒ all eigenvalues 0 (§8.6).
- Projection ⇒ `P²=P` and rank(P)=trace(P) (§7.3). Orthogonal ⇒ preserves length (§7.1).
- Singular values: `σᵢ = √λᵢ(AᵀA)`; rank = #{σᵢ ≠ 0} (§11.1).
- n distinct eigenvalues ⇒ diagonalisable; repeated eigenvalue ⇒ check geometric
  multiplicity before claiming diagonalisable (§8.6, §9).

---

## 13. Graded practice (original, exam-style — try before checking §14)

1. Dot product `(2,−1,3)·(4,5,−1)`: (a) 0 (b) 10 (c) −6 (d) 38
2. L2 norm of `(−3,4)`: (a) 7 (b) 5 (c) 25 (d) 1
3. A is 3×2, B is 2×4. AB has shape: (a) 3×4 (b) 4×3 (c) 2×2 (d) undefined
4. `det [[5,2],[3,1]]`: (a) 11 (b) −1 (c) 1 (d) −11
5. Inverse of `[[2,1],[1,1]]`: (a) `[[1,−1],[−1,2]]` (b) `[[2,−1],[−1,1]]` (c) `[[1,1],[1,2]]` (d) does not exist
6. Solve `x+y=3`, `x−y=−1`: (a) (1,2) (b) (2,1) (c) (1,−2) (d) no solution
7. Rank of `[[1,2],[2,4]]`: (a) 2 (b) 1 (c) 0 (d) 4
8. A is 4×6 with rank 4. Nullity: (a) 4 (b) 2 (c) 1 (d) 0
9. Projection of `(3,4)` onto `(1,0)`: (a) (3,4) (b) (3,0) (c) (0,4) (d) (4,3)
10. Eigenvalues of `diag(3,−2)`-matrix `[[3,0],[0,−2]]`: (a) 3, −2 (b) 5, 1 (c) 3, 2 (d) −3, 2
11. A matrix has trace 5 and eigenvalues 4, −1, 2 (3×3). Possible? (a) yes (b) no (c) only if symmetric (d) only if det>0
12. det of a 2×2 matrix with eigenvalues 2 and 5: (a) 7 (b) 10 (c) 3 (d) 0
13. Eigenvalues of a Hermitian matrix are: (a) complex (b) real (c) zero (d) positive
14. A non-zero nilpotent matrix is diagonalisable: (a) always (b) never (c) if symmetric (d) if 2×2
15. `(AB)⁻¹` equals: (a) `A⁻¹B⁻¹` (b) `B⁻¹A⁻¹` (c) `(AB)ᵀ` (d) `AᵀBᵀ`
16. An orthogonal matrix Q: (a) `QᵀQ=0` (b) `QᵀQ=I` (c) det always −1 (d) eigenvalues all 1
17. Singular values of A are square roots of eigenvalues of: (a) A (b) AᵀA (c) A² (d) A⁻¹
18. First principal component (PCA) is the direction of: (a) least variance (b) maximum variance (c) the label (d) zero variance
19. A symmetric matrix is positive definite iff: (a) det>0 (b) all eigenvalues >0 (c) trace=0 (d) all entries >0
20. Least-squares solution of `Ax≈b` solves: (a) `Ax=b` (b) `AᵀAx=Aᵀb` (c) `AAᵀx=Aᵀb` (d) `x=Aᵀb`

---

## 14. Answer key (worked)

1. **(a) 0** — `8 − 5 − 3 = 0`, so the vectors are orthogonal (§1.2).
2. **(b) 5** — `√(9+16)` (§1.3).
3. **(a) 3×4** — inner dimensions 2 and 2 match (§2.1).
4. **(b) −1** — `5·1 − 2·3 = −1` (§4.1).
5. **(a)** — det = 2·1−1·1 = 1; flip diagonal, negate off-diagonal: `[[1,−1],[−1,2]]` (§5.1).
6. **(a) (1,2)** — add equations: `2x=2`; then `y=2` (§3.1).
7. **(b) 1** — second row is 2× the first; one pivot (§6.4).
8. **(b) 2** — rank–nullity: `4 + nullity = 6` (§6.4).
9. **(b) (3,0)** — `((3·1+4·0)/(1))·(1,0)` (§7.2).
10. **(a) 3, −2** — diagonal matrix: eigenvalues are the diagonal (§10).
11. **(a) yes** — trace = sum of eigenvalues = 5 ✓ (§8.3).
12. **(b) 10** — det = product of eigenvalues = 2·5 (§8.3).
13. **(b) real** (§8.5).
14. **(b) never** — a diagonalisable nilpotent must be the zero matrix (§8.6).
15. **(b) `B⁻¹A⁻¹`** (§5.3).
16. **(b) `QᵀQ=I`** (§7.1).
17. **(b) AᵀA** (§11.1).
18. **(b) maximum variance** (§11.2).
19. **(b) all eigenvalues > 0** (§10). Note (a) alone is not enough: eigenvalues −1, −1 give det>0 in 2×2 but negative definite.
20. **(b) `AᵀAx=Aᵀb`** (§7.4).

---

## 15. One-page formula sheet (for revision before the exam)

```
Dot:      u·v = Σuᵢvᵢ;   ⊥ ⇔ u·v=0;   cosθ = (u·v)/(‖u‖‖v‖);   ‖u‖₂=√(u·u)
Multiply: (AB)ᵢⱼ = rowᵢ(A)·colⱼ(B);  inner dims must match;  AB ≠ BA in general
Transpose:(AB)ᵀ = BᵀAᵀ
Systems:  elimination on [A|b]; unique ⇔ consistent and rank=#cols; solvable ⇔ b ∈ col(A); free vars = cols − rank
Determinant (2×2): ad − bc.  Triangular: product of diagonal.  det(cA)=cⁿdetA.  det(AB)=detA·detB.
Singular ⇔ det=0 ⇔ dependent columns.  det = Πλᵢ,  trace = Σλᵢ.
Inverse (2×2): 1/(ad−bc)·[[d,−b],[−c,a]];   (AB)⁻¹=B⁻¹A⁻¹;   solve Ax=b by x=A⁻¹b.
Rank/nullity: rank+nullity=#columns; rank = #pivots = dim(col space).
Projection: proj_v(u)=((u·v)/(v·v))v.   Least squares: AᵀAx=Aᵀb; ridge: (AᵀA+λI)x=Aᵀb.
Eigen: det(A−λI)=0 → (A−λI)v=0.  2×2 shortcut λ²−tr(A)λ+det(A)=0.
Diagonalise: A=PDP⁻¹ (P= eigenvectors as columns), Aᵏ=PDᵏP⁻¹. Distinct λ ⇒ diagonalisable.
Symmetric/Hermitian ⇒ real λ.  Nilpotent ⇒ λ all 0, not diagonalisable (unless zero).
Orthogonal: QᵀQ=I, preserves length.  Projection: P²=P, rank(P)=tr(P).
SVD: A=UΣVᵀ; σᵢ=√λᵢ(AᵀA); rank=#{σᵢ≠0}.  PCA: top eigenvector(s) of covariance; var explained = Σtop λ / Σall λ.
Positive definite (symmetric) ⇔ all λ>0 ⇔ xᵀAx>0 ∀x≠0.
```

## 16. Study order

- **Exam today (~1 hour left):** §8.3 shortcut + trace/det identities, §4.3 shortcuts,
  §5.1, §7.4 normal equations, §10 table, §15. Then one timed pass through §13.
- **1–2 days:** §0–§15 in order, reproducing each worked example on paper; re-do every
  §13 miss after re-reading its section.
- **A week:** add the Coursera "Mathematics for Machine Learning: Linear Algebra" checklist
  (vectors, matrices, least squares, orthogonality, eigendecomposition, SVD) and the
  40-question mock in the [companion screening guide](../mbzuai_screening_exam_guide.md), harvesting every LA miss back into
  the matching section above.

*Original study notes written for MBZUAI PhD ML screening preparation. Examples are the
author's own (except the standard textbook identities in §15); they are practice material,
not leaked exam questions.*

## 17. Coordinates, transformations and change of basis

### Coordinates depend on the axes

The point does not move when you describe it with a different basis. Only the numbers describing it change. Let b₁=(1,1) and b₂=(1,−1). To describe v=(4,2) in these axes, solve s·b₁+t·b₂=v. This gives s+t=4 and s−t=2, so s=3 and t=1. **The same vector has standard coordinates (4,2) and new coordinates (3,1).**

Write P with b₁ and b₂ as columns. Then `v_standard = P v_new` and `v_new = P⁻¹ v_standard`. Check: `P(3,1)=(4,2)`. For an operator A, its matrix in the new basis is `P⁻¹AP`: convert the input to standard coordinates, apply A, then convert back. This is why diagonalization works. For A with rows (2,1) and (1,2), the new axes are eigenvectors; in their coordinates A simply scales by 3 and 1.

### Linear versus affine

A linear map respects addition and scaling, so it must send zero to zero. Rotation, reflection through a line through the origin, and shear are linear. Adding a fixed nonzero vector is not. A neural-network layer `Wx+b` is **affine** before its activation. Example: `f(x)=2x+3` sends zero to 3; also f(1)+f(1)=10 but f(2)=7. An intercept can be represented by appending a constant feature: `(2,3)·(x,1)=2x+3`.

### Composition is a useful unit test

Let S double the horizontal coordinate and R rotate 90° anticlockwise. On (1,0), RS first stretches to (2,0), then rotates to (0,2). SR first rotates to (0,1), then leaves that point unchanged. The two products are both defined, both 2×2, and different. **Equal dimensions do not imply commutation.**

## 18. Gram–Schmidt, QR and stable fitting

### Build perpendicular axes from slanted ones

Given independent columns a₁=(1,1), a₂=(1,0), normalize the first: `q₁=(1,1)/√2`. The part of a₂ in that direction is `(q₁ᵀa₂)q₁=(1/2,1/2)`. Subtract it: `u₂=(1/2,−1/2)`. Divide by its length to get `q₂=(1,−1)/√2`. Check: q₁·q₂=0 and both lengths are 1. If the remainder were zero, the second column would add no new direction.

### Recover the original columns: A = QR

Q has the q vectors as columns; R records the coordinates used to rebuild each original column. Here `a₁=√2 q₁` and `a₂=(q₁+q₂)/√2`, so R has rows `(√2,1/√2)` and `(0,1/√2)`. The zero below the diagonal is not luck: the first original column needed no second direction.

**Worked fit.** For the same A, solve Ax=(3,1). Multiply by Qᵀ: `Rx=(4/√2,2/√2)`. The lower row gives x₂=2. The upper row gives √2·x₁+2/√2=4/√2, hence x₁=1. Check: a₁+2a₂=(3,1). For a tall full-column-rank matrix, thin Q has orthonormal columns and the same triangular solve gives the least-squares solution. QᵀQ=I; QQᵀ projects onto the column space and need not be I.

## 19. Small singular values, pseudoinverses and ridge

### A tiny measurement error can become a huge coefficient error

Take `A=diag(1,0.01)`. For b=(1,0.01) the solution is (1,1). Increase only the second measurement by 0.01: the solution becomes (1,2). The inverse has magnified that perturbation by 100 in the second direction. The 2-norm condition number for an invertible matrix is `κ₂=σmax/σmin`; here it is 100. Forming AᵀA squares this condition number to 10,000. In floating-point least squares, that is one reason to use QR or SVD.

### If there is no inverse, what is the best answer?

The Moore–Penrose pseudoinverse reciprocates **nonzero** singular values and leaves zeros alone; in SVD notation `A⁺=VΣ⁺Uᵀ`. For `A=diag(2,0)` and b=(6,4), all least-squares solutions are `(3,t)`: all predict (6,0), with residual (0,4). `A⁺=diag(1/2,0)` picks **(3,0)**, the solution of minimum Euclidean length. It does not magically fit the unreachable second coordinate.

### Ridge trades fit for smaller coefficients

Minimize `‖Aw−b‖² + λ‖w‖²` with λ>0. For A=diag(2,0), b=(6,4), and λ=1, the normal equations are `diag(5,1)w=(12,0)`. Thus w=(2.4,0), not (3,0). The fitted first coordinate shrinks from 6 to 4.8. Along a singular direction, the factor mapping target to coefficient is `σ/(σ²+λ)`, instead of `1/σ`. This formula assumes all displayed coefficients are penalized; an intercept is often left unpenalized.

## 20. Covariance and PCA from raw numbers

### From rows of measurements to one fitted axis

| Observation | Two raw readings | Subtract column means (4,2) | Score on (1,1)/√2 |
|---|---|---|---|
| A | (3,1) | (−1,−1) | −√2 |
| B | (4,2) | (0,0) | 0 |
| C | (5,3) | (1,1) | √2 |

Stack the centered rows into X. The sample covariance is `C=XᵀX/(3−1)=[[1,1],[1,1]]`. Each diagonal entry is a feature variance; each off-diagonal entry is a covariance. The positive covariance says the two readings move together. C maps (1,1) to (2,2) and (1,−1) to zero. Thus its eigenvalues are 2 and 0. Take the unit direction v=(1,1)/√2. The **axis** is v, the **variance** is 2 and the three **scores** are in the table. They are not interchangeable quantities.

To reconstruct the third observation, start at the mean and add score × direction: `(4,2)+√2·(1,1)/√2=(5,3)`. Nothing was lost because the centered observations were exactly collinear. Reversing v reverses the signs of the scores but gives the same reconstruction.

### Why do the largest directions win?

With covariance diag(9,1), a unit vector v=(cos θ,sin θ) captures variance `vᵀCv=9 cos²θ + sin²θ`. This is at most 9, attained along the first axis. The orthogonal axis contributes the remaining 1. Keeping one component preserves 90% of the variance, not 90% of observations. If given centered-data singular values 3 and 1 instead, square them to obtain the same fraction: 9/(9+1).

### Reconstruction error, scale and unseen observations

If centered data have singular values 5, 3, 1, the best rank-one approximation discards squared Frobenius error `3²+1²=10` and retains `25/35` of total squared variation. The error *norm* is √10, not 10. Scaling a feature can change the leading direction: covariance diag(9,4) becomes diag(9,16) when the second feature is doubled. Center using the **training** mean and project validation rows on the **training** axes. Recomputing either on the validation batch changes what a score means.

## 21. Matrix calculus for linear models

### Gradient gives slope; Hessian gives curvature

For `L(w)=½‖Xw−y‖²`, write r=Xw−y. Each coordinate contributes `∂L/∂wⱼ=Σᵢ rᵢXᵢⱼ`, so `∇L=Xᵀr` and `H=XᵀX`. Shapes are a fast check: X is m×n, r has m entries, and the gradient must have n entries, just like w. For any d, `dᵀHd=‖Xd‖²≥0`: the loss is convex. It is strictly convex if X has full column rank.

**Worked update.** Let X have rows (1,0) and (1,2), y=(1,3), and start w=(0,0). Residual r=(−1,−3); gradient=(−4,−6). With step size 0.1, w becomes (0.4,0.6), giving predictions (0.4,1.6). The loss falls from `(1+9)/2=5` to `(0.36+1.96)/2=1.16`. A plus sign in the update would head uphill.

### Curvature along an eigenvector

For `L=½(4u²+v²)`, the Hessian is diag(4,1). A gradient step multiplies u by (1−4η) and v by (1−η). With η=0.25 the first coordinate vanishes in one step, the second shrinks to 0.75 of its old value. With η=0.6 the first multiplier is −1.4 and generic starting points diverge. For a positive definite quadratic with largest eigenvalue M, convergence from every starting point requires `0<η<2/M`.

### One last distinction: Jacobian versus gradient

For `f(x,y)=(x²+y,xy)`, there are two outputs and two inputs. Its Jacobian has rows (2x,1) and (y,x), so at (2,3) it has rows (4,1) and (3,2). A small input change (0.01,0) produces an approximate output change (0.04,0.03). A scalar-valued loss instead has one partial derivative per input, usually arranged as a gradient column. Neither object is the Hessian, which contains **second** derivatives of a scalar loss.
