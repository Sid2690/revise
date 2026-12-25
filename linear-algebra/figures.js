function eig() {
  let kind = $("#mapKind").value,
    deg = +$("#mapAngle").value,
    th = (deg * Math.PI) / 180,
    x = Math.cos(th),
    y = Math.sin(th),
    [a, b, c, d] =
      kind === "s" ? [2, 1, 1, 2] : kind === "h" ? [1, 1, 0, 1] : [0, -1, 1, 0],
    X = a * x + b * y,
    Y = c * x + d * y,
    ox = 250,
    oy = 120,
    k = 35,
    t = "";
  for (let j = -6; j <= 6; j++)
    t += line(ox + j * k, 5, ox + j * k, 235, C.grid);
  for (let j = -3; j <= 3; j++)
    t += line(24, oy + j * k, 496, oy + j * k, C.grid);
  t +=
    line(24, oy, 496, oy, C.axis) +
    line(ox, 5, ox, 235, C.axis) +
    line(
      ox - 250 * x,
      oy + 250 * y,
      ox + 250 * x,
      oy - 250 * y,
      C.h,
      1.5,
      "5 5",
    );
  t +=
    arrow(ox, oy, ox + k * X, oy - k * Y, C.v) +
    arrow(ox, oy, ox + k * x, oy - k * y, C.u) +
    txt(12, 20, "input v · lavender") +
    txt(360, 20, "output Av · green");
  document
    .querySelectorAll("[data-matrix]")
    .forEach((n) => (n.hidden = n.dataset.matrix !== kind));
  $("#fig1").innerHTML = t;
  let sign = x * Y - y * X,
    al = Math.abs(sign) < 1e-8;
  $("#read1").textContent =
    `${deg}° · ` +
    (al
      ? `Same line. Scale factor λ = ${(x * X + y * Y).toFixed(2)}.`
      : "Not an eigenvector: the output leaves the dashed line.");
}

function detdraw() {
  let s = +$("#dshear").value,
    h = +$("#dheight").value,
    t = "",
    scale = 35;
  for (let ox of [95, 332]) {
    for (let k = -2; k <= 4; k++)
      t += line(ox + k * scale, 30, ox + k * scale, 207, C.grid);
    for (let k = -2; k <= 2; k++)
      t += line(ox - 65, 120 + k * scale, ox + 137, 120 + k * scale, C.grid);
    t +=
      line(ox - 65, 120, ox + 137, 120, C.axis) + line(ox, 30, ox, 207, C.axis);
  }
  function poly(ox, pts, col) {
    return `<polygon points="${pts.map(([x, y]) => `${ox + x * scale},${120 - y * scale}`).join(" ")}" fill="${col}" fill-opacity=".2" stroke="${col}" stroke-width="2"/>`;
  }
  t +=
    poly(
      95,
      [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
      ],
      C.u,
    ) +
    poly(
      332,
      [
        [0, 0],
        [2, 0],
        [2 + s, h],
        [s, h],
      ],
      h < 0 ? C.h : C.v,
    ) +
    txt(52, 22, "original · 1 square unit") +
    txt(299, 22, "image of the same square");
  let col = h < 0 ? C.h : C.v;
  t +=
    dot(332 + s * scale, 120 - h * scale, col) +
    txt(335 + s * scale, 111 - h * scale, "v") +
    txt(403, 140, "u") +
    txt(211, 126, "→", 22);
  $("#detplot").innerHTML = t;
  $("#detread").textContent =
    `Columns: u = (2, 0), v = (${s}, ${h}). Signed determinant = ${2 * h}; area = ${Math.abs(2 * h)}. ` +
    (h > 0
      ? "Orientation preserved."
      : h < 0
        ? "Orientation reversed."
        : "The columns lie on one line: no area remains.");
}

for (const id of ["mapAngle", "mapKind"]) $("#" + id).oninput = eig;
for (const id of ["dshear", "dheight"]) $("#" + id).oninput = detdraw;
eig();
detdraw();

// All values here are fixed numerical examples, not user-provided HTML.
function drawOuterProduct() {
  const select = document.querySelector('#outer-preset');
  const examples = [
    [[2,-1,3],[1,4], 'The second column is four copies of the first. At row two, column two, multiply minus one by four to get minus four.'],
    [[1,0],[1,0], 'This map keeps the horizontal coordinate and discards the vertical one. Applying it twice gives the same projection.'],
    [[2,-1,3],[0,0], 'Both column multipliers are zero. Every input lands at the origin and the rank falls from one to zero.']
  ];
  const [u,v,note] = examples[select.selectedIndex];
  function matrix(rows) {
    return '<mrow><mo>(</mo><mtable>' + rows.map(row => '<mtr>'+row.map(x=>'<mtd><mn>'+String(x).replace('-','−')+'</mn></mtd>').join('')+'</mtr>').join('')+'</mtable><mo>)</mo></mrow>';
  }
  document.querySelector('#outer-product-display').innerHTML = '<math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mrow>' + matrix(u.map(x=>[x])) + matrix([v]) + '<mo>=</mo>' + matrix(u.map(x=>v.map(y=>x*y))) + '</mrow></math>';
  document.querySelector('#outer-product-note').textContent = note;
}
document.querySelector('#outer-preset').addEventListener('change', drawOuterProduct);
drawOuterProduct();
