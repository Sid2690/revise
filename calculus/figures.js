function sec() {
  let h = +$("#secH").value,
    X = (x) => 60 + 150 * x,
    Y = (y) => 202 - 25 * y,
    t = line(30, 202, 485, 202, C.axis) + line(60, 14, 60, 218, C.axis),
    curve = "";
  for (let i = 0; i <= 90; i++) {
    let x = -0.15 + (i * 2.85) / 90;
    curve += (i ? " L" : "M") + X(x) + " " + Y(x * x);
  }
  t += `<path d="${curve}" fill="none" stroke="${C.lab}" stroke-width="2.5"/>`;
  let slope = 2 + h;
  for (let [sl, col, dash] of [
    [2, C.u, "6 4"],
    [slope, C.v, ""],
  ]) {
    t += line(X(0), Y(1 - sl), X(2.65), Y(1 + sl * 1.65), col, 2, dash);
  }
  t +=
    dot(X(1), Y(1), C.u) +
    dot(X(1 + h), Y((1 + h) ** 2), C.v) +
    txt(12, 20, "tangent · dashed") +
    txt(376, 20, "secant · solid") +
    txt(X(1) - 12, 221, "x = 1");
  $("#fig3").innerHTML = t;
  $("#read3").textContent =
    `h = ${h.toFixed(3)} · secant slope = ((1+h)²−1)/h = 2+h = ${slope.toFixed(3)}. The tangent slope is exactly 2.`;
}

function strips() {
  let n = +$("#stripN").value,
    x = (u) => 70 + 375 * u,
    y = (v) => 177 - 141 * v,
    t = line(45, 177, 475, 177, C.axis) + line(70, 16, 70, 185, C.axis),
    a = 0,
    path = "";
  for (let k = 0; k < n; k++) {
    let f = (k / n) ** 2;
    a += f / n;
    t += `<rect x="${x(k / n)}" y="${y(f)}" width="${375 / n}" height="${141 * f}" fill="${C.u}" fill-opacity=".27" stroke="${C.u}" stroke-width="1"/>`;
  }
  for (let i = 0; i <= 60; i++)
    path += (i ? "L" : "M") + x(i / 60) + " " + y((i / 60) ** 2) + " ";
  t +=
    `<path d="${path}" fill="none" stroke="${C.v}" stroke-width="3"/>` +
    txt(64, 199, "0") +
    txt(442, 199, "1") +
    txt(399, 28, "y = x²");
  $("#stripplot").innerHTML = t;
  $("#stripread").textContent =
    `${n} left-endpoint rectangles · total area ${a.toFixed(4)} · exact area ⅓ · missing area ${(1 / 3 - a).toFixed(4)}.`;
}

$("#secH").oninput = sec;
$("#stripN").oninput = strips;
sec();
strips();
