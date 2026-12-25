function samp() {
  let n = +$("#sampleN").value,
    f = [2 ** -n];
  for (let k = 1; k <= n; k++) f[k] = (f[k - 1] * (n - k + 1)) / k;
  let ymax = Math.max(...f),
    t = "",
    X = (x) => 46 + 430 * x,
    Y = (y) => 196 - (144 * y) / ymax,
    w = Math.min(38, 300 / n);
  for (let [k, pk] of f.entries()) {
    let x = X(k / n),
      y = Y(pk);
    t += `<rect x="${x - w / 2}" y="${y}" width="${w}" height="${196 - y}" fill="${C.u}" rx="2"/>`;
  }
  t +=
    line(34, 196, 490, 196, C.axis) +
    line(X(0.5), 36, X(0.5), 196, C.v, 1.5, "4 4") +
    txt(17, 22, "probability mass · peak " + ymax.toFixed(3)) +
    txt(44, 218, "0") +
    txt(250, 218, "½") +
    txt(474, 218, "1") +
    txt(195, 236, "fraction of heads");
  $("#fig2").innerHTML = t;
  $("#read2").textContent =
    `n = ${n} · mean fraction = 0.5 · SE = 0.5/√${n} = ${(0.5 / Math.sqrt(n)).toFixed(3)}. The vertical scale follows the highest bar.`;
}

$("#sampleN").oninput = samp;
samp();
