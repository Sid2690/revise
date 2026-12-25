const C = {
  grid: "#353a50",
  axis: "#788296",
  lab: "#c6cbd8",
  u: "#c9baff",
  v: "#c4ee92",
  h: "#ffc789",
};
function line(x, y, X, Y, c, w = 1, d = "") {
  return `<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" stroke="${c}" stroke-width="${w}" stroke-dasharray="${d}"/>`;
}
function txt(x, y, t, size = 12) {
  return `<text x="${x}" y="${y}" fill="${C.lab}" font-size="${size}" font-family="system-ui">${t}</text>`;
}
function dot(x, y, c) {
  return `<circle cx="${x}" cy="${y}" r="4" fill="${c}"/>`;
}
function arrow(x, y, X, Y, c) {
  let a = Math.atan2(Y - y, X - x);
  return (
    line(x, y, X, Y, c, 3) +
    `<path d="M${X},${Y} l${-9 * Math.cos(a - 0.45)},${-9 * Math.sin(a - 0.45)} L${X - 9 * Math.cos(a + 0.45)},${Y - 9 * Math.sin(a + 0.45)}Z" fill="${c}"/>`
  );
}
