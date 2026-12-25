/* The order of articles in a subject file is the reading order. Its headings and
   data-unit attributes also supply the sidebar, search results and pager. */
const $ = (selector) => document.querySelector(selector);
const root = new URL(document.body.dataset.root, location.href);
const subject = document.body.dataset.subject;
const subjects = ["linear-algebra", "statistics", "calculus"];
const names = ["Linear algebra", "Statistics", "Calculus"];
const prefixes = ["la-", "stat-", "calc-"];
const pages = Array.from(document.querySelectorAll("article.readingpage"));
const subjectURL = (folder, hash = "") =>
  new URL(`${folder}/index.html${hash}`, root).href;
const homeURL = new URL("index.html", root).href;
const titleOf = (page) => page.querySelector("h1").textContent.trim();
const make = (tag, text) =>
  Object.assign(document.createElement(tag), { textContent: text });
function link(url, text) {
  const a = make("a", text);
  a.href = url;
  return a;
}
function setTheme(light) {
  document.body.classList.toggle("light", light);
  $("#theme").setAttribute("aria-pressed", String(light));
  document.querySelector('meta[name="theme-color"]').content = light
    ? "#faf9f5"
    : "#101218";
}
let light = false;
try {
  light = localStorage.getItem("atlas-theme") === "light";
} catch {}
setTheme(light);
$("#theme").onclick = () => {
  light = !light;
  setTheme(light);
  try {
    localStorage.setItem("atlas-theme", light ? "light" : "dark");
  } catch {}
};
function menu(open) {
  document.body.classList.toggle("menu", open);
  $("#menu").setAttribute("aria-expanded", String(open));
}
$("#menu").onclick = () => menu(!document.body.classList.contains("menu"));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && document.body.classList.contains("menu")) {
    menu(false);
    $("#menu").focus();
  }
});
$("#side").addEventListener("click", (e) => {
  if (e.target.closest("a")) menu(false);
});
const lessonLinks = new Map();
let group;
for (const page of pages) {
  const unit = page.dataset.unit;
  if (!group || group.dataset.unit !== unit) {
    group = document.createElement("details");
    group.className = "navunit";
    group.dataset.unit = unit;
    group.append(make("summary", unit));
    $("#lessons").append(group);
  }
  const a = link("#" + page.id, titleOf(page));
  a.className = "lessonlink";
  const number = page
    .querySelector(".eyebrow")
    .textContent.match(/\d+\.\d+/)?.[0];
  if (number) a.prepend(make("small", number + " "));
  group.append(a);
  lessonLinks.set(page.id, a);
}
function route() {
  const id = location.hash.slice(1);
  // Accept old links into the previously single-file fieldbook.
  const chapter = /^chapter-([123])$/.exec(id);
  const dest = chapter
    ? Number(chapter[1]) - 1
    : prefixes.findIndex((prefix) => id.startsWith(prefix));
  if (dest >= 0 && subjects[dest] !== subject) {
    location.replace(subjectURL(subjects[dest], chapter ? "" : "#" + id));
    return;
  }
  if (!pages.length) return;
  if (id === "library") {
    location.replace(homeURL);
    return;
  }
  if (id === "main") return;
  const page =
    id === "last" ? pages.at(-1) : pages.find((p) => p.id === id) || pages[0];
  const ix = pages.indexOf(page),
    si = subjects.indexOf(subject);
  pages.forEach((p) => {
    p.hidden = p !== page;
  });
  for (const [key, a] of lessonLinks) {
    if (key === page.id) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
    a.parentElement.open = a.parentElement.dataset.unit === page.dataset.unit;
  }
  const pager = $("#pager");
  pager.replaceChildren();
  for (const d of [-1, 1]) {
    const other = pages[ix + d],
      nextSubject = subjects[si + d];
    const a = other
      ? link("#" + other.id, titleOf(other))
      : nextSubject
        ? link(subjectURL(nextSubject, d < 0 ? "#last" : ""), names[si + d])
        : link(homeURL, "Study path");
    a.prepend(make("small", d < 0 ? "← Previous" : "Next →"));
    pager.append(a);
  }
  document.title = `${titleOf(page)} · Revise`;
  menu(false);
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
route();
/* Search the authoritative subject HTML, with no generated index to maintain. */
const records = (doc, folder) =>
  Array.from(doc.querySelectorAll("article.readingpage"), (p) => ({
    title: titleOf(p),
    url: subjectURL(folder, "#" + p.id),
    folder,
    text: (
      titleOf(p) +
      " " +
      p.querySelector(".prose").textContent
    ).toLowerCase(),
  }));
let catalog,
  request = 0;
async function loadCatalog() {
  let partial = false;
  const items = await Promise.all(
    subjects.map(async (folder) => {
      if (folder === subject) return records(document, folder);
      try {
        const response = await fetch(subjectURL(folder));
        if (!response.ok) throw Error();
        return records(
          new DOMParser().parseFromString(await response.text(), "text/html"),
          folder,
        );
      } catch {
        partial = true;
        return [
          {
            title: names[subjects.indexOf(folder)],
            url: subjectURL(folder),
            folder,
            text: names[subjects.indexOf(folder)].toLowerCase(),
          },
        ];
      }
    }),
  );
  return { items: items.flat(), partial };
}
$("#search").oninput = async (e) => {
  const q = e.target.value.trim().toLowerCase(),
    results = $("#results"),
    token = ++request;
  results.replaceChildren();
  if (!q) return;
  results.textContent = "Searching…";
  const { items, partial } = await (catalog ||= loadCatalog());
  if (token !== request) return;
  const hits = items
    .filter((x) => x.text.includes(q))
    .sort(
      (a, b) =>
        Number(b.title.toLowerCase().includes(q)) -
        Number(a.title.toLowerCase().includes(q)),
    );
  results.replaceChildren(
    make(
      "p",
      hits.length
        ? `${hits.length} matching ${hits.length === 1 ? "section" : "sections"}`
        : "No matching sections.",
    ),
  );
  if (partial)
    results.append(
      make(
        "p",
        "Only locally available pages were searched. Serve the folder over HTTP to search every lesson.",
      ),
    );
  for (const hit of hits)
    results.append(
      link(hit.url, names[subjects.indexOf(hit.folder)] + " › " + hit.title),
    );
};

// A selection reveals only this question, never solutions in sibling exercises.
// Native details/summary also permits a keyboard-only reveal without selecting.
document.addEventListener('change', event => {
  const radio = event.target.closest('.choicecheck input[type="radio"]');
  if (!radio) return;
  const question = radio.closest('.choicecheck');
  question.querySelector('.verdict').textContent = radio.dataset.correct === 'true'
    ? 'Correct. Here is why.' : 'Not quite. Compare your choice with the steps below.';
  question.querySelector('.solution').open = true;
});
