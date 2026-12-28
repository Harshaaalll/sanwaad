// One list of pages, so a new page is added in one place.
(() => {
  const PAGES = [["./", "Home"], ["try.html", "Try it"], ["refund.html", "Cheat it"], ["cases.html", "Cases"],
                 ["how.html", "How it works"], ["results.html", "Results"], ["about.html", "About"]];
  // Vercel serves /try for try.html, so compare without the extension.
  const name = p => p.split("/").pop().replace(".html", "").replace("index", "");
  const box = document.createElement("div"), brand = document.createElement("a"), nav = document.createElement("nav");
  brand.className = "brand"; brand.href = "./"; brand.textContent = "संवाद Sanwaad";
  nav.setAttribute("aria-label", "Pages");
  PAGES.forEach(([href, label]) => {
    const a = document.createElement("a"); a.href = href; a.textContent = label;
    if (name(href.replace("./", "")) === name(location.pathname)) a.setAttribute("aria-current", "page");
    nav.append(a);
  });
  box.append(brand, nav); document.querySelector("header").append(box);
  const here = nav.querySelector("[aria-current]");
  if (here) nav.scrollLeft = here.offsetLeft - nav.offsetLeft - 60;   // keep the current page in view on a phone
  const by = document.createElement("p"); by.className = "by small dim";
  by.append("Built by Harshal Bhambhani. ");
  [["about.html", "About"], ["https://github.com/Harshaaalll/sanwaad", "Code on GitHub"]].forEach(([href, label], i) => {
    const a = document.createElement("a"); a.href = href; a.textContent = label; if (i) by.append(" · "); by.append(a);
  });
  document.querySelector("main").append(by);
})();
