/* Page helpers: light/dark toggle, slim bar on scroll with the active section, BibTeX copy. */
(function () {
  "use strict";
  var root = document.documentElement, KEY = "patchpoison-theme";

  function isDark() { return root.getAttribute("data-theme") === "dark"; }
  function apply(dark) {
    if (dark) root.setAttribute("data-theme", "dark"); else root.removeAttribute("data-theme");
    Array.prototype.forEach.call(document.querySelectorAll("[data-theme-toggle]"), function (b) {
      b.textContent = dark ? "🌙" : "☀️";
      b.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
    });
  }
  apply(isDark());
  Array.prototype.forEach.call(document.querySelectorAll("[data-theme-toggle]"), function (b) {
    b.addEventListener("click", function () {
      var next = !isDark();
      try { localStorage.setItem(KEY, next ? "dark" : "light"); } catch (e) {}
      apply(next);
      // the SIFT canvas draws with theme colours: repaint it
      if (window.PPDemo && window.PPDemo.renderSift) window.PPDemo.renderSift();
    });
  });

  var bar = document.getElementById("minibar"), mast = document.querySelector(".masthead");
  var links = Array.prototype.slice.call(document.querySelectorAll("#mininav a"));
  var targets = links.map(function (a) { return document.getElementById(a.getAttribute("href").slice(1)); });
  var ticking = false;
  function update() {
    ticking = false;
    if (bar && mast) bar.classList.toggle("show", window.scrollY > mast.offsetTop + mast.offsetHeight - 40);
    var best = null, probe = window.scrollY + 120, bestTop = -Infinity;
    targets.forEach(function (el) {
      if (!el) return;
      var top = el.getBoundingClientRect().top + window.scrollY;
      if (top <= probe && top > bestTop) { bestTop = top; best = el; }
    });
    links.forEach(function (a) { a.classList.toggle("active", !!best && a.getAttribute("href") === "#" + best.id); });
  }
  window.addEventListener("scroll", function () { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
  update();

  var copy = document.getElementById("copy-bib");
  if (copy) copy.addEventListener("click", function () {
    var txt = document.getElementById("bibtex").textContent;
    function done() { copy.textContent = "Copied"; setTimeout(function () { copy.textContent = "Copy"; }, 1500); }
    if (navigator.clipboard) navigator.clipboard.writeText(txt).then(done, done);
    else {
      var r = document.createRange(); r.selectNodeContents(document.getElementById("bibtex"));
      var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
      try { document.execCommand("copy"); } catch (e) {}
      done();
    }
  });
})();
