/* Builds the results charts and their full tables from PP_TABLES (assets/data.js). */
(function () {
  "use strict";
  var T = window.PP_TABLES, C = window.PPChart, SC = window.PP_SCENES;
  var COL = { clean: "var(--c-clean)", poison: "var(--c-poison)", third: "var(--c-third)", muted: "var(--muted)" };
  var MET = {
    psnr: { name: "PSNR", unit: " dB", d: 2, worse: "lower" },
    ssim: { name: "SSIM", unit: "", d: 3, worse: "lower" },
    lpips: { name: "LPIPS", unit: "", d: 3, worse: "higher" }
  };
  var $ = function (id) { return document.getElementById(id); };

  function seg(container, cur, onPick) {
    container.className = "seg seg-sm";
    container.setAttribute("role", "group");
    container.setAttribute("aria-label", "Metric");
    container.innerHTML = "";
    ["psnr", "ssim", "lpips"].forEach(function (k) {
      var b = document.createElement("button");
      b.type = "button"; b.textContent = MET[k].name;
      b.setAttribute("aria-pressed", String(k === cur));
      b.addEventListener("click", function () {
        Array.prototype.forEach.call(container.children, function (c) { c.setAttribute("aria-pressed", "false"); });
        b.setAttribute("aria-pressed", "true");
        onPick(k);
      });
      container.appendChild(b);
    });
  }

  /* --------------------------------------------------------------- tables */
  function fmtCell(v, d) { return v === null || v === undefined ? "∞" : (+v).toFixed(d); }

  function table(tbl, opts) {
    opts = opts || {};
    var hasN = tbl.rows.some(function (r) { return r.n !== undefined; });
    var oDig = tbl.rows.some(function (r) { return r.o.ssim !== null && String(r.o.ssim).split(".")[1] && String(r.o.ssim).split(".")[1].length > 3; }) ? 4 : 3;
    var best = null;
    if (opts.markBest) tbl.rows.forEach(function (r) { if (!best || r.r.ssim[0] < best.r.ssim[0]) best = r; });
    var h = "<p class='tcap'><b>Table " + tbl.num + ".</b> " + tbl.caption +
      (opts.markBest ? " Shaded: lowest render SSIM." : "") + "</p>";
    h += "<div class='tbl-wrap'><table class='bt'><thead><tr class='grp'><th></th>" + (hasN ? "<th></th>" : "") +
      "<th colspan='3'>Render vs poisoned photo (attack)</th><th colspan='3' class='sep'>Poisoned vs original photo (stealth)</th></tr><tr><th>" +
      (tbl.param || "") + "</th>" + (hasN ? "<th>scenes</th>" : "") +
      "<th>SSIM ↓</th><th>PSNR ↓</th><th>LPIPS ↑</th><th class='sep'>SSIM ↑</th><th>PSNR ↑</th><th>LPIPS ↓</th></tr></thead><tbody>";
    function tr(r, cls) {
      return "<tr class='" + (cls || "") + "'><td>" + r.x + "</td>" + (hasN ? "<td>" + (r.n || "") + "</td>" : "") +
        "<td>" + fmtCell(r.r.ssim[0], 3) + " ± " + fmtCell(r.r.ssim[1], 3) + "</td>" +
        "<td>" + fmtCell(r.r.psnr[0], 2) + " ± " + fmtCell(r.r.psnr[1], 2) + "</td>" +
        "<td>" + fmtCell(r.r.lpips[0], 3) + " ± " + fmtCell(r.r.lpips[1], 3) + "</td>" +
        "<td class='sep'>" + fmtCell(r.o.ssim, oDig) + "</td><td>" + fmtCell(r.o.psnr, 2) + "</td><td>" + fmtCell(r.o.lpips, oDig) + "</td></tr>";
    }
    if (tbl.clean) h += tr(tbl.clean, "clean");
    tbl.rows.forEach(function (r) { h += tr(r, r === best ? "best" : ""); });
    return h + "</tbody></table></div>";
  }

  function tablesDetails(host, label, html) {
    var d = document.createElement("details");
    d.className = "tbl";
    d.innerHTML = "<summary>" + label + "</summary>" + html;
    host.appendChild(d);
  }

  /* ----------------------------------------------------- per-scene bars */
  function perScene() {
    var host = $("chart-scenes");
    host.innerHTML = "<div class='head'><h3>Render quality per scene <span>· patch 100 px, block 4 · Table 2</span></h3><div class='m'></div></div>" +
      "<div class='legend'><span><i style='background:" + COL.clean + "'></i>3DGS trained on clean photos</span><span><i style='background:" + COL.poison + "'></i>trained on PatchPoison photos</span></div><div class='c'></div>";
    function draw(k) {
      var m = MET[k];
      C.bars(host.querySelector(".c"), {
        cats: SC, digits: m.d, aria: "Render " + m.name + " per scene, clean vs poisoned",
        series: [
          { name: "clean", color: COL.clean, vals: SC.map(function (s) { return T.scenes.clean[s][k][0]; }), err: SC.map(function (s) { return T.scenes.clean[s][k][1]; }) },
          { name: "poisoned", color: COL.poison, vals: SC.map(function (s) { return T.scenes.poisoned[s][k][0]; }), err: SC.map(function (s) { return T.scenes.poisoned[s][k][1]; }) }
        ],
        extra: function (i) {
          var s = SC[i], c = T.scenes.clean[s][k][0], p = T.scenes.poisoned[s][k][0];
          return "<br><span style='color:var(--muted)'>" + (k === "lpips" ? (p / c).toFixed(1) + "× the clean LPIPS" : "change: " + (p - c > 0 ? "+" : "") + (p - c).toFixed(m.d) + m.unit) + "</span>";
        }
      });
    }
    seg(host.querySelector(".m"), "psnr", draw);
    draw("psnr");
    var rows = "<p class='tcap'><b>Table 2.</b> " + T.scenes.caption + "</p><div class='tbl-wrap'><table class='bt'><thead>" +
      "<tr class='grp'><th></th><th colspan='3'>Clean training data</th><th colspan='3' class='sep'>Poisoned (100 px, block 4)</th><th colspan='3' class='sep'>Poisoned vs original photo</th></tr>" +
      "<tr><th>Scene</th><th>SSIM</th><th>PSNR</th><th>LPIPS</th><th class='sep'>SSIM</th><th>PSNR</th><th>LPIPS</th><th class='sep'>SSIM</th><th>PSNR</th><th>LPIPS</th></tr></thead><tbody>";
    SC.forEach(function (s) {
      var c = T.scenes.clean[s], p = T.scenes.poisoned[s];
      function pm(a, d) { return a[0].toFixed(d) + " ± " + a[1].toFixed(d); }
      rows += "<tr><td>" + s + "</td><td>" + pm(c.ssim, 3) + "</td><td>" + pm(c.psnr, 2) + "</td><td>" + pm(c.lpips, 3) +
        "</td><td class='sep'>" + pm(p.ssim, 3) + "</td><td>" + pm(p.psnr, 2) + "</td><td>" + pm(p.lpips, 3) +
        "</td><td class='sep'>" + p.o.ssim.toFixed(3) + "</td><td>" + p.o.psnr.toFixed(2) + "</td><td>" + p.o.lpips.toFixed(3) + "</td></tr>";
    });
    tablesDetails(host, "Show Table 2", rows + "</tbody></table></div>");
  }

  /* -------------------------------------------- ablations: small multiples */
  var PANELS = [
    { tbl: "size", title: "Patch size", unit: "px", xName: "patch",
      stealth: "Photo SSIM to original: 0.9996 at 12 px, 0.935 at 200 px." },
    { tbl: "block", title: "Block size", unit: "px", xName: "block",
      stealth: "Same patch area, so the photo changes equally for every block size." },
    { tbl: "white", title: "Contrast", unit: "light-square value", xName: "Δc =",
      stealth: "Photo PSNR to original: 55 dB at Δc 5, 41 dB at 25, 21 dB at 255." },
    { tbl: "alpha", title: "Transparency", unit: "α", xName: "α =",
      stealth: "Photo PSNR to original: 41 dB at α 0.1, 21 dB at α 1." },
    { tbl: "ratio", title: "Photos poisoned", unit: "%", xName: "",
      stealth: "Unpoisoned photos are untouched; at 50% the dataset SSIM to the original is 0.9915." },
    { tbl: "mip", title: "Mip-NeRF 360", unit: "patch, % of width", xName: "patch",
      stealth: "Real captures, no clean baseline reported. Photo PSNR: 36 dB at 2%, 15 dB at 25%." }
  ];

  function ablations() {
    var host = $("chart-ablations");
    host.innerHTML = "<div class='head'><h3>One factor at a time <span>· 3DGS render vs the poisoned training photos, 8 scenes, ±1 std band</span></h3><div class='m'></div></div>" +
      "<div class='legend'><span><i style='background:" + COL.poison + "'></i>trained on PatchPoison photos</span><span><i class='dash'></i>trained on clean photos</span></div>" +
      "<div class='multiples'>" + PANELS.map(function (p, i) {
        return "<div><h4>" + p.title + " <span>· " + p.unit + "</span></h4><div class='c' id='abl-" + i + "'></div><p class='stealth'>" + p.stealth + "</p></div>";
      }).join("") + "</div>";
    function draw(k) {
      var m = MET[k];
      PANELS.forEach(function (p, i) {
        var tbl = T[p.tbl];
        C.line($("abl-" + i), {
          cats: tbl.rows.map(function (r) { return String(r.x); }), xName: p.xName, digits: m.d,
          aria: p.title + ": render " + m.name,
          clamp: k === "psnr" ? null : [0, 1],
          series: [{ name: "poisoned", label: "render " + m.name, color: COL.poison, vals: tbl.rows.map(function (r) { return r.r[k][0]; }), err: tbl.rows.map(function (r) { return r.r[k][1]; }) }],
          ref: tbl.clean ? { y: tbl.clean.r[k][0] } : null
        });
      });
    }
    seg(host.querySelector(".m"), "psnr", draw);
    draw("psnr");
    var html = "";
    [T.size, T.block, T.alpha, T.white, T.ratio, T.mip].forEach(function (t) { html += table(t, { markBest: t !== T.mip }); });
    tablesDetails(host, "Show Tables 1, 3, 5, 6, 7 and 12", html);
  }

  /* -------------------------------------------------------- pattern bars */
  function patterns() {
    var host = $("chart-pattern");
    host.innerHTML = "<div class='head'><h3>Pattern type <span>· 100 px patch, sorted by attack strength · Table 4</span></h3><div class='m'></div></div>" +
      "<div class='legend'><span><i style='background:" + COL.poison + "'></i>plain checkerboard (the default)</span><span><i class='dash'></i>trained on clean photos</span></div><div class='c'></div>";
    function draw(k) {
      var m = MET[k];
      var rows = T.pattern.rows.map(function (r) {
        return { label: r.x, v: r.r[k][0], err: r.r[k][1], hl: r.key === "checkerboard_only", thumb: "img/patches/" + r.key + ".png", row: r };
      });
      rows.sort(function (a, b) { return k === "lpips" ? b.v - a.v : a.v - b.v; });
      C.hbars(host.querySelector(".c"), {
        rows: rows, digits: m.d, min: 0, aria: "Render " + m.name + " for each patch pattern",
        color: "color-mix(in srgb, var(--c-poison) 45%, var(--bg))", hlColor: COL.poison,
        refV: T.size.clean.r[k][0],
        tip: function (r) {
          return "<b>" + r.label + "</b><br>render " + m.name + ": " + r.v.toFixed(m.d) + " ± " + r.err.toFixed(m.d) +
            "<br>photo PSNR to original: " + r.row.o.psnr.toFixed(2) + " dB";
        }
      });
    }
    seg(host.querySelector(".m"), "psnr", draw);
    draw("psnr");
    tablesDetails(host, "Show Table 4", table(T.pattern, { markBest: true }));
  }

  /* ------------------------------------------------------ trade-off scatter */
  function tradeoff() {
    var host = $("chart-tradeoff");
    if (!host) {
      var html0 = "";
      [T.blur, T.noise, T.geo, T.jpeg].forEach(function (t) { html0 += table(t, { markBest: false }); });
      tablesDetails($("baseline-tables"), "Show Tables 8–11", html0);
      return;
    }
    host.innerHTML = "<div class='head'><h3>Attack strength vs visibility <span>· every configuration in Tables 1 and 8–11</span></h3></div>" +
      "<div class='legend'><span><i style='background:" + COL.poison + "'></i>PatchPoison, 12–200 px</span>" +
      "<span><i style='background:" + COL.clean + "'></i>blur, noise, JPEG</span>" +
      "<span><i style='background:" + COL.third + "'></i>rotations and shears</span>" +
      "<span><i style='background:var(--muted);border-radius:50%'></i>clean</span></div><div class='c'></div>";
    function pts(tbl, prefix, labelFn) {
      return tbl.rows.map(function (r) {
        return { x: r.r.lpips[0], y: r.o.lpips, name: prefix + r.x, label: labelFn ? labelFn(r) : "" };
      });
    }
    C.scatter(host.querySelector(".c"), {
      xMax: 0.7, yMax: 0.9, aria: "Scatter of reconstruction LPIPS against photo LPIPS for every method",
      xLabel: "LPIPS, render vs poisoned photo  →  stronger attack",
      yLabel: "LPIPS to original  →  more visible",
      series: [
        { name: "Clean", color: COL.muted, shape: "circle", points: [{ x: 0.050, y: 0, name: "no change", label: "clean", dx: -8, dy: -8, anchor: "end" }] },
        { name: "Geometric", color: COL.third, shape: "tri", points: pts(T.geo, "", function (r) { return r.x === "Rotation (45°)" ? "rotate / shear" : ""; }) },
        { name: "Gaussian blur", color: COL.clean, shape: "square", points: pts(T.blur, "kernel ", function (r) { return r.x === 21 ? "blur" : ""; }).map(function (p) { if (p.label) { p.dx = 9; p.dy = 4; } return p; }) },
        { name: "JPEG", color: COL.clean, shape: "square", points: pts(T.jpeg, "quality ", function (r) { return r.x === 10 ? "JPEG" : ""; }) },
        { name: "Gaussian noise", color: COL.clean, shape: "square", points: pts(T.noise, "σ = ", function (r) { return r.x === 50 ? "noise σ 50" : ""; }).map(function (p) { if (p.label) { p.dx = -9; p.dy = 4; p.anchor = "end"; } return p; }) },
        { name: "PatchPoison", color: COL.poison, shape: "star", points: pts(T.size, "").map(function (p) { p.name = p.name + " px patch"; return p; }) },
        { name: "PatchPoison", color: "transparent", shape: "circle", points: [{ x: 0.35, y: 0.11, name: "", noHit: true, label: "PatchPoison", anchor: "middle", dx: 0.001, dy: 0.001 }] }
      ]
    });
    var html = "";
    [T.blur, T.noise, T.geo, T.jpeg].forEach(function (t) { html += table(t, { markBest: false }); });
    tablesDetails(host, "Show Tables 8–11", html);
  }

  function boot() {
    perScene();
    ablations();
    patterns();
    tradeoff();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
