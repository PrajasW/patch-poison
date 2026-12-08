/* Small dependency-free SVG charts for the PatchPoison page.
   Each chart is drawn at the real pixel width of its container (no viewBox scaling),
   so text is the same size everywhere; charts redraw when their width changes.
   Colours come from CSS custom properties, so light and dark both work. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) {
      if (k === "text") e.textContent = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    if (parent) parent.appendChild(e);
    return e;
  }

  // nice ticks; the returned array carries the decimals needed to tell them apart
  function niceTicks(lo, hi, n) {
    var span = hi - lo || Math.abs(hi) || 1;
    var step = Math.pow(10, Math.floor(Math.log10(span / n)));
    var err = (n * step) / span;
    if (err <= 0.15) step *= 10; else if (err <= 0.35) step *= 5; else if (err <= 0.75) step *= 2;
    var t0 = Math.floor(lo / step + 1e-9) * step, t1 = Math.ceil(hi / step - 1e-9) * step, out = [];
    for (var t = t0; t <= t1 + step / 2; t += step) out.push(+t.toFixed(10));
    out.digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    return out;
  }

  function fmtNum(v, d) {
    if (v === null || v === undefined) return "∞";
    return (+v).toFixed(d);
  }

  /* ------------------------------------------------------ redraw on resize */
  var registry = [];
  function register(container, fn, o) {
    if (!container.__pp) registry.push(container);
    container.__pp = { fn: fn, o: o, w: container.clientWidth };
  }
  var rt = null;
  window.addEventListener("resize", function () {
    clearTimeout(rt);
    rt = setTimeout(function () {
      registry.forEach(function (c) {
        var w = c.clientWidth;
        if (c.__pp && w && w !== c.__pp.w) c.__pp.fn(c, c.__pp.o);
      });
    }, 120);
  });

  function setup(container, fn, o, H) {
    register(container, fn, o);
    container.innerHTML = "";
    container.classList.add("chart");
    var W = Math.max(240, container.clientWidth || 600);
    var h = typeof H === "function" ? H(W) : H;
    var svg = el("svg", { width: W, height: h, viewBox: "0 0 " + W + " " + h, role: "img" }, container);
    if (o.aria) svg.setAttribute("aria-label", o.aria);
    var tip = document.createElement("div");
    tip.className = "tip";
    container.appendChild(tip);
    return { svg: svg, tip: tip, W: W, H: h };
  }

  function showTip(container, tip, html, x, y) {
    tip.innerHTML = html;
    tip.classList.add("show");
    var cw = container.clientWidth, tw = tip.offsetWidth;
    var left = x + 14;
    if (left + tw > cw) left = x - tw - 14;
    tip.style.left = Math.max(0, left) + "px";
    tip.style.top = Math.max(0, y - 10) + "px";
  }
  function hideTip(tip) { tip.classList.remove("show"); }

  function local(svg, evt) {
    var r = svg.getBoundingClientRect();
    return { x: evt.clientX - r.left, y: evt.clientY - r.top };
  }

  /* ---------------------------------------------------------------- line
     o: { cats, series:[{name,color,vals,err}], ref:{y,label}, digits, xName, clamp:[lo,hi], height } */
  function line(container, o) {
    var s = setup(container, line, o, o.height || 190), svg = s.svg, W = s.W, H = s.H;
    var m = { l: 40, r: 10, t: 10, b: 24 };
    var pw = W - m.l - m.r, ph = H - m.t - m.b;
    var all = [];
    o.series.forEach(function (sr) {
      sr.vals.forEach(function (v, i) {
        if (v === null || v === undefined) return;
        var e = sr.err ? sr.err[i] || 0 : 0;
        all.push(v - e, v + e);
      });
    });
    if (o.ref) all.push(o.ref.y);
    var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
    if (o.clamp) { lo = Math.max(lo, o.clamp[0]); hi = Math.min(hi, o.clamp[1]); }
    var ticks = niceTicks(lo, hi, 4);
    lo = ticks[0]; hi = ticks[ticks.length - 1];
    var n = o.cats.length;
    var X = function (i) { return m.l + (n === 1 ? pw / 2 : (i * pw) / (n - 1)); };
    var Y = function (v) {
      v = Math.max(lo, Math.min(hi, v));
      return m.t + ph - ((v - lo) / (hi - lo)) * ph;
    };

    ticks.forEach(function (t) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "gridl" }, svg);
      el("text", { x: m.l - 7, y: Y(t) + 4, "text-anchor": "end", text: fmtNum(t, ticks.digits) }, svg);
    });
    el("line", { x1: m.l, x2: W - m.r, y1: m.t + ph, y2: m.t + ph, class: "axisl" }, svg);
    // x labels: thin them out if they would collide
    var every = 1;
    while (every < n && pw / (n - 1 || 1) * every < 30) every++;
    o.cats.forEach(function (c, i) {
      if (i % every && i !== n - 1) return;
      el("text", { x: X(i), y: m.t + ph + 16, "text-anchor": i === 0 ? "start" : (i === n - 1 ? "end" : "middle"), text: c }, svg);
    });

    if (o.ref) el("line", { x1: m.l, x2: W - m.r, y1: Y(o.ref.y), y2: Y(o.ref.y), class: "ref" }, svg);

    o.series.forEach(function (sr) {
      var col = sr.color;
      if (sr.err) {
        var up = [], dn = [];
        sr.vals.forEach(function (v, i) {
          if (v === null) return;
          up.push(X(i) + "," + Y(v + sr.err[i]));
          dn.unshift(X(i) + "," + Y(v - sr.err[i]));
        });
        el("polygon", { points: up.concat(dn).join(" "), style: "fill:" + col + ";opacity:.13" }, svg);
      }
      var pts = [];
      sr.vals.forEach(function (v, i) { if (v !== null) pts.push(X(i) + "," + Y(v)); });
      el("polyline", { points: pts.join(" "), style: "fill:none;stroke:" + col + ";stroke-width:2;stroke-linejoin:round" }, svg);
      sr.vals.forEach(function (v, i) {
        if (v === null) return;
        el("circle", { cx: X(i), cy: Y(v), r: 3.5, style: "fill:" + col + ";stroke:var(--bg);stroke-width:1.5" }, svg);
      });
    });

    var guide = el("line", { y1: m.t, y2: m.t + ph, class: "hl", style: "display:none" }, svg);
    var hit = el("rect", { x: m.l - 10, y: m.t, width: pw + 20, height: ph, class: "hit" }, svg);
    function move(evt) {
      var p = local(svg, evt);
      var i = Math.round(((p.x - m.l) / pw) * (n - 1));
      i = Math.max(0, Math.min(n - 1, i));
      guide.setAttribute("x1", X(i)); guide.setAttribute("x2", X(i)); guide.style.display = "";
      var html = "<b>" + (o.xName ? o.xName + " " : "") + o.cats[i] + "</b>";
      o.series.forEach(function (sr) {
        var v = sr.vals[i];
        html += "<br><i style='background:" + sr.color + "'></i>" + (sr.label || sr.name) + ": " +
          fmtNum(v, o.digits) + (sr.err && v !== null ? " ± " + fmtNum(sr.err[i], o.digits) : "");
      });
      if (o.ref) html += "<br><span style='color:var(--muted)'>clean training: " + fmtNum(o.ref.y, o.digits) + "</span>";
      showTip(container, s.tip, html, p.x, p.y);
    }
    hit.addEventListener("pointermove", move);
    hit.addEventListener("pointerleave", function () { hideTip(s.tip); guide.style.display = "none"; });
  }

  /* --------------------------------------------------------- grouped bars
     o: { cats, series:[{name,color,vals,err}], digits, extra(i) } */
  function bars(container, o) {
    var s = setup(container, bars, o, function (W) { return W < 560 ? 250 : 270; }), svg = s.svg, W = s.W, H = s.H;
    var n = o.cats.length, k = o.series.length;
    var narrow = (W - 50) / n < 70;
    var m = { l: 42, r: 8, t: 10, b: narrow ? 46 : 26 };
    var pw = W - m.l - m.r, ph = H - m.t - m.b;
    var hi = 0;
    o.series.forEach(function (sr) { sr.vals.forEach(function (v, i) { hi = Math.max(hi, v + (sr.err ? sr.err[i] : 0)); }); });
    var ticks = niceTicks(0, hi, 4);
    hi = ticks[ticks.length - 1];
    var Y = function (v) { return m.t + ph - (v / hi) * ph; };
    ticks.forEach(function (t) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "gridl" }, svg);
      el("text", { x: m.l - 7, y: Y(t) + 4, "text-anchor": "end", text: fmtNum(t, ticks.digits) }, svg);
    });
    var gw = pw / n, gap = 2, bw = Math.min(28, (gw * 0.72 - gap * (k - 1)) / k);
    o.cats.forEach(function (c, i) {
      var gx = m.l + gw * i + gw / 2;
      if (narrow) {
        var t = el("text", { x: 0, y: 0, "text-anchor": "end", text: c }, svg);
        t.setAttribute("transform", "translate(" + (gx + 4) + "," + (m.t + ph + 12) + ") rotate(-40)");
      } else {
        el("text", { x: gx, y: m.t + ph + 17, "text-anchor": "middle", text: c }, svg);
      }
      o.series.forEach(function (sr, j) {
        var v = sr.vals[i];
        var x = gx - (k * bw + (k - 1) * gap) / 2 + j * (bw + gap);
        var y = Y(v), h = m.t + ph - y, r = Math.min(4, bw / 2, h);
        el("path", {
          d: "M" + x + "," + (m.t + ph) + "V" + (y + r) + "Q" + x + "," + y + " " + (x + r) + "," + y +
             "H" + (x + bw - r) + "Q" + (x + bw) + "," + y + " " + (x + bw) + "," + (y + r) + "V" + (m.t + ph) + "Z",
          style: "fill:" + sr.color
        }, svg);
      });
      var hit = el("rect", { x: m.l + gw * i, y: m.t, width: gw, height: ph, class: "hit" }, svg);
      hit.addEventListener("pointermove", function (evt) {
        var p = local(svg, evt);
        var html = "<b>" + c + "</b>";
        o.series.forEach(function (sr) {
          html += "<br><i style='background:" + sr.color + "'></i>" + sr.name + ": " + fmtNum(sr.vals[i], o.digits) +
            (sr.err ? " ± " + fmtNum(sr.err[i], o.digits) : "");
        });
        if (o.extra) html += o.extra(i);
        showTip(container, s.tip, html, p.x, p.y);
      });
      hit.addEventListener("pointerleave", function () { hideTip(s.tip); });
    });
    el("line", { x1: m.l, x2: W - m.r, y1: m.t + ph, y2: m.t + ph, class: "axisl" }, svg);
  }

  /* ------------------------------------------------------ horizontal bars
     o: { rows:[{label, v, err, hl, thumb}], digits, color, hlColor, refV, refLabel, tip(r) } */
  function hbars(container, o) {
    var rowH = 30;
    var s = setup(container, hbars, o, function () { return 10 + 24 + rowH * o.rows.length; }), svg = s.svg, W = s.W, H = s.H;
    var thumbs = W >= 480;
    var m = { l: thumbs ? 226 : Math.min(190, W * 0.52), r: 46, t: 10, b: 24 }, tw = 26;
    var pw = W - m.l - m.r;
    var hi = Math.max.apply(null, o.rows.map(function (r) { return r.v; }));
    var ticks = niceTicks(o.min || 0, hi, W < 480 ? 3 : 5);
    var lo = ticks[0]; hi = ticks[ticks.length - 1];
    var X = function (v) { return m.l + ((v - lo) / (hi - lo)) * pw; };
    ticks.forEach(function (t) {
      el("line", { x1: X(t), x2: X(t), y1: m.t, y2: H - m.b, class: "gridl" }, svg);
      el("text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle", text: fmtNum(t, ticks.digits) }, svg);
    });
    if (o.refV !== undefined) {
      el("line", { x1: X(o.refV), x2: X(o.refV), y1: m.t - 4, y2: H - m.b, class: "ref" }, svg);
    }
    o.rows.forEach(function (r, i) {
      var y = m.t + i * rowH + 6, h = rowH - 12;
      var tx = m.l - 8;
      if (thumbs && r.thumb) {
        el("image", { href: r.thumb, x: m.l - 8 - tw, y: y + h / 2 - tw / 2, width: tw, height: tw, style: "image-rendering:pixelated" }, svg);
        tx = m.l - 16 - tw;
      }
      el("text", { x: tx, y: y + h / 2 + 4, "text-anchor": "end", text: r.label, class: r.hl ? "val" : "" }, svg);
      var x0 = X(lo), x1 = X(r.v), rr = Math.min(4, h / 2);
      el("path", {
        d: "M" + x0 + "," + y + "H" + (x1 - rr) + "Q" + x1 + "," + y + " " + x1 + "," + (y + rr) + "V" + (y + h - rr) +
           "Q" + x1 + "," + (y + h) + " " + (x1 - rr) + "," + (y + h) + "H" + x0 + "Z",
        style: "fill:" + (r.hl ? o.hlColor : o.color)
      }, svg);
      var vx = x1 + 6;
      if (o.refV !== undefined && vx < X(o.refV) + 4 && vx + 34 > X(o.refV)) vx = Math.max(vx, X(o.refV) + 5);
      el("text", { x: vx, y: y + h / 2 + 4, text: fmtNum(r.v, o.digits), class: "val" }, svg);
      var hit = el("rect", { x: 0, y: m.t + i * rowH, width: W, height: rowH, class: "hit" }, svg);
      hit.addEventListener("pointermove", function (evt) {
        var p = local(svg, evt);
        showTip(container, s.tip, o.tip ? o.tip(r) : "<b>" + r.label + "</b><br>" + fmtNum(r.v, o.digits), p.x, p.y);
      });
      hit.addEventListener("pointerleave", function () { hideTip(s.tip); });
    });
  }

  /* -------------------------------------------------------------- scatter
     o: { series:[{name,color,shape,points:[{x,y,name,label,dx,dy,anchor,noHit}]}], xLabel, yLabel, xMax, yMax } */
  function scatter(container, o) {
    var s = setup(container, scatter, o, function (W) { return Math.round(Math.min(440, Math.max(300, W * 0.52))); }),
        svg = s.svg, W = s.W, H = s.H;
    var m = { l: 48, r: 14, t: 12, b: 44 };
    var pw = W - m.l - m.r, ph = H - m.t - m.b;
    var xt = niceTicks(0, o.xMax, W < 500 ? 4 : 7), yt = niceTicks(0, o.yMax, 5);
    var xh = xt[xt.length - 1], yh = yt[yt.length - 1];
    var X = function (v) { return m.l + (v / xh) * pw; };
    var Y = function (v) { return m.t + ph - (v / yh) * ph; };
    el("rect", { x: X(0.25), y: Y(yh * 0.25), width: X(xh) - X(0.25), height: Y(0) - Y(yh * 0.25), style: "fill:var(--c-poison);opacity:.07" }, svg);
    el("text", { x: X(xh) - 6, y: Y(yh * 0.25) + 15, "text-anchor": "end", text: W < 500 ? "goal" : "goal: breaks 3D, photo looks the same" }, svg);
    xt.forEach(function (t) {
      el("line", { x1: X(t), x2: X(t), y1: m.t, y2: m.t + ph, class: "gridl" }, svg);
      el("text", { x: X(t), y: m.t + ph + 16, "text-anchor": "middle", text: fmtNum(t, xt.digits) }, svg);
    });
    yt.forEach(function (t) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "gridl" }, svg);
      el("text", { x: m.l - 7, y: Y(t) + 4, "text-anchor": "end", text: fmtNum(t, yt.digits) }, svg);
    });
    el("line", { x1: m.l, x2: W - m.r, y1: m.t + ph, y2: m.t + ph, class: "axisl" }, svg);
    el("line", { x1: m.l, x2: m.l, y1: m.t, y2: m.t + ph, class: "axisl" }, svg);
    el("text", { x: m.l + pw / 2, y: H - 8, "text-anchor": "middle", text: o.xLabel }, svg);
    var yl = el("text", { x: 0, y: 0, "text-anchor": "middle", text: o.yLabel }, svg);
    yl.setAttribute("transform", "translate(12," + (m.t + ph / 2) + ") rotate(-90)");

    o.series.forEach(function (sr) {
      sr.points.forEach(function (p) {
        var cx = X(p.x), cy = Y(p.y);
        var st = "fill:" + sr.color + ";stroke:var(--bg);stroke-width:1.5";
        if (sr.shape === "star") {
          var pts = [];
          for (var k = 0; k < 10; k++) {
            var a = -Math.PI / 2 + (k * Math.PI) / 5, rr = k % 2 ? 3.6 : 8;
            pts.push((cx + rr * Math.cos(a)).toFixed(1) + "," + (cy + rr * Math.sin(a)).toFixed(1));
          }
          el("polygon", { points: pts.join(" "), style: st }, svg);
        } else if (sr.shape === "tri") {
          el("polygon", { points: cx + "," + (cy - 6.5) + " " + (cx - 6) + "," + (cy + 4.5) + " " + (cx + 6) + "," + (cy + 4.5), style: st }, svg);
        } else if (sr.shape === "square") {
          el("rect", { x: cx - 4.5, y: cy - 4.5, width: 9, height: 9, rx: 1.5, style: st }, svg);
        } else if (sr.color !== "transparent") {
          el("circle", { cx: cx, cy: cy, r: 5, style: st }, svg);
        }
        if (p.label) el("text", { x: cx + (p.dx || 9), y: cy + (p.dy || -7), "text-anchor": p.anchor || "start", text: p.label, class: "val" }, svg);
        if (p.noHit) return;
        var hit = el("circle", { cx: cx, cy: cy, r: 11, class: "hit" }, svg);
        hit.addEventListener("pointermove", function (evt) {
          var q = local(svg, evt);
          showTip(container, s.tip, "<i style='background:" + sr.color + "'></i><b>" + sr.name + "</b> · " + p.name +
            "<br>LPIPS, render vs poisoned photo: " + p.x.toFixed(3) + "<br>LPIPS, poisoned vs original photo: " + p.y.toFixed(3), q.x, q.y);
        });
        hit.addEventListener("pointerleave", function () { hideTip(s.tip); });
      });
    });
  }

  window.PPChart = { line: line, bars: bars, hbars: hbars, scatter: scatter, fmt: fmtNum };
})();
