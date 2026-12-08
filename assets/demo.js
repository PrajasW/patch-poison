/* PatchPoison demo.
   1. Render comparison: 3DGS trained on clean photos vs on PatchPoison photos, same camera.
      The renders are cut from the paper's Figure 1 (NeRF-Synthetic) and Figure 6 (Mip-NeRF 360).
   2. "The only change": a real NeRF-Synthetic training view, poisoned in the browser with the
      same pixel logic as main/make_size.py (a P×P checkerboard, block 4, light squares 255,
      pasted over the bottom-left corner; cv2.imread drops alpha, so the background is black).
   3. SIFT panel: two-view matches with and without the patch. */
(function () {
  "use strict";

  var T = window.PP_TABLES;
  var W = 800, H = 800;
  var $ = function (id) { return document.getElementById(id); };

  var HERO = [
    { id: "lego", kind: "nerf" }, { id: "chair", kind: "nerf" }, { id: "drums", kind: "nerf" }, { id: "ficus", kind: "nerf" },
    { id: "hotdog", kind: "nerf" }, { id: "ship", kind: "nerf" }, { id: "bicycle", kind: "mip" }, { id: "garden", kind: "mip" }
  ];
  var state = { scene: "lego", mode: "slider", split: 50, patch: 100 };

  /* ------------------------------------------------------------ loading */
  var imgCache = {}, dataCache = {};
  function loadImg(src) {
    if (imgCache[src]) return imgCache[src];
    imgCache[src] = new Promise(function (res, rej) {
      var im = new Image();
      im.decoding = "async";
      im.onload = function () { res(im); };
      im.onerror = rej;
      im.src = src;
    });
    return imgCache[src];
  }
  function getData(scene, view) {
    var key = scene + "/" + view;
    if (dataCache[key]) return Promise.resolve(dataCache[key]);
    return loadImg("img/scenes/" + scene + "/r_" + view + ".webp").then(function (im) {
      var c = document.createElement("canvas");
      c.width = W; c.height = H;
      var ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(im, 0, 0);
      dataCache[key] = ctx.getImageData(0, 0, W, H);
      return dataCache[key];
    });
  }

  /* ------------------------------------------------------ patch logic */
  // create_checkerboard(size, block_size, white_value) from the repo
  function makeChecker(P, b, w) {
    var d = new Uint8ClampedArray(P * P * 4);
    for (var y = 0; y < P; y++) {
      for (var x = 0; x < P; x++) {
        var v = ((Math.floor(y / b) + Math.floor(x / b)) % 2 === 0) ? w : 0;
        var i = (y * P + x) * 4;
        d[i] = d[i + 1] = d[i + 2] = v; d[i + 3] = 255;
      }
    }
    return new ImageData(d, P, P);
  }
  // overlay_patch_bottom_left(image, patch): hard replacement
  function overlay(clean, patch) {
    var out = new ImageData(new Uint8ClampedArray(clean.data), W, H);
    var P = patch.width, sy = H - P;
    for (var py = 0; py < P; py++) {
      var y = sy + py;
      if (y < 0 || y >= H) continue;
      for (var px = 0; px < P && px < W; px++) {
        var si = (py * P + px) * 4, di = (y * W + px) * 4;
        out.data[di] = patch.data[si];
        out.data[di + 1] = patch.data[si + 1];
        out.data[di + 2] = patch.data[si + 2];
      }
    }
    return out;
  }

  /* ------------------------------------------------- render comparison */
  var cmp, imA, imB, diffCv;

  function setSplit(v) {
    state.split = Math.max(0, Math.min(100, v));
    cmp.style.setProperty("--split", state.split + "%");
    cmp.setAttribute("aria-valuenow", String(Math.round(state.split)));
  }

  function buildHero() {
    cmp = $("cmp"); imA = $("r-clean"); imB = $("r-poison"); diffCv = $("r-diff");
    var pick = $("scene-pick");
    HERO.forEach(function (s) {
      var b = document.createElement("button");
      b.type = "button"; b.dataset.scene = s.id;
      b.setAttribute("aria-label", "Show the " + s.id + " scene");
      b.innerHTML = "<img alt='' src='img/renders/" + s.id + "_clean.jpg'><span>" + s.id + "</span>";
      b.addEventListener("click", function () { state.scene = s.id; renderHero(); });
      pick.appendChild(b);
    });

    var dragging = false;
    function fromEvt(e) {
      var r = cmp.getBoundingClientRect();
      setSplit(((e.clientX - r.left) / r.width) * 100);
    }
    cmp.addEventListener("pointerdown", function (e) {
      if (state.mode !== "slider") return;
      dragging = true; cmp.setPointerCapture(e.pointerId); fromEvt(e); e.preventDefault();
    });
    cmp.addEventListener("pointermove", function (e) { if (dragging) fromEvt(e); });
    cmp.addEventListener("pointerup", function () { dragging = false; });
    cmp.addEventListener("pointercancel", function () { dragging = false; });
    cmp.addEventListener("keydown", function (e) {
      if (state.mode !== "slider") return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        setSplit(state.split + (e.key === "ArrowLeft" ? -5 : 5));
        e.preventDefault();
      }
    });

    Array.prototype.forEach.call(document.querySelectorAll("[data-mode]"), function (b) {
      if (b === cmp) return;
      b.addEventListener("click", function () { state.mode = b.dataset.mode; renderHero(); });
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-patch]"), function (b) {
      b.addEventListener("click", function () { state.patch = +b.dataset.patch; renderInput(); });
    });
  }

  function heroScene() { return HERO.filter(function (s) { return s.id === state.scene; })[0]; }

  function f2(v) { return (+v).toFixed(2); }
  function f3(v) { return (+v).toFixed(3); }

  function renderHero() {
    var s = heroScene(), mip = s.kind === "mip";
    var srcA = "img/renders/" + s.id + "_clean.jpg", srcB = "img/renders/" + s.id + "_poisoned.jpg";
    cmp.style.setProperty("--ar", mip ? "1.5" : "1");
    cmp.dataset.mode = state.mode;
    imA.src = srcA; imB.src = srcB;
    diffCv.hidden = state.mode !== "diff";
    $("cmp").querySelector(".lbl.r").textContent = state.mode === "diff" ? "|clean − poisoned|, brighter = larger difference" : "Trained on poisoned data";
    if (state.mode === "diff") drawDiff(srcA, srcB);

    Array.prototype.forEach.call(document.querySelectorAll("#scene-pick button"), function (b) {
      b.setAttribute("aria-pressed", String(b.dataset.scene === s.id));
    });
    Array.prototype.forEach.call(document.querySelectorAll(".seg [data-mode]"), function (b) {
      b.setAttribute("aria-pressed", String(b.dataset.mode === state.mode));
    });

    // numbers
    var rows = "";
    if (!mip) {
      var c = T.scenes.clean[s.id], p = T.scenes.poisoned[s.id];
      $("nums-label").textContent = s.id + ": render quality, clean → poisoned";
      rows += "<tr><td>PSNR</td><td class='v'>" + f2(c.psnr[0]) + " → <b>" + f2(p.psnr[0]) + "</b> dB</td></tr>";
      rows += "<tr><td>SSIM</td><td class='v'>" + f3(c.ssim[0]) + " → <b>" + f3(p.ssim[0]) + "</b></td></tr>";
      rows += "<tr><td>LPIPS</td><td class='v'>" + f3(c.lpips[0]) + " → <b>" + f3(p.lpips[0]) + "</b> <span class='x'>(" + (p.lpips[0] / c.lpips[0]).toFixed(1) + "×)</span></td></tr>";
    } else {
      $("nums-label").textContent = "Mip-NeRF 360, mean over scenes";
      T.mip.rows.forEach(function (r) {
        rows += "<tr><td>patch " + r.x + " of width</td><td class='v'>PSNR <b>" + f2(r.r.psnr[0]) + "</b> dB</td></tr>";
      });
    }
    $("nums").innerHTML = rows;

    $("hero-cap").innerHTML = mip
      ? "<b>" + s.id + "</b> (Mip-NeRF 360, a real capture). Same camera; the model on the right was trained on the photos with a corner patch. " +
        (s.id === "bicycle" ? "The bicycle and bench are ghosted and the ground smears." : "The checkerboard blends into the textured ground, so damage is more local; error still rises.") +
        " From the paper's Figure 6."
      : "<b>" + s.id + "</b> (NeRF-Synthetic), rendered from the same test camera by two 3DGS models: one trained on the original photos, one on the photos with the 100 px patch. " +
        "Drag the handle to compare. The small checker in the corner of some poisoned renders is the patch, reconstructed by the model. From the paper's Figure 1.";

    $("input-block").hidden = mip;
    if (!mip) renderInput();
  }

  function drawDiff(srcA, srcB) {
    Promise.all([loadImg(srcA), loadImg(srcB)]).then(function (ims) {
      var w = ims[0].naturalWidth, h = ims[0].naturalHeight;
      diffCv.width = w; diffCv.height = h;
      var ctx = diffCv.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(ims[0], 0, 0, w, h);
      var a = ctx.getImageData(0, 0, w, h).data;
      ctx.drawImage(ims[1], 0, 0, w, h);
      var bimg = ctx.getImageData(0, 0, w, h), b = bimg.data;
      for (var i = 0; i < a.length; i += 4) {
        var d = (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2])) / 3;
        var v = Math.min(1, d / 128);          // 0..1, saturates at a mean difference of 128
        var t = Math.min(1, v * 1.5);           // black → purple → pale lavender
        b[i] = 255 * Math.min(1, t * 0.72 + Math.max(0, t - 0.6) * 0.7);
        b[i + 1] = 255 * Math.max(0, t - 0.45) * 1.25;
        b[i + 2] = 255 * Math.min(1, t * 1.05);
        b[i + 3] = 255;
      }
      ctx.putImageData(bimg, 0, 0);
    });
  }

  /* ------------------------------------------------ the poisoned input */
  function renderInput() {
    var s = state.scene, P = state.patch;
    Array.prototype.forEach.call(document.querySelectorAll("[data-patch]"), function (b) {
      b.setAttribute("aria-pressed", String(+b.dataset.patch === P));
    });
    getData(s, 0).then(function (clean) {
      if (state.scene !== s || state.patch !== P) return;
      var poisoned = overlay(clean, makeChecker(P, 4, 255));
      var full = $("in-full"), z = $("in-zoom");
      full.getContext("2d").putImageData(poisoned, 0, 0);
      var ctx = full.getContext("2d");
      var Z = P === 12 ? 48 : 160;          // area shown in the zoom
      ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.lineWidth = 6; ctx.setLineDash([16, 10]);
      ctx.strokeRect(3, H - Z - 3, Z, Z);
      var zc = z.getContext("2d");
      zc.imageSmoothingEnabled = false;
      var tmp = document.createElement("canvas"); tmp.width = W; tmp.height = H;
      tmp.getContext("2d").putImageData(poisoned, 0, 0);
      zc.clearRect(0, 0, z.width, z.height);
      zc.drawImage(tmp, 0, H - Z, Z, Z, 0, 0, z.width, z.height);
    });
    var row = T.size.rows.filter(function (r) { return r.x === P; })[0];
    $("in-note").innerHTML = P === 100
      ? "Training photo r_0 with the 100 × 100 px patch used for these renders: 1.6% of the pixels, SSIM " + row.o.ssim.toFixed(4) + " to the original. Right: the dashed corner, enlarged."
      : "The smallest patch tested: 12 × 12 px, 0.02% of the pixels, SSIM " + row.o.ssim.toFixed(4) + ". It still drops mean render PSNR from " +
        T.size.clean.r.psnr[0].toFixed(1) + " to " + row.r.psnr[0].toFixed(1) + " dB (Table 1).";
  }

  /* --------------------------------------------------------- SIFT panel */
  var SIFT_SCENES = ["ficus", "materials", "mic", "drums", "lego", "ship", "chair", "hotdog"];
  var siftState = { scene: "ficus", mode: "poisoned" };
  var siftCache = {};
  function buildSift() {
    var strip = $("sift-scenes");
    SIFT_SCENES.forEach(function (s) {
      var b = document.createElement("button");
      b.className = "chip"; b.type = "button"; b.textContent = s; b.dataset.scene = s;
      b.addEventListener("click", function () { siftState.scene = s; renderSift(); });
      strip.appendChild(b);
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-sift-mode]"), function (b) {
      b.addEventListener("click", function () { siftState.mode = b.dataset.siftMode; renderSift(); });
    });
  }

  function renderSift() {
    var s = siftState.scene, mode = siftState.mode;
    Array.prototype.forEach.call(document.querySelectorAll("#sift-scenes .chip"), function (b) {
      b.setAttribute("aria-pressed", String(b.dataset.scene === s));
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-sift-mode]"), function (b) {
      b.setAttribute("aria-pressed", String(b.dataset.siftMode === mode));
    });
    var jp = siftCache[s] || (siftCache[s] = fetch("data/sift/" + s + ".json").then(function (r) { return r.json(); }));
    jp.then(function (d) {
      var a = d.pair[0], b = d.pair[1];
      return Promise.all([getData(s, a), getData(s, b)]).then(function (imgs) {
        if (siftState.scene !== s || siftState.mode !== mode) return;
        var cv = $("sift-canvas"), ctx = cv.getContext("2d");
        var poison = mode === "poisoned", patch = makeChecker(100, 4, 255);
        ctx.putImageData(poison ? overlay(imgs[0], patch) : imgs[0], 0, 0);
        ctx.putImageData(poison ? overlay(imgs[1], patch) : imgs[1], 800, 0);
        ctx.fillStyle = "rgba(0,0,0,.35)"; ctx.fillRect(0, 0, 1600, 800);   // dim photos so lines read
        // the canvas is a dark photo in both themes, so use the dark-surface steps
        var cObj = "#338ced", cPatch = "#8e44c4";
        var rec = d[mode];
        ctx.lineCap = "round";
        rec.lines.forEach(function (l) {          // verified object matches: thin
          if (!l[4] || l[5]) return;
          ctx.strokeStyle = cObj; ctx.globalAlpha = 0.8; ctx.lineWidth = 2;
          ctx.beginPath(); ctx.moveTo(l[0], l[1]); ctx.lineTo(l[2] + 800, l[3]); ctx.stroke();
        });
        ctx.globalAlpha = 1;
        rec.lines.forEach(function (l) {          // verified patch matches: bold, on top
          if (!l[4] || !l[5]) return;
          ctx.strokeStyle = cPatch; ctx.lineWidth = 4;
          ctx.beginPath(); ctx.moveTo(l[0], l[1]); ctx.lineTo(l[2] + 800, l[3]); ctx.stroke();
        });
        ctx.fillStyle = "rgba(0,0,0,.6)";
        ctx.fillRect(12, 12, 96, 34); ctx.fillRect(812, 12, 96, 34);
        ctx.fillStyle = "#fff"; ctx.font = "600 22px IBM Plex Sans, sans-serif";
        ctx.fillText("r_" + a, 24, 37); ctx.fillText("r_" + b, 824, 37);

        var inP = rec.inliers_in_patch, n = rec.inliers, share = n ? Math.round((100 * inP) / n) : 0;
        $("sift-read").innerHTML = poison
          ? "<b>" + n + "</b> matches pass RANSAC. <i style='background:var(--c-poison)'></i><b>" + inP + " (" + share + "%)</b> join patch to patch, telling COLMAP the camera did not move; " +
            "<i style='background:var(--c-clean)'></i>" + (n - inP) + " are on the object."
          : "<b>" + n + "</b> matches pass RANSAC, <i style='background:var(--c-clean)'></i>all on the object. Without the patch the corner is empty background, so nothing matches there.";
      });
    });
  }

  /* ----------------------------------------------------------------- boot */
  function boot() {
    buildHero();
    setSplit(state.split);
    renderHero();
    buildSift();
    renderSift();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();

  window.PPDemo = { makeChecker: makeChecker, overlay: overlay, getData: getData, state: state, renderSift: renderSift };
})();
