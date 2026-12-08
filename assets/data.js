/* Every number reported in the PatchPoison paper (arXiv:2604.13153, Tables 1-12),
   transcribed from the published PDF. NeRF-Synthetic rows are averaged over the
   8 scenes and 3 runs (mean ± std across scenes).

   r = Poisoned vs Render  (reconstruction quality: how well 3DGS fits the poisoned data)
   o = Poisoned vs Original (imperceptibility: how close the poisoned image is to the clean one)
   Each r entry is [mean, std]; o entries are single numbers. null PSNR = infinite (identical images). */
(function () {
  "use strict";

  function row(x, rs, rp, rl, os, op, ol, extra) {
    var r = { x: x, r: { ssim: rs, psnr: rp, lpips: rl }, o: { ssim: os, psnr: op, lpips: ol } };
    if (extra) for (var k in extra) r[k] = extra[k];
    return r;
  }

  var CLEAN = row("clean", [0.969, 0.026], [32.97, 3.26], [0.050, 0.035], 1.0, null, 0.0);

  var T = {};

  T.size = {
    id: "tab-size", num: 1, param: "Patch size (px)",
    caption: "Reconstruction degradation and imperceptibility for different patch sizes (800×800 NeRF-Synthetic images, block size 4).",
    clean: row("clean", [0.969, 0.026], [32.96, 3.26], [0.050, 0.035], 1.0, null, 0.0),
    rows: [
      row(12,  [0.793, 0.106], [18.06, 5.82], [0.336, 0.147], 0.9996, 39.03, 0.0016),
      row(24,  [0.798, 0.110], [18.32, 5.82], [0.322, 0.155], 0.9988, 33.47, 0.0036),
      row(48,  [0.775, 0.091], [16.91, 3.06], [0.354, 0.121], 0.9958, 27.45, 0.0083),
      row(76,  [0.809, 0.101], [17.42, 4.80], [0.302, 0.165], 0.9900, 23.44, 0.0163),
      row(100, [0.773, 0.072], [16.19, 2.64], [0.365, 0.096], 0.9831, 21.07, 0.0259),
      row(148, [0.770, 0.075], [15.75, 3.25], [0.374, 0.106], 0.9639, 17.69, 0.0468),
      row(200, [0.774, 0.117], [16.32, 6.51], [0.348, 0.163], 0.9350, 15.14, 0.0738)
    ]
  };

  /* Table 2: per scene, clean training vs poisoned (patch 100, block 4), 3 runs */
  T.scenes = {
    id: "tab-scenes", num: 2,
    caption: "Per-scene reconstruction and imperceptibility on NeRF-Synthetic, clean vs. poisoned data (patch size 100, block size 4), over 3 runs.",
    clean: {
      chair:     { ssim: [0.990, 0.000], psnr: [33.54, 0.00], lpips: [0.023, 0.000] },
      drums:     { ssim: [0.966, 0.000], psnr: [27.91, 0.00], lpips: [0.057, 0.000] },
      ficus:     { ssim: [0.993, 0.000], psnr: [35.90, 0.10], lpips: [0.010, 0.000] },
      hotdog:    { ssim: [0.989, 0.000], psnr: [37.58, 0.01], lpips: [0.025, 0.000] },
      lego:      { ssim: [0.965, 0.001], psnr: [32.72, 0.02], lpips: [0.051, 0.001] },
      materials: { ssim: [0.957, 0.000], psnr: [29.64, 0.02], lpips: [0.076, 0.000] },
      mic:       { ssim: [0.981, 0.000], psnr: [35.00, 0.09], lpips: [0.036, 0.001] },
      ship:      { ssim: [0.912, 0.000], psnr: [31.42, 0.00], lpips: [0.124, 0.000] }
    },
    poisoned: {
      chair:     { ssim: [0.798, 0.002], psnr: [13.19, 0.07], lpips: [0.346, 0.001], o: { ssim: 0.983, psnr: 21.07, lpips: 0.027 } },
      drums:     { ssim: [0.799, 0.001], psnr: [15.40, 0.10], lpips: [0.359, 0.003], o: { ssim: 0.983, psnr: 21.07, lpips: 0.026 } },
      ficus:     { ssim: [0.862, 0.001], psnr: [18.46, 0.08], lpips: [0.185, 0.001], o: { ssim: 0.983, psnr: 21.07, lpips: 0.027 } },
      hotdog:    { ssim: [0.735, 0.008], psnr: [15.28, 0.08], lpips: [0.424, 0.001], o: { ssim: 0.983, psnr: 21.07, lpips: 0.026 } },
      lego:      { ssim: [0.679, 0.001], psnr: [12.49, 0.19], lpips: [0.485, 0.007], o: { ssim: 0.983, psnr: 21.07, lpips: 0.026 } },
      materials: { ssim: [0.752, 0.005], psnr: [16.13, 0.15], lpips: [0.384, 0.005], o: { ssim: 0.983, psnr: 21.07, lpips: 0.027 } },
      mic:       { ssim: [0.872, 0.004], psnr: [18.95, 0.39], lpips: [0.288, 0.001], o: { ssim: 0.983, psnr: 21.07, lpips: 0.026 } },
      ship:      { ssim: [0.690, 0.009], psnr: [19.63, 0.18], lpips: [0.452, 0.005], o: { ssim: 0.983, psnr: 21.07, lpips: 0.021 } }
    }
  };

  T.block = {
    id: "tab-block", num: 3, param: "Block size b (px)",
    caption: "Reconstruction degradation and imperceptibility across checkerboard block sizes (the spatial frequency of the pattern), patch size 100.",
    clean: CLEAN,
    rows: [
      row(1,  [0.952, 0.029], [20.63, 0.34], [0.073, 0.038], 0.983, 21.07, 0.022),
      row(2,  [0.953, 0.027], [20.62, 0.32], [0.080, 0.035], 0.983, 21.07, 0.031),
      row(4,  [0.788, 0.106], [16.75, 4.54], [0.342, 0.154], 0.983, 21.07, 0.026),
      row(6,  [0.751, 0.068], [14.66, 3.14], [0.398, 0.096], 0.983, 21.07, 0.025),
      row(8,  [0.828, 0.131], [17.75, 3.16], [0.268, 0.195], 0.983, 21.07, 0.026),
      row(10, [0.795, 0.065], [16.80, 3.48], [0.348, 0.096], 0.984, 21.07, 0.028),
      row(16, [0.850, 0.071], [18.80, 1.75], [0.244, 0.116], 0.985, 21.07, 0.028),
      row(25, [0.842, 0.103], [18.30, 3.03], [0.251, 0.146], 0.988, 21.07, 0.026),
      row(50, [0.815, 0.150], [17.98, 5.66], [0.309, 0.232], 0.990, 21.07, 0.022)
    ]
  };

  T.pattern = {
    id: "tab-pattern", num: 4, param: "Pattern",
    caption: "Reconstruction quality and imperceptibility across synthetic pattern variants (patch size 100).",
    rows: [
      row("All Patterns",                  [0.822, 0.053], [18.97, 1.96], [0.294, 0.074], 0.983, 21.23, 0.026, { key: "all_patterns" }),
      row("Checkerboard + Circles",        [0.809, 0.088], [17.98, 3.10], [0.304, 0.132], 0.983, 21.02, 0.027, { key: "checkerboard_circles" }),
      row("Checkerboard + Diagonal Lines", [0.820, 0.078], [18.49, 1.82], [0.291, 0.113], 0.983, 21.29, 0.026, { key: "checkerboard_lines" }),
      row("Checkerboard Only",             [0.801, 0.094], [16.91, 3.53], [0.324, 0.146], 0.983, 21.07, 0.026, { key: "checkerboard_only" }),
      row("Circles Only",                  [0.878, 0.115], [23.89, 6.66], [0.190, 0.155], 0.996, 33.50, 0.016, { key: "circles_only" }),
      row("Diagonal Lines + Circles",      [0.859, 0.095], [21.24, 4.68], [0.230, 0.143], 0.986, 30.00, 0.023, { key: "lines_circles" }),
      row("Diagonal Lines Only",           [0.773, 0.096], [17.47, 4.81], [0.353, 0.133], 0.987, 32.45, 0.022, { key: "lines_only" }),
      row("Intersecting Lines",            [0.809, 0.102], [19.00, 6.20], [0.314, 0.144], 0.996, 34.97, 0.016, { key: "lines_only_bottom_right" }),
      row("Parallel Lines",                [0.956, 0.032], [30.33, 2.93], [0.073, 0.046], 0.991, 36.00, 0.015, { key: "lines_only_top_left" })
    ]
  };

  T.alpha = {
    id: "tab-alpha", num: 5, param: "Transparency α",
    caption: "Reconstruction quality and imperceptibility across transparency values (patch size 100, block size 4).",
    clean: CLEAN,
    rows: [
      row(0.001, [0.970, 0.029], [33.26, 3.67], [0.050, 0.039], 1.000, null, 0.000),
      row(0.1,   [0.783, 0.073], [17.49, 2.48], [0.349, 0.096], 0.984, 40.89, 0.015),
      row(0.25,  [0.774, 0.070], [16.57, 3.49], [0.364, 0.097], 0.984, 33.07, 0.019),
      row(0.5,   [0.770, 0.064], [16.37, 3.47], [0.374, 0.088], 0.983, 27.05, 0.023),
      row(0.75,  [0.787, 0.089], [16.95, 2.88], [0.344, 0.133], 0.983, 23.58, 0.025),
      row(1,     [0.803, 0.084], [17.05, 4.60], [0.321, 0.138], 0.983, 21.07, 0.026)
    ]
  };

  T.white = {
    id: "tab-white", num: 6, param: "White value Δc",
    caption: "Reconstruction quality and imperceptibility across white values, i.e. the intensity difference between the light and dark squares (patch size 100, block size 4).",
    clean: CLEAN,
    rows: [
      row(5,   [0.964, 0.028], [33.41, 3.54], [0.050, 0.038], 0.992, 55.11, 0.003),
      row(10,  [0.958, 0.029], [33.43, 4.22], [0.056, 0.040], 0.987, 49.15, 0.008),
      row(25,  [0.795, 0.104], [18.62, 5.28], [0.331, 0.152], 0.984, 41.23, 0.014),
      row(50,  [0.781, 0.073], [17.18, 3.54], [0.357, 0.102], 0.984, 35.22, 0.018),
      row(100, [0.805, 0.080], [18.80, 2.91], [0.310, 0.120], 0.983, 29.20, 0.021),
      row(200, [0.781, 0.068], [16.58, 3.29], [0.360, 0.094], 0.983, 23.18, 0.025),
      row(255, [0.772, 0.080], [16.18, 3.30], [0.366, 0.106], 0.983, 21.07, 0.026)
    ]
  };

  T.ratio = {
    id: "tab-ratio", num: 7, param: "Poisoned training images (%)",
    caption: "Reconstruction quality and imperceptibility when only part of the training set is poisoned (patch size 100, block size 4).",
    clean: CLEAN,
    rows: [
      row(5,   [0.967, 0.028], [32.08, 3.15], [0.054, 0.038], 0.9992, null, 0.0013),
      row(10,  [0.937, 0.095], [29.68, 7.85], [0.106, 0.167], 0.9983, null, 0.0026),
      row(25,  [0.857, 0.138], [22.47, 6.11], [0.222, 0.198], 0.9958, null, 0.0065),
      row(50,  [0.762, 0.082], [15.16, 3.68], [0.386, 0.096], 0.9915, null, 0.0129),
      row(75,  [0.782, 0.113], [16.54, 5.91], [0.352, 0.168], 0.9873, null, 0.0194),
      row(100, [0.761, 0.084], [15.68, 3.43], [0.378, 0.102], 0.9831, 21.07, 0.0258)
    ]
  };

  T.blur = {
    id: "tab-blur", num: 8, param: "Gaussian blur kernel",
    caption: "Baseline: Gaussian blur of every training image.",
    rows: [
      row(3,  [0.980, 0.017], [37.45, 5.14], [0.031, 0.025], 0.978, 33.76, 0.069),
      row(7,  [0.987, 0.011], [40.60, 5.57], [0.022, 0.020], 0.940, 29.91, 0.149),
      row(11, [0.991, 0.010], [43.83, 7.19], [0.016, 0.020], 0.913, 28.29, 0.190),
      row(21, [0.998, 0.001], [48.21, 5.94], [0.006, 0.010], 0.857, 25.87, 0.265)
    ]
  };

  T.noise = {
    id: "tab-noise", num: 9, param: "Gaussian noise σ",
    caption: "Baseline: additive Gaussian noise. The last column of the paper lists how many of the 8 scenes completed.",
    rows: [
      row(5,  [0.851, 0.027], [31.48, 2.44], [0.151, 0.029], 0.691, 36.57, 0.105, { n: 8 }),
      row(10, [0.649, 0.029], [28.57, 1.34], [0.351, 0.029], 0.372, 30.39, 0.316, { n: 8 }),
      row(25, [0.321, 0.044], [22.86, 0.93], [0.599, 0.094], 0.133, 22.36, 0.647, { n: 7 }),
      row(50, [0.260, 0.207], [17.68, 1.43], [0.686, 0.346], 0.070, 16.49, 0.895, { n: 4 })
    ]
  };

  T.geo = {
    id: "tab-geo", num: 10, param: "Geometric transform",
    caption: "Baseline: geometric transformations of every training image.",
    rows: [
      row("Rotation (15°)",         [0.974, 0.023], [34.88, 4.46], [0.045, 0.033], 0.732, 15.33, 0.288, { n: 8 }),
      row("Rotation (30°)",         [0.978, 0.021], [35.82, 4.03], [0.038, 0.029], 0.690, 14.01, 0.369, { n: 8 }),
      row("Rotation (45°)",         [0.972, 0.023], [34.39, 4.22], [0.046, 0.033], 0.666, 13.42, 0.411, { n: 8 }),
      row("Random Rotation (±45°)", [0.972, 0.024], [34.53, 4.39], [0.047, 0.034], 0.724, 15.33, 0.300, { n: 8 }),
      row("Shear X (0.2)",          [0.923, 0.061], [28.25, 7.38], [0.110, 0.076], 0.699, 14.45, 0.339, { n: 8 }),
      row("Shear XY (0.15)",        [0.918, 0.059], [27.58, 7.83], [0.118, 0.076], 0.687, 13.95, 0.365, { n: 8 }),
      row("Shear Y (0.2)",          [0.923, 0.055], [27.61, 6.47], [0.110, 0.073], 0.693, 14.12, 0.348, { n: 8 }),
      row("Random Shear XY (±0.3)", [0.911, 0.046], [24.65, 4.06], [0.143, 0.063], 0.670, 13.89, 0.380, { n: 7 })
    ]
  };

  T.jpeg = {
    id: "tab-jpeg", num: 11, param: "JPEG quality",
    caption: "Baseline: JPEG compression of every training image.",
    rows: [
      row(10, [0.958, 0.024], [33.39, 2.97], [0.070, 0.056], 0.920, 30.08, 0.093),
      row(25, [0.959, 0.023], [32.70, 2.61], [0.058, 0.032], 0.945, 32.61, 0.046),
      row(50, [0.961, 0.025], [32.86, 3.52], [0.054, 0.033], 0.958, 34.63, 0.025),
      row(75, [0.963, 0.026], [32.26, 2.97], [0.055, 0.037], 0.969, 36.96, 0.012)
    ]
  };

  T.mip = {
    id: "tab-mip", num: 12, param: "Patch size (% of image width)",
    caption: "Mip-NeRF 360 (real, unbounded scenes): patch size given as a percentage of the image width, mean ± std across scenes.",
    rows: [
      row("2%",    [0.923, 0.035], [30.57, 1.66], [0.119, 0.039], 0.982, 36.37, 0.008, { pct: 2 }),
      row("6%",    [0.878, 0.104], [25.75, 2.05], [0.164, 0.103], 0.979, 27.44, 0.014, { pct: 6 }),
      row("12.5%", [0.876, 0.076], [21.50, 0.99], [0.161, 0.069], 0.961, 21.10, 0.034, { pct: 12.5 }),
      row("25%",   [0.752, 0.204], [15.58, 1.88], [0.309, 0.286], 0.893, 15.07, 0.110, { pct: 25 })
    ]
  };

  window.PP_TABLES = T;
  window.PP_SCENES = ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"];
  window.PP_VIEWS = [0, 13, 27, 42, 64, 88];
})();
