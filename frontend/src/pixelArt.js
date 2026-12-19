/*
 * pixelArt.js
 * -----------------------------------------------------------------------------
 * Procedural pixel art for the Goodminton upload page.
 *
 * Every sprite is drawn into a tiny grid (one array entry = one art pixel), turned
 * into a PNG data URL through a canvas, and then scaled up in CSS with
 * `image-rendering: pixelated` so the edges stay razor sharp at any size.
 *
 * No image files are needed. Call getPixelArt() once; the result is cached.
 */

const SQ2 = Math.SQRT2;
const mod = (n, m) => ((n % m) + m) % m;

/* ------------------------------------------------------------------ helpers */

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createGrid(w, h) {
  return { w, h, px: new Array(w * h).fill(null) };
}

const inside = (g, x, y) => x >= 0 && y >= 0 && x < g.w && y < g.h;

export function gridToDataURL(grid) {
  if (typeof document === "undefined") return "";
  const canvas = document.createElement("canvas");
  canvas.width = grid.w;
  canvas.height = grid.h;
  const ctx = canvas.getContext("2d");
  grid.px.forEach((color, i) => {
    if (!color) return;
    ctx.fillStyle = color;
    ctx.fillRect(i % grid.w, Math.floor(i / grid.w), 1, 1);
  });
  return canvas.toDataURL("image/png");
}

/* ------------------------------------------------------------------ palette */

const C = {
  outline: "#0d1530",
  pink: "#ff4d7a",
  pinkLight: "#ff9db6",
  pinkDark: "#c42d58",
  string: "#e8f6ff",
  shaft: "#dfe8f5",
  shaftDark: "#aebfd9",
  gripA: "#3fe0ff",
  gripB: "#1a9cc4",
  feather: "#ffffff",
  featherShade: "#d7e4f6",
  rib: "#a9bfdc",
  rim: "#3fe0ff",
  cork: "#f6c98f",
  corkShade: "#d99a5b",
  corkLight: "#ffe9c4",
};

/* ------------------------------------------- hero: racket + shuttlecock ---- */

export function makeHero() {
  const W = 70;
  const H = 68;
  const g = createGrid(W, H);
  const solid = new Array(W * H).fill(false);

  const put = (x, y, color, isSolid = true) => {
    if (!inside(g, x, y)) return;
    g.px[y * W + x] = color;
    solid[y * W + x] = isSolid;
  };

  /* ---- racket: tilted exactly 45deg so every line is a clean pixel diagonal */
  const cx = 48;
  const cy = 28;
  const A = 15; // half-length of the head along the racket axis
  const B = 11; // half-width of the head
  const shaftEnd = -A - 15;
  const gripEnd = -A - 31;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const dx = x - cx;
      const dy = y - cy;
      const t = dx - dy;
      const s = dx + dy;
      const u = t / SQ2; // along the racket (+ = towards the head tip)
      const v = s / SQ2; // across the racket
      const r = Math.hypot(u / A, v / B);

      if (r <= 1 && r >= 0.78) {
        // frame, lit from the upper left
        let c = C.pink;
        if (r > 0.9) c = v < 0 ? C.pinkLight : C.pinkDark;
        put(x, y, c);
      } else if (r < 0.78) {
        // strings
        if (mod(t, 4) === 0 || mod(s, 4) === 0) put(x, y, C.string, false);
      } else {
        // throat (the "Y" under the head)
        const hw = 5.2 * Math.min(1, Math.max(0, (u + A + 9) / 10));
        if (u < 0 && u >= -A - 9 && hw > 0.3 && Math.abs(Math.abs(v) - hw) < 0.75) {
          put(x, y, C.pink);
        }
        // shaft
        if (u < 0 && u >= shaftEnd && Math.abs(s) <= 1) {
          put(x, y, s < 0 ? C.shaft : s > 0 ? C.shaftDark : C.shaft);
        }
        // grip with stripes
        if (u < shaftEnd && u >= gripEnd && Math.abs(s) <= 2) {
          const stripe = mod(Math.floor(-u / 2.2), 2);
          put(x, y, stripe ? C.gripA : C.gripB);
        }
        // end cap
        if (u < gripEnd + 3.5 && u >= gripEnd && Math.abs(s) <= 3) {
          put(x, y, C.pink);
        }
      }
    }
  }

  /* ---- shuttlecock, cork pointing down-right towards the racket ---------- */
  const sx = 19;
  const sy = 18;
  const R = 4.5; // cork radius
  const ac = 7; // cork centre along the axis
  const fl = 16; // feather length
  const hwEnd = 9.5; // half-width at the open end of the skirt

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const dx = x - sx;
      const dy = y - sy;
      const a = (dx + dy) / SQ2; // + = towards the cork
      const b = (dx - dy) / SQ2;

      if (a >= ac && Math.hypot(a - ac, b) <= R) {
        let c = C.cork;
        if (a - ac > 2.6) c = C.corkShade;
        else if (a - ac < 1.6 && b < 0) c = C.corkLight;
        put(x, y, c);
      } else if (a >= ac - 1.6 && a < ac && Math.abs(b) <= R + 0.2) {
        put(x, y, C.pink); // band between cork and feathers
      } else if (a < ac - 1.6 && a >= ac - 1.6 - fl) {
        const k = (ac - 1.6 - a) / fl; // 0 at the cork, 1 at the open end
        const hw = R + 0.2 + k * (hwEnd - R - 0.2);
        if (Math.abs(b) <= hw) {
          const ratio = b / hw;
          const rib = Math.abs(ratio - Math.round(ratio * 3) / 3) * hw < 0.55;
          let c = b < 0 ? C.featherShade : C.feather;
          if (rib) c = C.rib;
          if (k > 0.3 && k < 0.4) c = C.rib; // binding thread
          if (k > 0.9) c = C.rim;
          put(x, y, c);
        }
      }
    }
  }

  /* ---- outline everything solid ------------------------------------------ */
  const mark = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (solid[y * W + x]) continue;
      const near =
        (x > 0 && solid[y * W + x - 1]) ||
        (x < W - 1 && solid[y * W + x + 1]) ||
        (y > 0 && solid[(y - 1) * W + x]) ||
        (y < H - 1 && solid[(y + 1) * W + x]);
      if (near) mark.push(y * W + x);
    }
  }
  mark.forEach((i) => {
    g.px[i] = C.outline;
  });

  return g;
}

/* ------------------------------------------------------------------- sun -- */

export function makeSun() {
  const N = 26;
  const c = (N - 1) / 2;
  const g = createGrid(N, N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const d = Math.hypot(x - c, y - c);
      if (d > 12) continue;
      let col = "#ffd75a";
      if (d > 10.6) col = "#ffb83d";
      else if (d < 6) col = "#fff4b0";
      else if (x + y < N * 0.75 && d < 9) col = "#ffe98a";
      g.px[y * N + x] = col;
    }
  }
  return g;
}

/* ---------------------------------------------------------- upload arrow -- */

export function makeArrow() {
  const rows = [
    "....#....",
    "...###...",
    "..#####..",
    ".#######.",
    "....#....",
    "....#....",
    "....#....",
    ".........",
    "#.......#",
    "#.......#",
    "#########",
  ];
  const g = createGrid(9, rows.length);
  rows.forEach((row, y) => {
    [...row].forEach((ch, x) => {
      if (ch === "#") g.px[y * 9 + x] = "#3fe0ff";
    });
  });
  return g;
}

/* ---------------------------------------------------------------- clouds -- */

export function makeCloud(w, h, seed) {
  const rand = mulberry32(seed);
  const g = createGrid(w, h);
  const baseY = h - 1;
  const n = Math.max(3, Math.round(w / 11));
  const blobs = [];
  for (let i = 0; i < n; i++) {
    const k = (i + 0.5) / n;
    const bell = Math.sin(Math.PI * k);
    const ry = h * (0.18 + 0.28 * bell) + rand() * 1.5;
    const rx = ry * (1.25 + rand() * 0.3);
    blobs.push({ cx: 3 + k * (w - 6), cy: baseY - ry * 0.35, rx, ry });
  }
  for (let y = 0; y <= baseY; y++) {
    for (let x = 0; x < w; x++) {
      const hit = blobs.some((b) => {
        const ddx = (x - b.cx) / b.rx;
        const ddy = (y - b.cy) / b.ry;
        return ddx * ddx + ddy * ddy <= 1;
      });
      if (!hit) continue;
      let col = "#ffffff";
      if (y === baseY) col = "#a7d2ef";
      else if (y === baseY - 1) col = "#c5e3f8";
      else if (y === baseY - 2) col = "#ddf0fc";
      else if (rand() < 0.05) col = "#eef8ff";
      g.px[y * w + x] = col;
    }
  }
  return g;
}

/* ---------------------------------------------------- bushes / grass strip -- */

/**
 * One horizontally tileable strip of rounded bushes. Blobs wrap around the
 * left/right edge so repeating the image has no visible seam.
 */
export function makeBushes(opts) {
  const {
    w,
    h,
    seed,
    count,
    topMin,
    topMax,
    ryMin,
    ryMax,
    colors,
    blades = 0,
    flowers = null,
  } = opts;

  const rand = mulberry32(seed);
  const blobs = [];
  const step = w / count;
  for (let i = 0; i < count; i++) {
    const ry = ryMin + rand() * (ryMax - ryMin);
    const rx = ry * (1.3 + rand() * 0.35);
    const cx = i * step + step / 2 + (rand() - 0.5) * step * 0.6;
    const cy = topMin + rand() * (topMax - topMin) + ry;
    blobs.push({ cx, cy, rx, ry });
  }
  const floorY = topMax + ryMax;

  const filled = (x, y) => {
    if (y < 0 || y >= h) return false;
    if (y >= floorY) return true;
    for (const b of blobs) {
      for (let k = -1; k <= 1; k++) {
        const ddx = (x - (b.cx + k * w)) / b.rx;
        const ddy = (y - b.cy) / b.ry;
        if (ddx * ddx + ddy * ddy <= 1) return true;
      }
    }
    return false;
  };

  const g = createGrid(w, h);
  const depth = new Array(w * h).fill(0);

  for (let x = 0; x < w; x++) {
    let d = 0;
    for (let y = 0; y < h; y++) {
      if (!filled(x, y)) {
        d = 0;
        continue;
      }
      depth[y * w + x] = d;
      const side = !filled(x - 1, y) || !filled(x + 1, y);
      const roll = rand();
      let c;
      if (d === 0 || side) c = colors.outline;
      else if (d <= 2) c = colors.light;
      else if (d <= 6) c = colors.mid;
      else c = colors.dark;

      if (c !== colors.outline) {
        if (d >= 3 && roll < 0.07) c = colors.light;
        else if (d >= 2 && roll > 0.9) c = colors.dark;
        if (y >= h * 0.78) c = colors.dark;
      }
      g.px[y * w + x] = c;
      d++;
    }
  }

  // grass blades poking up from the silhouette
  if (blades > 0) {
    for (let x = 0; x < w; x++) {
      let top = 0;
      while (top < h && !filled(x, top)) top++;
      if (top >= h || top < 3) continue;
      if (rand() < blades) {
        g.px[(top - 1) * w + x] = colors.light;
        if (rand() < 0.5) g.px[(top - 2) * w + x] = colors.light;
      }
    }
  }

  // little flowers
  if (flowers) {
    let placed = 0;
    let tries = 0;
    while (placed < flowers.count && tries < 500) {
      tries++;
      const x = 3 + Math.floor(rand() * (w - 6));
      const y = 5 + Math.floor(rand() * (h - 9));
      const shape = [
        [0, 0],
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
      ];
      if (!shape.every(([ox, oy]) => depth[(y + oy) * w + x + ox] >= 3)) continue;
      const style = flowers.styles[placed % flowers.styles.length];
      shape.forEach(([ox, oy], i) => {
        g.px[(y + oy) * w + x + ox] = i === 0 ? style.center : style.petal;
      });
      placed++;
    }
  }

  return g;
}

export const makeBushBack = () =>
  makeBushes({
    w: 192,
    h: 30,
    seed: 7,
    count: 11,
    topMin: 2,
    topMax: 8,
    ryMin: 6,
    ryMax: 10,
    blades: 0.1,
    colors: {
      outline: "#0a3524",
      light: "#2e8f5a",
      mid: "#1e7048",
      dark: "#135238",
    },
  });

export const makeBushFront = () =>
  makeBushes({
    w: 160,
    h: 20,
    seed: 21,
    count: 9,
    topMin: 2,
    topMax: 6,
    ryMin: 5,
    ryMax: 8,
    blades: 0.3,
    colors: {
      outline: "#0e4a28",
      light: "#a6ea63",
      mid: "#52c24b",
      dark: "#2c8c3f",
    },
    flowers: {
      count: 8,
      styles: [
        { petal: "#ff6b9a", center: "#ffe45e" },
        { petal: "#ffffff", center: "#ffe45e" },
        { petal: "#ffe45e", center: "#ff8a3d" },
      ],
    },
  });

/* -------------------------------------------- Marina Bay Sands + rocket --- */

function applyOutline(g, solid, color) {
  const { w, h } = g;
  const mark = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (solid[y * w + x]) continue;
      const near =
        (x > 0 && solid[y * w + x - 1]) ||
        (x < w - 1 && solid[y * w + x + 1]) ||
        (y > 0 && solid[(y - 1) * w + x]) ||
        (y < h - 1 && solid[(y + 1) * w + x]);
      if (near) mark.push(y * w + x);
    }
  }
  mark.forEach((i) => {
    g.px[i] = color;
  });
}

/** The three leaning towers (without the SkyPark on top). */
export function makeMBSTowers() {
  const W = 34;
  const H = 36;
  const g = createGrid(W, H);
  const solid = new Array(W * H).fill(false);
  const towers = [
    { x0: 1, lean: 2 },
    { x0: 13, lean: 0 },
    { x0: 25, lean: -2 },
  ];
  const wall = { light: "#f4f8fd", mid: "#d4e2f2", dark: "#9fb7d3" };
  const floor = { light: "#b9cde4", mid: "#8fb0d4", dark: "#6f8fb5" };
  const TH = 34;

  towers.forEach((t) => {
    for (let y = 0; y < TH; y++) {
      const shift = Math.round(t.lean * (1 - y / (TH - 1)));
      const left = t.x0 + shift;
      const isFloor = mod(y, 3) === 1 && y > 3;
      for (let i = 0; i < 8; i++) {
        const zone = i < 2 ? "light" : i < 5 ? "mid" : "dark";
        const x = left + i;
        const yy = y + 1;
        g.px[yy * W + x] = (isFloor ? floor : wall)[zone];
        solid[yy * W + x] = true;
      }
    }
  });

  applyOutline(g, solid, C.outline);
  return g;
}

/** The SkyPark: a long ship-shaped deck with trees and a pool. */
export function makeMBSBoat() {
  const iw = 36;
  const ih = 6;
  const W = iw + 2;
  const H = ih + 2;
  const g = createGrid(W, H);
  const solid = new Array(W * H).fill(false);
  const put = (x, y, c) => {
    g.px[(y + 1) * W + x + 1] = c;
    solid[(y + 1) * W + x + 1] = true;
  };

  // trees
  for (let x = 4; x <= 31; x++) if (mod(x, 4) < 2) put(x, 0, "#2f9a55");
  // up-turned tips
  put(0, 0, "#f2f6fb");
  put(iw - 1, 0, "#f2f6fb");
  // garden
  for (let x = 2; x <= iw - 3; x++) put(x, 1, mod(x, 2) ? "#3fbf67" : "#2a8f4c");
  put(0, 1, "#d4deec");
  put(1, 1, "#d4deec");
  put(iw - 2, 1, "#d4deec");
  put(iw - 1, 1, "#d4deec");
  // deck + pool
  for (let x = 0; x < iw; x++) put(x, 2, x >= 12 && x <= 23 ? "#3fe0ff" : "#f2f6fb");
  // hull
  for (let x = 1; x <= iw - 2; x++) put(x, 3, "#d4deec");
  for (let x = 3; x <= iw - 4; x++) put(x, 4, "#b9c8dc");
  for (let x = 7; x <= iw - 8; x++) put(x, 5, "#8ea3be");

  applyOutline(g, solid, C.outline);
  return g;
}

/** Thruster that grows out of the boat's right end (horizontal, nozzle to the right). */
export function makeBoatEngine() {
  const iw = 9;
  const ih = 7;
  const W = iw + 2;
  const H = ih + 2;
  const g = createGrid(W, H);
  const solid = new Array(W * H).fill(false);
  const put = (x, y, c) => {
    g.px[(y + 1) * W + x + 1] = c;
    solid[(y + 1) * W + x + 1] = true;
  };

  // mounting collar
  for (let y = 1; y <= 5; y++) {
    put(0, y, "#4c5a78");
    put(1, y, "#5f6f8e");
  }
  // combustion chamber
  for (let x = 2; x <= 4; x++) {
    for (let y = 2; y <= 4; y++) put(x, y, y === 2 ? "#dfe9f5" : y === 3 ? "#b9c8dc" : "#8ea3be");
  }
  // bell
  for (let x = 5; x <= 8; x++) {
    const top = x <= 6 ? 1 : 0;
    const bottom = x <= 6 ? 5 : 6;
    for (let y = top; y <= bottom; y++) {
      let c = "#a9bfdc";
      if (y === top) c = "#dfe9f5";
      if (y === bottom) c = "#7f8da8";
      if (x === 8 && y >= 2 && y <= 4) c = "#1d2744"; // nozzle opening
      put(x, y, c);
    }
  }

  applyOutline(g, solid, C.outline);
  return g;
}

/** Horizontal exhaust flame, pointing right. Two frames of the same size. */
export function makeThrust(frame) {
  const W = 16;
  const H = 9;
  const cy = 4;
  const g = createGrid(W, H);
  const len = frame === 0 ? 16 : 11;
  for (let x = 0; x < len; x++) {
    const t = x / (len - 1);
    const hw = Math.round(3.2 * (1 - t));
    for (let dy = -hw; dy <= hw; dy++) g.px[(cy + dy) * W + x] = "#ff7a2f";
    if (x < len * 0.65) {
      const core = Math.max(0, Math.round(1.6 * (1 - t * 1.3)));
      for (let dy = -core; dy <= core; dy++) g.px[(cy + dy) * W + x] = "#ffc83d";
      if (x < len * 0.3) g.px[cy * W + x] = "#fff3b0";
    }
  }
  return g;
}

/* -------------------------------------------------------------- public API -- */

let cache = null;

export function getPixelArt() {
  if (cache) return cache;
  const pack = (grid) => ({ src: gridToDataURL(grid), w: grid.w, h: grid.h });
  cache = {
    hero: pack(makeHero()),
    sun: pack(makeSun()),
    arrow: pack(makeArrow()),
    clouds: [pack(makeCloud(46, 16, 3)), pack(makeCloud(32, 12, 7)), pack(makeCloud(60, 20, 11))],
    bushBack: pack(makeBushBack()),
    bushFront: pack(makeBushFront()),
    mbsTowers: pack(makeMBSTowers()),
    mbsBoat: pack(makeMBSBoat()),
    engine: pack(makeBoatEngine()),
    thrustA: pack(makeThrust(0)),
    thrustB: pack(makeThrust(1)),
  };
  return cache;
}