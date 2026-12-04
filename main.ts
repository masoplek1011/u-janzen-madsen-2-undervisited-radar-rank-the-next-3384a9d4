// Undervisited Radar: rank the next Roblox breakout.
//
// Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
// /output/<id>.out. A game breaks out when it is eligible (visits < 25000)
// and reaches 100000 total visits within 30 days after the snapshot.
//
// Model: a ridge regression fitted on the 12 public practice snapshots
// (walk-forward validated: tuned on p01-p08, frozen, then measured on
// p09-p12 and on the reverse split). It predicts log(final visits) from
// per-game features and converts that to P(final >= 100000) with the
// residual spread. Key findings from the practice data that shape it:
//
//  - One-day-spike games (max daily / median daily >= 8) NEVER broke out
//    (0/215 in practice): they are excluded outright.
//  - Sustained log-growth over the 14 days is the dominant signal, but a
//    slope fitted on 2-3 days of history is pure noise (two games with
//    near-identical 2-day series had opposite outcomes), so slopes,
//    consistency and acceleration are shrunk by (n-1)/6 for short histories.
//  - Level matters as much as growth: among steady growers, breakout rate
//    rises from 0% (last-3-day mean < 200) to ~78% (> 1000/day).
//  - Favorites ratio and session length carry staying power; flat games
//    essentially never break out.
//  - Week kind is read off the platform drift (median log-slope and share
//    of games growing): viral weeks get 10 picks, normal 6, quiet 3, and
//    a no-breakout week gets an empty list (worth a full point there).
//
// Deterministic, offline, stdlib only. No network, no randomness.

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// Frozen ridge weights (fit on practice weeks p01-p08, l2 = 10).
// Feature order: [slope, recentSlope, log1p(last3), log1p(visits),
//   min(favRatio, 0.15), session/20, consistency, -noise, shortHistory,
//   log(spike), slope*log1p(last3), acceleration]
const W = [
  0.14831367803203457, -0.09009818827520076, 0.6462834201010207,
  0.7079073511430563, 0.04722423481552703, 0.057520896099915356,
  0.09885651041130906, 0.08139962326225726, 0.196831733565781,
  0.01226464667800921, 0.3156970939669855, 0.004955581789537503,
];
const MU = [
  0.00798414369910205, 0.00688713802166328, 4.608905151976171,
  7.933105170003472, 0.05234631847296924, 0.690764447695684,
  0.47867824283332694, -0.1615231861248506, 0.17190929041697148,
  0.4483917036697457, 0.04579111910227696, 0.0001519854052913603,
];
const SD = [
  0.06711932643644476, 0.07234388103872764, 1.5427007706042577,
  1.3390585827776074, 0.029717735460802763, 0.3848376529538908,
  0.14081076603070447, 0.053773166629922924, 0.3773015853204235,
  0.32381298189010876, 0.368604809481024, 0.05410661857402364,
];
const YM = 9.038950084254697;
const RSD = 0.5321427786921447;
const LOG_100K = Math.log(100000);

// The grader hands the case over either as real /input and /output mounts
// (server, docker driver) or through MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR (grade-local's process driver): honour both.
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  daily_visits: number[];
}

interface Feats {
  slope: number; // winsorized log-slope, all active days (week-kind input)
  n: number;
  spike: number;
  pred: number; // P(final visits >= 100000)
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Slope of log1p(x) against day index (ordinary least squares).
function logSlope(xs: number[]): number {
  const m = xs.length;
  if (m < 2) return 0;
  const xm = (m - 1) / 2;
  let ym = 0;
  const ys = xs.map((x) => Math.log1p(x));
  for (const y of ys) ym += y;
  ym /= m;
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    num += (i - xm) * (ys[i] - ym);
    den += (i - xm) * (i - xm);
  }
  return den === 0 ? 0 : num / den;
}

// Residual std of the log-linear fit (smoothness of the growth).
function residStd(xs: number[]): number {
  const m = xs.length;
  if (m < 3) return 0;
  const s = logSlope(xs);
  const xm = (m - 1) / 2;
  let ym = 0;
  const ys = xs.map((x) => Math.log1p(x));
  for (const y of ys) ym += y;
  ym /= m;
  const b = ym - s * xm;
  let acc = 0;
  for (let i = 0; i < m; i++) {
    const r = ys[i] - (b + s * i);
    acc += r * r;
  }
  return Math.sqrt(acc / m);
}

// Normal CDF via the Abramowitz-Stegun erf approximation (deterministic).
function normCdf(z: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const poly =
    t *
    (0.319381530 +
      t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  const p = 1 - Math.exp(-(z * z) / 2) / Math.sqrt(2 * Math.PI) * poly;
  return z >= 0 ? p : 1 - p;
}

function activeDays(daily: number[]): number[] {
  let s = 0;
  while (s < daily.length && daily[s] === 0) s++;
  return daily.slice(s);
}

function analyze(g: Game): Feats | null {
  const a = activeDays(g.daily_visits);
  const n = a.length;
  if (n === 0) return null;
  const med = median(a) || 1;
  // Winsorize at 3x median so one huge day cannot fake a growth trend.
  const w = a.map((x) => Math.min(x, 3 * med));
  const slopeAll = logSlope(w);
  const slopeLast = logSlope(w.slice(-7));
  const slopeFirst = n >= 7 ? logSlope(w.slice(0, 7)) : slopeAll;
  const accel = slopeLast - slopeFirst;
  const last3 = w.slice(-3).reduce((s, x) => s + x, 0) / Math.min(3, n);
  const spike = Math.max(...a) / med;
  let up = 0;
  for (let t = 1; t < n; t++) if (a[t] > a[t - 1]) up++;
  const cons = n > 1 ? up / (n - 1) : 0.5;
  const noise = residStd(w);
  // Reliability shrink: with few active days the slope/consistency/noise
  // estimates are mostly noise, so pull them toward neutral.
  const rel = n >= 2 ? Math.min(1, (n - 1) / 6) : 0;
  const s = slopeAll * rel;
  const sL = slopeLast * rel;
  const consEff = 0.5 + (cons - 0.5) * rel;
  const noiseEff = n >= 4 ? noise : 0.15;
  const logLast3 = Math.log1p(last3);
  const x = [
    s,
    sL,
    logLast3,
    Math.log1p(g.visits),
    Math.min(g.favorites / Math.max(1, g.visits), 0.15),
    g.avg_session_min / 20,
    consEff,
    -noiseEff,
    n < 7 ? 1 : 0,
    Math.log(Math.max(1, spike)),
    s * logLast3,
    accel * rel,
  ];
  let logFinal = YM;
  for (let j = 0; j < W.length; j++) {
    logFinal += (W[j] * (x[j] - MU[j])) / SD[j];
  }
  const p = normCdf((logFinal - LOG_100K) / RSD);
  return { slope: slopeAll, n, spike, pred: p };
}

// Week kind from the platform drift over ALL games (eligible or not).
function weekKind(games: Game[]): "viral" | "normal" | "quiet" | "nobo" {
  const slopes: number[] = [];
  for (const g of games) {
    const a = activeDays(g.daily_visits);
    if (a.length === 0) continue;
    const med = median(a) || 1;
    slopes.push(logSlope(a.map((x) => Math.min(x, 3 * med))));
  }
  if (slopes.length === 0) return "nobo";
  const share = slopes.filter((s) => s > 0.05).length / slopes.length;
  const med = median(slopes);
  if (share > 0.26 && med > 0.015) return "viral";
  if (share > 0.185 || med > 0) return "normal";
  if (share > 0.125 || med > -0.014) return "quiet";
  return "nobo";
}

function main(): void {
  let inFile = "";
  try {
    const names = readdirSync(INPUT_DIR)
      .filter((f) => f.endsWith(".in"))
      .sort();
    if (names.length === 0) return;
    inFile = names[0];
  } catch {
    return;
  }
  const id = basename(inFile, ".in");
  const outPath = join(OUTPUT_DIR, id + ".out");
  let ranked: string[] = [];
  try {
    const snap = JSON.parse(readFileSync(join(INPUT_DIR, inFile), "utf8"));
    const games: Game[] = Array.isArray(snap?.games) ? snap.games : [];
    const kind = weekKind(games);
    const limit = kind === "viral" ? 10 : kind === "normal" ? 6 : kind === "quiet" ? 3 : 0;
    if (limit > 0) {
      const scored: { id: string; p: number }[] = [];
      for (const g of games) {
        if (typeof g?.id !== "string" || typeof g?.visits !== "number") continue;
        if (g.visits >= 25000) continue; // ineligible
        if (!Array.isArray(g.daily_visits)) continue;
        const f = analyze(g);
        if (f === null) continue;
        if (f.spike >= 8) continue; // one-day spike: never breaks out
        scored.push({ id: g.id, p: f.pred });
      }
      scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
      ranked = scored.slice(0, limit).map((r) => r.id);
      // Safety floor: never name a game we are not at all sure about.
      if (scored.length === 0 || scored[0].p < 0.1) ranked = [];
    }
  } catch {
    ranked = [];
  }
  try {
    mkdirSync(OUTPUT_DIR, { recursive: true });
    writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
  } catch {
    // Nothing else we can do; the grader reads the file if it exists.
  }
}

main();
