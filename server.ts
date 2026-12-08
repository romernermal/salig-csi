import express, { type Request, type Response, type NextFunction } from "express";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = process.env.HOST || "0.0.0.0";

const UI_FILE = path.join(__dirname, "csi_dashboard_ui.html");
const MOBILE_FILE = path.join(__dirname, "mobile_app.html");
const VIEWER_FILE = path.join(__dirname, "csi_viewer_ui.html");
const PRESENT_FILE = path.join(__dirname, "WiFi_CSI_Fall_Detection_Presentation.html");
const PRESENT_REMOTE_FILE = path.join(__dirname, "present_remote.html");
const SETTINGS_FILE = path.join(__dirname, "captures", "settings.json");
const STAT_CAL_FILE = path.join(__dirname, "stat_calibration.json");

const CAL_SECS = 15;
const LIVE_BUF = 150;
const LIVE_HZ = 10;
const RF_HZ = 5;
const MOBILE_HZ = 5;
const RF_HOLD = 4.0;
const SIM_SECS_DEFAULT = 10.0;
const WF_DEPTH = 300;
const WF_SUBCARRIERS = 52;
const WF_DB_LO = 6.0;
const WF_DB_HI = 36.0;
const MOBILE_EVENTS_MAX = 40;
const STREAM_CAP = 16;
const MOBILE_CAP = 16;

interface ShowFlags {
  mean: boolean;
  max: boolean;
  fast: boolean;
  amp: boolean;
  thr: boolean;
  base: boolean;
  packet: boolean;
  [key: string]: boolean;
}

interface Settings {
  threshold: number;
  thr_fast: number;
  use_mean: boolean;
  use_fast: boolean;
  automark: boolean;
  use_statfall: boolean;
  fall_thr: number;
  location: string;
  rate: number;
  label: string;
  timer: string;
  preroll: string;
  show: ShowFlags;
}

interface CaptureEntry {
  name: string;
  mtime: number;
  note: string;
  packets: number;
  mean: number[];
  max: number[];
  fast: number[];
  amp: number[];
  delta: number[];
  spans: [string, number, number | null][];
  wfRows: number[][];
}

interface MobileAck {
  contact_name: string;
  phone: string;
  time: string;
  ts: number;
}

interface MobileEvent {
  id: number;
  time: string;
  ts: number;
  prob: number;
  location: string;
  ack: MobileAck | null;
}

function num(v: unknown, fallback: number): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function intVal(v: unknown, fallback: number): number {
  const n = Math.trunc(Number(v));
  return Number.isFinite(n) ? n : fallback;
}

function monoNow(): number {
  return performance.now() / 1000;
}

function nowHMS(): string {
  const d = new Date();
  const pad = (x: number) => String(x).padStart(2, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function stampSlug(): string {
  const d = new Date();
  const pad = (x: number) => String(x).padStart(2, "0");
  return (
    `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_` +
    `${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`
  );
}

function loadInitialSettings(): Settings {
  const defaults: Settings = {
    threshold: 3.0,
    thr_fast: 12.0,
    use_mean: true,
    use_fast: true,
    automark: false,
    use_statfall: false,
    fall_thr: 0.5,
    location: "Room 1",
    rate: 10,
    label: "walk",
    timer: "15",
    preroll: "5",
    show: {
      mean: true,
      max: true,
      fast: true,
      amp: true,
      thr: true,
      base: true,
      packet: false,
    },
  };
  try {
    if (fs.existsSync(SETTINGS_FILE)) {
      const raw = JSON.parse(fs.readFileSync(SETTINGS_FILE, "utf-8"));
      Object.assign(defaults, raw);
      defaults.use_statfall = false;
      defaults.show = { ...defaults.show, ...(raw.show || {}) };
    }
  } catch {
    // keep defaults
  }
  return defaults;
}

const cfg: Settings = loadInitialSettings();

let statProfileCache: Record<string, unknown> | null = null;
try {
  if (fs.existsSync(STAT_CAL_FILE)) {
    statProfileCache = JSON.parse(fs.readFileSync(STAT_CAL_FILE, "utf-8"));
  }
} catch {
  statProfileCache = null;
}

// ---------------- In-memory capture library ----------------
const captures = new Map<string, CaptureEntry>();
let baselineCaptureName: string | null = null;

function generateSyntheticSeries(
  packets: number,
  mode: "baseline" | "walk" | "fall" | "calib"
): Omit<CaptureEntry, "name" | "mtime" | "note"> {
  const mean: number[] = [];
  const max: number[] = [];
  const fast: number[] = [];
  const amp: number[] = [];
  const delta: number[] = [];
  const wfRows: number[][] = [];
  const spans: [string, number, number | null][] = [];

  for (let i = 0; i < packets; i++) {
    const t = i / 72;
    let baseMean = 1.45 + 0.25 * Math.sin(t * 2.1) + (Math.random() - 0.5) * 0.35;
    let baseAmp = 8.0 + Math.sin(t * 1.4) * 1.5 + Math.random() * 1.5;

    if (mode === "walk") {
      const burst = Math.sin(t * 1.7) > 0.15 ? 2.4 + Math.sin(t * 6.0) * 0.9 : 0.2;
      baseMean += burst;
      baseAmp += burst * 4.0;
    } else if (mode === "fall") {
      const dist = Math.abs(t - 5.2);
      if (dist < 1.1) {
        const impulse = Math.exp(-((dist * 2.2) ** 2)) * 9.5;
        baseMean += impulse;
        baseAmp += impulse * 5.2;
      } else if (t > 6.3) {
        baseMean = 1.35 + (Math.random() - 0.5) * 0.22;
      }
    }

    const mVal = Math.max(0.15, baseMean);
    const xVal = mVal * (1.8 + Math.random() * 1.2);
    const fVal = mVal * (1.35 + Math.random() * 0.8);
    const aVal = Math.max(1.0, baseAmp);
    const dVal = Math.max(0.1, 0.4 + mVal * 0.35 + Math.random() * 0.6);

    mean.push(Number(mVal.toFixed(3)));
    max.push(Number(xVal.toFixed(3)));
    fast.push(Number(fVal.toFixed(3)));
    amp.push(Number(aVal.toFixed(2)));
    delta.push(Number(dVal.toFixed(2)));

    const row: number[] = [];
    for (let s = 0; s < WF_SUBCARRIERS; s++) {
      const notch = Math.sin((s / WF_SUBCARRIERS) * Math.PI * 3 + t * 0.6) * 28;
      const energy = 140 + notch + Math.min(80, mVal * 6) + (Math.random() - 0.5) * 18;
      row.push(Math.max(0, Math.min(255, Math.round(energy))));
    }
    wfRows.push(row);
  }

  if (mode === "walk") {
    spans.push(["walk", Math.floor(packets * 0.25), Math.floor(packets * 0.72)]);
  } else if (mode === "fall") {
    spans.push(["fall", Math.floor(packets * 0.42), Math.floor(packets * 0.62)]);
  }

  return { packets, mean, max, fast, amp, delta, spans, wfRows };
}

function seedCaptures(): void {
  const nowSec = Date.now() / 1000;
  const baseData = generateSyntheticSeries(950, "baseline");
  captures.set("baseline_quiet_room.log", {
    name: "baseline_quiet_room.log",
    mtime: nowSec - 3600,
    note: "Empty room baseline reference",
    ...baseData,
  });
  baselineCaptureName = "baseline_quiet_room.log";

  const walkData = generateSyntheticSeries(1050, "walk");
  captures.set("walk_sample_20261027.log", {
    name: "walk_sample_20261027.log",
    mtime: nowSec - 1800,
    note: "Walking across TX-RX line of sight",
    ...walkData,
  });

  const fallData = generateSyntheticSeries(1080, "fall");
  captures.set("fall_sample_20261027.log", {
    name: "fall_sample_20261027.log",
    mtime: nowSec - 900,
    note: "Simulated fall event with post-impact stillness",
    ...fallData,
  });
}

seedCaptures();

// ---------------- Live Link & Recording State ----------------
const PORT_INFO = [
  {
    device: "sim-esp32",
    esp: true,
    label: "sim-esp32  [ESP32-S3 · Live CSI Stream]",
  },
];

let connected = false;
let activePort: string | null = null;
let paused = false;
let chartsOn = true;
let packets = 0;
let currentRssi = -41;
let currentRate = 0.0;
let cmdSeq = 0;
let appliedSeq = 0;
let lastErr: string | null = null;

const stalls: string[] = [];
function slog(msg: string): void {
  const line = `${new Date().toISOString().replace("T", " ").slice(0, 19)} ${msg}`;
  stalls.push(line);
  if (stalls.length > 60) stalls.shift();
}

const liveBuf = {
  mean: [] as number[],
  max: [] as number[],
  fast: [] as number[],
  amp: [] as number[],
  packet: [] as number[],
};

const wfIdx: number[] = Array.from({ length: WF_SUBCARRIERS }, (_, i) => i + 6);
const wfRows: number[][] = [];

let motionActive = false;
let markOpen: number | null = null;
let markOpenMono: number | null = null;
let markOpenLabel: string | null = null;
let liveSpans: [number, number | null][] = [];

interface PendingRec {
  atMono: number;
  port: string;
  label: string;
  secs: number;
  note: string;
}

interface ActiveRec {
  file: string;
  label: string;
  note: string;
  t0Mono: number;
  t1Mono: number | null;
  startPkt: number;
  mean: number[];
  max: number[];
  fast: number[];
  amp: number[];
  delta: number[];
  wfRows: number[][];
  spans: [string, number, number | null][];
}

let pendingRec: PendingRec | null = null;
let activeRec: ActiveRec | null = null;

interface CalState {
  t0: number;
  path: string;
  samples: number[];
  fastSamples: number[];
}

interface CalResult {
  prop?: number;
  prop_fast?: number;
  n?: number;
  path?: string;
  error?: string;
}

let calState: CalState | null = null;
let calResult: CalResult | null = null;

// ---------------- RF Fall Detection State ----------------
const rfState = {
  prob: 0.04,
  alarm_prob: 0.0,
  peak: 0.8,
  ready: false,
  until: 0.0,
  sim_until: 0.0,
  sim_t0: 0.0,
  sim_peak: 0.92,
};
let globalMuteAlarms = false;
let rfCalRunning = false;

// ---------------- Mobile Dispatch State ----------------
const mobileState = {
  seq: 0,
  alarm: false,
  fall_time: null as string | null,
  fall_ts: null as number | null,
  alarm_prob: 0.0,
  events: [] as MobileEvent[],
  ack: null as MobileAck | null,
};

// ---------------- Presentation Remote State ----------------
const presentState = {
  seq: 0,
  cmds: [] as { seq: number; delta: number }[],
};

// ---------------- SSE Client Registries ----------------
interface StreamClient {
  res: Response;
  intervalMs: number;
  lastLiveSent: number;
  lastStatusSent: number;
}

const streamClients = new Set<StreamClient>();
const mobileClients = new Set<Response>();

function sseChunk(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

function simProb(el: number, peak: number): number {
  let p: number;
  if (el < 0.8) {
    p = 0.03 + (Math.random() - 0.5) * 0.04;
  } else if (el < 2.2) {
    const x = (el - 0.8) / 1.4;
    p = 0.05 + (peak - 0.05) / (1.0 + Math.exp(-8.0 * (x - 0.5)));
  } else if (el < 6.0) {
    p = peak + (Math.random() - 0.5) * 0.02;
  } else {
    p = 0.03 + (peak - 0.03) * Math.exp(-2.2 * (el - 6.0));
  }
  return Math.min(0.99, Math.max(0.0, p));
}

function fallPayload() {
  const now = monoNow();
  const sim = now < rfState.sim_until;
  let p = rfState.prob;
  let peak = rfState.peak;
  if (sim) {
    p = simProb(now - rfState.sim_t0, rfState.sim_peak);
    peak = p > 0.4 ? 4.8 + p * 3.0 : 1.2;
    if (p > num(cfg.fall_thr, 0.5)) {
      rfState.until = Math.max(rfState.until, now + RF_HOLD);
      rfState.alarm_prob = p;
    }
  }
  const alarm = now < rfState.until && !globalMuteAlarms;
  return {
    prob: Number(p.toFixed(3)),
    alarm_prob: Number(rfState.alarm_prob.toFixed(3)),
    alarm,
    muted: globalMuteAlarms,
    sim,
    ready: rfState.ready,
    peak: Number(peak.toFixed(2)),
    thr: Number(num(cfg.fall_thr, 0.5).toFixed(2)),
    model: true,
    err: null as string | null,
  };
}

function mobileSnapshot(fp = fallPayload()) {
  return {
    prob: fp.prob,
    alarm: fp.alarm,
    alarm_prob: fp.alarm_prob,
    thr: fp.thr,
    sim: fp.sim,
    ready: fp.ready,
    model: fp.model,
    err: fp.err,
    fall_time: mobileState.fall_time,
    fall_ts: mobileState.fall_ts,
    event_id: mobileState.seq,
    location: cfg.location || "Room 1",
    ack: mobileState.ack ? { ...mobileState.ack } : null,
    events: mobileState.events.map((e) => ({
      ...e,
      ack: e.ack ? { ...e.ack } : null,
    })),
    server_time: nowHMS(),
  };
}

function getBaselineMean(): number | null {
  if (!baselineCaptureName) return null;
  const entry = captures.get(baselineCaptureName);
  if (!entry || entry.mean.length === 0) return null;
  const sum = entry.mean.reduce((a, b) => a + b, 0);
  return Number((sum / entry.mean.length).toFixed(3));
}

function livePayload() {
  const spans: [number, number | null][] = liveSpans.map(([a, b]) => [a, b]);
  if (markOpen !== null) {
    spans.push([markOpen, packets]);
  }
  return {
    mean: liveBuf.mean,
    max: liveBuf.max,
    fast: liveBuf.fast,
    amp: liveBuf.amp,
    packet: liveBuf.packet,
    thr: cfg.use_mean ? num(cfg.threshold, 3.0) : null,
    fast_thr: cfg.use_fast ? num(cfg.thr_fast, 12.0) : null,
    baseline: getBaselineMean(),
    motion: motionActive,
    packets,
    buffered: liveBuf.mean.length,
    win_base: Math.max(0, packets - liveBuf.mean.length),
    spans,
    show: { ...cfg.show },
  };
}

function statusPayload() {
  const now = monoNow();
  const fp = fallPayload();
  let recFile: string | null = null;
  let timeLeft: number | null = null;
  if (pendingRec) {
    recFile = `starting in ${Math.max(0, pendingRec.atMono - now).toFixed(0)}s`;
  } else if (activeRec) {
    recFile = activeRec.file;
    if (activeRec.t1Mono !== null) {
      timeLeft = Math.max(0, activeRec.t1Mono - now);
    } else {
      timeLeft = Math.max(0, now - activeRec.t0Mono);
    }
  }
  return {
    connected,
    port: activePort,
    packets,
    rate: Number(currentRate.toFixed(1)),
    rssi: connected ? currentRssi : null,
    buf: 0,
    err: lastErr,
    recording: Boolean(activeRec),
    rec_file: recFile,
    time_left: timeLeft === null ? null : Number(timeLeft.toFixed(1)),
    marking: markOpen !== null,
    mark_elapsed:
      markOpen !== null && markOpenMono !== null
        ? Number((now - markOpenMono).toFixed(1))
        : null,
    motion: Boolean(motionActive && connected),
    fall_prob: fp.prob,
    fall_alarm: fp.alarm,
    muted: globalMuteAlarms,
    pending_in: pendingRec ? Number(Math.max(0, pendingRec.atMono - now).toFixed(1)) : null,
    cal_remaining: calState
      ? Number(Math.max(0, CAL_SECS - (Date.now() / 1000 - calState.t0)).toFixed(1))
      : null,
    cal_result: calResult ? { ...calResult } : null,
    paused,
    no_data: connected && currentRate === 0 && packets > 0,
    server_mono: now,
    win_t0: activeRec ? activeRec.t0Mono : null,
    win_t1: activeRec ? activeRec.t1Mono : null,
    last_seq: cmdSeq,
    applied_seq: appliedSeq,
  };
}

function finalizeActiveRecording(): { file: string; packets: number } | null {
  if (!activeRec) return null;
  const rec = activeRec;
  activeRec = null;

  if (markOpen !== null) {
    const relStart = Math.max(0, markOpen - rec.startPkt);
    const relEnd = Math.max(relStart, rec.mean.length - 1);
    rec.spans.push([markOpenLabel || cfg.label || "mark", relStart, relEnd]);
    liveSpans.push([markOpen, packets]);
    markOpen = null;
    markOpenMono = null;
    markOpenLabel = null;
  }

  const count = rec.mean.length;
  captures.set(rec.file, {
    name: rec.file,
    mtime: Date.now() / 1000,
    note: rec.note,
    packets: count,
    mean: rec.mean,
    max: rec.max,
    fast: rec.fast,
    amp: rec.amp,
    delta: rec.delta,
    spans: rec.spans,
    wfRows: rec.wfRows,
  });
  slog(`capture saved ${rec.file} (${count} pkts)`);
  return { file: rec.file, packets: count };
}

function startRecordingNow(
  label: string,
  secs: number,
  note: string,
  arrivalMono: number
): ActiveRec {
  const safeLabel = label.replace(/[^a-zA-Z0-9_-]/g, "_") || "capture";
  const file = `${safeLabel}_${stampSlug()}.log`;
  liveSpans = [];
  activeRec = {
    file,
    label: safeLabel,
    note,
    t0Mono: arrivalMono,
    t1Mono: secs > 0 ? arrivalMono + secs : null,
    startPkt: packets,
    mean: [],
    max: [],
    fast: [],
    amp: [],
    delta: [],
    wfRows: [],
    spans: [],
  };
  return activeRec;
}

// ---------------- Background Producer Loops ----------------
let simPhase = 0;

setInterval(() => {
  const now = monoNow();
  const nowSec = Date.now() / 1000;

  if (pendingRec && now >= pendingRec.atMono) {
    const p = pendingRec;
    pendingRec = null;
    if (!activeRec && !calState) {
      startRecordingNow(p.label, p.secs, p.note, now);
    }
  }

  let newWfRows: number[][] = [];

  if (connected && !paused) {
    simPhase += 0.1;
    const pktBatch = 7;
    const simFallActive = now < rfState.sim_until;
    const simStrength = simFallActive
      ? simProb(now - rfState.sim_t0, rfState.sim_peak)
      : 0;

    for (let k = 0; k < pktBatch; k++) {
      packets += 1;
      const t = simPhase + k * 0.014;
      const ambientWave =
        1.45 + 0.35 * Math.sin(t * 1.9) + 0.18 * Math.cos(t * 4.3) + Math.random() * 0.3;
      const fallSpike = simStrength > 0.35 ? simStrength * 8.5 : 0;
      const mVal = Number((ambientWave + fallSpike).toFixed(3));
      const xVal = Number((mVal * (1.6 + Math.random() * 0.8)).toFixed(3));
      const fVal = Number((mVal * (1.2 + Math.random() * 0.6)).toFixed(3));
      const aVal = Number((8.5 + Math.sin(t * 1.3) * 1.4 + fallSpike * 4.2 + Math.random() * 1.2).toFixed(2));
      const dVal = Number((0.45 + mVal * 0.32 + Math.random() * 0.5).toFixed(2));

      liveBuf.mean.push(mVal);
      liveBuf.max.push(xVal);
      liveBuf.fast.push(fVal);
      liveBuf.amp.push(aVal);
      liveBuf.packet.push(dVal);
      if (liveBuf.mean.length > LIVE_BUF) {
        liveBuf.mean.shift();
        liveBuf.max.shift();
        liveBuf.fast.shift();
        liveBuf.amp.shift();
        liveBuf.packet.shift();
      }

      const wfRow: number[] = [];
      for (let s = 0; s < WF_SUBCARRIERS; s++) {
        const ridge = Math.sin((s / WF_SUBCARRIERS) * Math.PI * 3 + t * 0.7) * 26;
        const val = 138 + ridge + fallSpike * 8 + (Math.random() - 0.5) * 18;
        wfRow.push(Math.max(0, Math.min(255, Math.round(val))));
      }
      wfRows.push(wfRow);
      if (wfRows.length > WF_DEPTH) wfRows.shift();
      newWfRows.push(wfRow);

      if (activeRec) {
        activeRec.mean.push(mVal);
        activeRec.max.push(xVal);
        activeRec.fast.push(fVal);
        activeRec.amp.push(aVal);
        activeRec.delta.push(dVal);
        activeRec.wfRows.push(wfRow);
      }

      if (calState) {
        calState.samples.push(mVal);
        calState.fastSamples.push(fVal);
      }
    }

    currentRate = 72.0 + (Math.random() - 0.5) * 2.4;
    currentRssi = Math.round(-41 + Math.sin(simPhase * 0.4) * 1.5);
    rfState.ready = liveBuf.mean.length >= 20;

    const latestMean = liveBuf.mean[liveBuf.mean.length - 1] ?? 0;
    const latestFast = liveBuf.fast[liveBuf.fast.length - 1] ?? 0;
    const hitMean = cfg.use_mean && latestMean > num(cfg.threshold, 3.0);
    const hitFast = cfg.use_fast && latestFast > num(cfg.thr_fast, 12.0);
    motionActive = Boolean(hitMean || hitFast);

    if (activeRec && activeRec.t1Mono !== null && now >= activeRec.t1Mono) {
      finalizeActiveRecording();
    }

    if (calState && nowSec - calState.t0 >= CAL_SECS) {
      const finishedCal = calState;
      calState = null;
      if (finishedCal.samples.length >= 20) {
        const sorted = [...finishedCal.samples].sort((a, b) => a - b);
        const med = sorted[Math.floor(sorted.length / 2)];
        const devs = sorted.map((v) => Math.abs(v - med)).sort((a, b) => a - b);
        const mad = devs[Math.floor(devs.length / 2)];
        const prop = Math.max(1.5, Number((med + 3 * 1.4826 * mad).toFixed(2)));

        const fSorted = [...finishedCal.fastSamples].sort((a, b) => a - b);
        const fMed = fSorted[Math.floor(fSorted.length / 2)];
        const fDevs = fSorted.map((v) => Math.abs(v - fMed)).sort((a, b) => a - b);
        const fMad = fDevs[Math.floor(fDevs.length / 2)];
        const propFast = Math.max(2.5, Number((fMed + 3 * 1.4826 * fMad).toFixed(2)));

        const calData = generateSyntheticSeries(finishedCal.samples.length, "calib");
        captures.set(finishedCal.path, {
          name: finishedCal.path,
          mtime: nowSec,
          note: "15 s quiet calibration capture",
          ...calData,
        });
        calResult = {
          prop,
          prop_fast: propFast,
          n: finishedCal.samples.length,
          path: finishedCal.path,
        };
      } else {
        calResult = { error: "too few packets — check the link" };
      }
    }
  } else {
    currentRate = 0;
  }

  // Push live + wf + status to SSE stream clients
  const nowMs = Date.now();
  const liveMsg = chartsOn && connected && !paused ? sseChunk("live", livePayload()) : null;
  const wfMsg =
    chartsOn && connected && !paused && newWfRows.length
      ? sseChunk("wf", { rows: newWfRows, idx: wfIdx })
      : null;

  for (const client of streamClients) {
    try {
      if (nowMs - client.lastLiveSent >= client.intervalMs) {
        client.lastLiveSent = nowMs;
        if (liveMsg) client.res.write(liveMsg);
        if (wfMsg) client.res.write(wfMsg);
      }
      if (nowMs - client.lastStatusSent >= 1000) {
        client.lastStatusSent = nowMs;
        client.res.write(sseChunk("status", statusPayload()));
      }
    } catch {
      streamClients.delete(client);
    }
  }
}, 1000 / LIVE_HZ);

// 5 Hz RF + Mobile Broadcast Loop
setInterval(() => {
  if (connected && !paused) {
    rfState.prob = Math.max(0.01, Math.min(0.18, 0.04 + Math.sin(simPhase * 1.3) * 0.025 + Math.random() * 0.02));
    rfState.peak = Math.max(0.4, 0.9 + Math.sin(simPhase) * 0.35 + Math.random() * 0.2);
  }
  const fp = fallPayload();
  const fallMsg = sseChunk("fall", fp);
  for (const client of streamClients) {
    try {
      client.res.write(fallMsg);
    } catch {
      streamClients.delete(client);
    }
  }

  if (fp.alarm && !mobileState.alarm) {
    mobileState.seq += 1;
    mobileState.fall_time = nowHMS();
    mobileState.fall_ts = Number((Date.now() / 1000).toFixed(3));
    mobileState.alarm_prob = fp.alarm_prob;
    mobileState.events.push({
      id: mobileState.seq,
      time: mobileState.fall_time,
      ts: mobileState.fall_ts,
      prob: fp.alarm_prob,
      location: cfg.location || "Room 1",
      ack: null,
    });
    if (mobileState.events.length > MOBILE_EVENTS_MAX) {
      mobileState.events.shift();
    }
  }
  mobileState.alarm = fp.alarm;

  const alertMsg = sseChunk("alert", mobileSnapshot(fp));
  for (const res of mobileClients) {
    try {
      res.write(alertMsg);
    } catch {
      mobileClients.delete(res);
    }
  }
}, 1000 / Math.max(RF_HZ, MOBILE_HZ));

// ---------------- Audio & SVG Asset Helpers ----------------
function buildAlarmWav(): Buffer {
  const sampleRate = 16000;
  const durationSec = 1.6;
  const numSamples = Math.floor(sampleRate * durationSec);
  const dataSize = numSamples * 2;
  const buf = Buffer.alloc(44 + dataSize);

  buf.write("RIFF", 0);
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write("WAVE", 8);
  buf.write("fmt ", 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36);
  buf.writeUInt32LE(dataSize, 40);

  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    const pulse = (t % 0.4) < 0.25 ? 1 : 0.15;
    const freq = (t % 0.4) < 0.12 ? 880 : 660;
    const sample = Math.sin(2 * Math.PI * freq * t) * 0.45 * pulse;
    buf.writeInt16LE(Math.round(sample * 32767), 44 + i * 2);
  }
  return buf;
}

const ALARM_WAV = buildAlarmWav();

const MOBILE_ICON_SVG = `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 192 192'>
<rect width='192' height='192' rx='34' fill='#0b0d12'/>
<circle cx='96' cy='96' r='13' fill='#f85149'/>
<g fill='none' stroke='#3fb950' stroke-width='9' stroke-linecap='round'>
<path d='M64 64a45 45 0 0 0 0 64'/><path d='M128 64a45 45 0 0 1 0 64'/>
<path d='M42 44a76 76 0 0 0 0 104'/><path d='M150 44a76 76 0 0 1 0 104'/>
</g></svg>`;

const ESP32_DIAGRAM_SVG = `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 640 360'>
<rect width='640' height='360' rx='16' fill='#141824'/>
<rect x='60' y='110' width='160' height='140' rx='14' fill='#1f2937' stroke='#4d6bfe' stroke-width='3'/>
<text x='140' y='175' fill='#fff' font-family='system-ui' font-size='20' font-weight='700' text-anchor='middle'>ESP32-S3 TX</text>
<text x='140' y='205' fill='#93a0b4' font-family='monospace' font-size='13' text-anchor='middle'>Ch 11 · 100 Hz</text>
<rect x='420' y='110' width='160' height='140' rx='14' fill='#1f2937' stroke='#3fb950' stroke-width='3'/>
<text x='500' y='175' fill='#fff' font-family='system-ui' font-size='20' font-weight='700' text-anchor='middle'>ESP32-S3 RX</text>
<text x='500' y='205' fill='#93a0b4' font-family='monospace' font-size='13' text-anchor='middle'>921600 baud CSI</text>
<path d='M240 180 Q320 120 400 180' fill='none' stroke='#7dd3fc' stroke-width='3' stroke-dasharray='8 6'/>
<path d='M240 190 Q320 250 400 190' fill='none' stroke='#3fb950' stroke-width='3' stroke-dasharray='8 6'/>
</svg>`;

function downsample(arr: number[], maxPts = 1500): number[] {
  if (arr.length <= maxPts) return arr;
  const out: number[] = [];
  for (let k = 0; k < maxPts; k++) {
    const idx = Math.min(arr.length - 1, Math.round((k * (arr.length - 1)) / (maxPts - 1)));
    out.push(arr[idx]);
  }
  return out;
}

function buildSvgPlot(entry: CaptureEntry, vsEntry?: CaptureEntry | null): string {
  const W = 880;
  const H = 380;
  const L = 56;
  const R = 20;
  const T = 36;
  const B = 42;
  const series = downsample(entry.mean, 400);
  const vsSeries = vsEntry ? downsample(vsEntry.mean, 400) : null;
  const allVals = vsSeries ? series.concat(vsSeries) : series;
  const maxVal = Math.max(1, ...allVals) * 1.1;

  const toPoints = (arr: number[]) =>
    arr
      .map((v, i) => {
        const x = L + (i / Math.max(1, arr.length - 1)) * (W - L - R);
        const y = H - B - (v / maxVal) * (H - T - B);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  const meanVal = series.reduce((a, b) => a + b, 0) / Math.max(1, series.length);
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
  <rect width="${W}" height="${H}" fill="#0e1015"/>
  <text x="${L}" y="22" fill="#e8eaed" font-family="system-ui,sans-serif" font-size="14" font-weight="600">${entry.name} (mean ${meanVal.toFixed(2)} rad²)</text>
  <rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="#000" stroke="#2a303c"/>
  <polyline fill="none" stroke="#4da3ff" stroke-width="2" points="${toPoints(series)}"/>
  ${vsSeries ? `<polyline fill="none" stroke="#8b95a5" stroke-width="1.5" stroke-dasharray="6 4" points="${toPoints(vsSeries)}"/>` : ""}
  <text x="${W / 2}" y="${H - 12}" fill="#98a2b3" font-family="system-ui,sans-serif" font-size="12" text-anchor="middle">Packet index (window=20)</text>
</svg>`;
}

function buildViewerFilePayload(entry: CaptureEntry, start?: number | null, end?: number | null) {
  const n = entry.packets;
  const lo = start == null ? 0 : Math.max(0, Math.min(start, n - 1));
  const hi = end == null ? n : Math.max(lo + 1, Math.min(end + 1, n));
  const scale = 1000;
  const toInts = (arr: number[]) => arr.slice(lo, hi).map((v) => Math.round(v * scale));
  const t = Array.from({ length: n }, (_, i) => Math.round((i / 72) * scale));

  const wfSlice = entry.wfRows.slice(lo, hi);
  const flatWf = Buffer.alloc(wfSlice.length * WF_SUBCARRIERS);
  for (let r = 0; r < wfSlice.length; r++) {
    const row = wfSlice[r];
    for (let c = 0; c < WF_SUBCARRIERS; c++) {
      flatWf[r * WF_SUBCARRIERS + c] = row[c] ?? 0;
    }
  }

  const meanAvg = entry.mean.reduce((a, b) => a + b, 0) / Math.max(1, entry.mean.length);
  const dSorted = [...entry.delta].sort((a, b) => a - b);
  const dMed = dSorted[Math.floor(dSorted.length / 2)] ?? 0;

  return {
    name: entry.name,
    packets: n,
    skipped: 0,
    mean: Number(meanAvg.toFixed(3)),
    summary: `${entry.name}: ${n} pkts, skipped 0, ${entry.spans.length} marks, mean ${meanAvg.toFixed(2)}, ${(n / 72).toFixed(1)}s @ 72Hz`,
    warn: null,
    has_t: true,
    scale,
    decimated: false,
    original_packets: hi - lo,
    range: [lo, hi - 1],
    t,
    win: {
      i: null,
      first: lo,
      mean: toInts(entry.mean),
      max: toInts(entry.max),
      fast: toInts(entry.fast),
      amp: toInts(entry.amp),
    },
    pkt: {
      i: null,
      first: lo,
      delta: toInts(entry.delta),
    },
    delta_median: Number(dMed.toFixed(3)),
    spans: entry.spans.map(([lb, s, e]) => [lb, s, e === null ? -1 : e]),
    marks: entry.spans.map(([label, s, e], idx) => ({
      label,
      pkt: s,
      t: Number((s / 72).toFixed(3)),
      dur: e !== null ? Number(((e - s) / 72).toFixed(3)) : null,
      open: e === null,
      span: idx,
    })),
    wf: {
      sub: wfIdx,
      db: [WF_DB_LO, WF_DB_HI],
      first: lo,
      rows: flatWf.toString("base64"),
    },
    xlab_sec: "Seconds since first packet",
    xlab_pkt: "Packet index (window=20)",
  };
}

// ---------------- Express App ----------------
const app = express();
app.use(express.json({ limit: "2mb" }));

app.use((req: Request, res: Response, next: NextFunction) => {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  if (req.method === "OPTIONS") {
    res.status(204).end();
    return;
  }
  next();
});

function sendHtml(filePath: string, missingMsg: string) {
  return (_req: Request, res: Response) => {
    if (!fs.existsSync(filePath)) {
      res.status(500).send(missingMsg);
      return;
    }
    res.setHeader("Cache-Control", "no-store");
    res.sendFile(filePath);
  };
}

// Pages & static assets
app.get("/", sendHtml(UI_FILE, "csi_dashboard_ui.html missing"));
app.get("/m", sendHtml(MOBILE_FILE, "mobile_app.html missing"));
app.get("/viewer", sendHtml(VIEWER_FILE, "csi_viewer_ui.html missing"));
app.get("/present", sendHtml(PRESENT_FILE, "WiFi_CSI_Fall_Detection_Presentation.html missing"));
app.get("/present/remote", sendHtml(PRESENT_REMOTE_FILE, "present_remote.html missing"));

app.get("/alarm.mp3", (_req: Request, res: Response) => {
  res.setHeader("Content-Type", "audio/wav");
  res.setHeader("Cache-Control", "public, max-age=3600");
  res.send(ALARM_WAV);
});

app.get("/esp32 image.jpg", (_req: Request, res: Response) => {
  res.setHeader("Content-Type", "image/svg+xml");
  res.setHeader("Cache-Control", "public, max-age=3600");
  res.send(ESP32_DIAGRAM_SVG);
});

app.get("/m/manifest.json", (req: Request, res: Response) => {
  const rawMode = String(req.query.mode || "");
  const mode = rawMode === "victim" || rawMode === "contact" ? rawMode : "";
  const titleSuffix = mode ? ` — ${mode[0].toUpperCase()}${mode.slice(1)}` : "";
  res.json({
    name: `CSI Fall Alert${titleSuffix}`,
    short_name: "Fall Alert",
    start_url: `/m${mode ? `?mode=${mode}` : ""}`,
    scope: "/",
    display: "standalone",
    background_color: "#0b0d12",
    theme_color: "#0b0d12",
    icons: [{ src: "/m/icon.svg", sizes: "any", type: "image/svg+xml", purpose: "any" }],
  });
});

app.get("/m/icon.svg", (_req: Request, res: Response) => {
  res.setHeader("Content-Type", "image/svg+xml");
  res.setHeader("Cache-Control", "public, max-age=86400");
  res.send(MOBILE_ICON_SVG);
});

// Presentation remote
app.post("/api/present/nav", (req: Request, res: Response) => {
  const dir = req.body?.dir;
  if (dir !== "next" && dir !== "prev") {
    res.status(400).json({ error: "dir must be next or prev" });
    return;
  }
  presentState.seq += 1;
  presentState.cmds.push({ seq: presentState.seq, delta: dir === "next" ? 1 : -1 });
  if (presentState.cmds.length > 100) presentState.cmds.shift();
  res.json({ seq: presentState.seq });
});

app.get("/api/present/state", (req: Request, res: Response) => {
  const since = intVal(req.query.since, 0);
  const delta = presentState.cmds
    .filter((c) => c.seq > since)
    .reduce((acc, c) => acc + c.delta, 0);
  res.json({ seq: presentState.seq, delta });
});

// Settings & ports
app.get("/api/settings", (_req: Request, res: Response) => {
  res.json(cfg);
});

app.post("/api/settings", (req: Request, res: Response) => {
  const b = (req.body && typeof req.body === "object" ? req.body : {}) as Record<string, unknown>;
  if ("threshold" in b) cfg.threshold = num(b.threshold, cfg.threshold);
  if ("thr_fast" in b) cfg.thr_fast = num(b.thr_fast, cfg.thr_fast);
  if ("fall_thr" in b) cfg.fall_thr = Math.min(1.0, Math.max(0.0, num(b.fall_thr, cfg.fall_thr)));
  if ("use_mean" in b) cfg.use_mean = Boolean(b.use_mean);
  if ("use_fast" in b) cfg.use_fast = Boolean(b.use_fast);
  if ("automark" in b) cfg.automark = Boolean(b.automark);
  if ("use_statfall" in b) cfg.use_statfall = Boolean(b.use_statfall);
  if ("rate" in b) {
    const r = intVal(b.rate, cfg.rate);
    if (r === 1 || r === 2 || r === 4 || r === 10) cfg.rate = r;
  }
  if ("label" in b) cfg.label = String(b.label ?? "");
  if ("timer" in b) cfg.timer = String(b.timer ?? "");
  if ("preroll" in b) cfg.preroll = String(b.preroll ?? "");
  if ("location" in b) cfg.location = String(b.location ?? "").trim().slice(0, 60) || "Room 1";
  if (b.show && typeof b.show === "object") {
    for (const [k, v] of Object.entries(b.show as Record<string, unknown>)) {
      cfg.show[k] = Boolean(v);
    }
  }
  res.json(cfg);
});

app.get("/api/ports", (_req: Request, res: Response) => {
  res.json(PORT_INFO);
});

app.post("/api/connect", (req: Request, res: Response) => {
  const port = String(req.body?.port || "");
  if (!port) {
    res.status(400).json({ error: "no port given" });
    return;
  }
  cmdSeq += 1;
  appliedSeq = cmdSeq;
  connected = true;
  activePort = port;
  lastErr = null;
  res.json({ port, connected: true, seq: cmdSeq, applied_seq: appliedSeq });
});

app.post("/api/disconnect", (_req: Request, res: Response) => {
  cmdSeq += 1;
  appliedSeq = cmdSeq;
  connected = false;
  if (!activeRec) activePort = null;
  res.json({ connected: false });
});

app.post("/api/pause", (req: Request, res: Response) => {
  paused = req.body && "paused" in req.body ? Boolean(req.body.paused) : !paused;
  res.json({ paused });
});

app.post("/api/focus", (req: Request, res: Response) => {
  chartsOn = req.body && "charts" in req.body ? Boolean(req.body.charts) : true;
  res.json({ charts: chartsOn });
});

app.get("/api/status", (_req: Request, res: Response) => {
  res.json(statusPayload());
});

app.get("/api/stalls", (_req: Request, res: Response) => {
  res.json({ stalls: stalls.slice(-20) });
});

app.get("/api/live", (_req: Request, res: Response) => {
  if (!connected || liveBuf.mean.length === 0) {
    res.json({ empty: true, packets, connected });
    return;
  }
  res.json(livePayload());
});

// SSE streams
app.get("/api/stream", (req: Request, res: Response) => {
  if (streamClients.size >= STREAM_CAP) {
    res.status(503).json({ error: "too many live streams — close a tab" });
    return;
  }
  const rawHz = Number(req.query.hz ?? LIVE_HZ);
  const hz = Number.isFinite(rawHz) ? Math.min(LIVE_HZ, Math.max(1, rawHz)) : LIVE_HZ;
  const intervalMs = 1000 / hz;

  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders?.();

  res.write(
    sseChunk("hello", {
      live: connected && liveBuf.mean.length > 0 ? livePayload() : null,
      fall: fallPayload(),
      wf: {
        db: [WF_DB_LO, WF_DB_HI],
        depth: WF_DEPTH,
        idx: wfIdx,
        rows: wfRows,
      },
    })
  );
  res.write(sseChunk("status", statusPayload()));

  const client: StreamClient = {
    res,
    intervalMs,
    lastLiveSent: 0,
    lastStatusSent: Date.now(),
  };
  streamClients.add(client);

  req.on("close", () => {
    streamClients.delete(client);
  });
});

app.get("/api/mobile/stream", (req: Request, res: Response) => {
  if (mobileClients.size >= MOBILE_CAP) {
    res.status(503).json({ error: "too many phones connected" });
    return;
  }
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders?.();

  res.write(sseChunk("hello", mobileSnapshot()));
  mobileClients.add(res);

  const pingTimer = setInterval(() => {
    try {
      res.write(": ping\n\n");
    } catch {
      clearInterval(pingTimer);
      mobileClients.delete(res);
    }
  }, 5000);

  req.on("close", () => {
    clearInterval(pingTimer);
    mobileClients.delete(res);
  });
});

app.get("/api/mobile/state", (_req: Request, res: Response) => {
  res.json(mobileSnapshot());
});

app.get("/api/mobile/info", (req: Request, res: Response) => {
  const proto = String(req.headers["x-forwarded-proto"] || req.protocol || "http").split(",")[0].trim();
  const host = req.get("host") || `localhost:${PORT}`;
  const baseUrl = `${proto}://${host}`;
  res.json({
    urls: [baseUrl],
    pick: "/m",
    victim: "/m?mode=victim",
    contact: "/m?mode=contact",
    location: cfg.location || "Room 1",
    clients: mobileClients.size,
  });
});

app.post("/api/victim/acknowledge", (req: Request, res: Response) => {
  const name = String(req.body?.contact_name || "").trim().slice(0, 80);
  const phone = String(req.body?.phone || "").trim().slice(0, 40);
  if (!name && !phone) {
    res.status(400).json({ error: "contact_name or phone required" });
    return;
  }
  const ack: MobileAck = {
    contact_name: name || "emergency contact",
    phone,
    time: nowHMS(),
    ts: Number((Date.now() / 1000).toFixed(3)),
  };
  mobileState.ack = ack;
  const ev = mobileState.events[mobileState.events.length - 1] || null;
  if (ev) ev.ack = { ...ack };
  slog(`mobile: victim calling ${ack.contact_name} ${phone} at ${ack.time}`);
  res.json({ ok: true, ack, event_id: ev ? ev.id : null });
});

// Dev simulation & mute
app.post("/api/dev/simulate_fall", (req: Request, res: Response) => {
  const secs = Math.min(15, Math.max(3, num(req.body?.secs, SIM_SECS_DEFAULT)));
  const peak = 0.88 + Math.random() * 0.1;
  const now = monoNow();
  rfState.sim_t0 = now;
  rfState.sim_until = now + secs;
  rfState.sim_peak = peak;
  slog(`dev: simulated fall ${secs.toFixed(1)}s peak=${peak.toFixed(3)}`);
  res.json({
    ok: true,
    seconds: secs,
    prob: Number(peak.toFixed(3)),
    peak: Number(peak.toFixed(3)),
    until_mono: Number((now + secs).toFixed(3)),
  });
});

app.post("/api/dev/mute", (req: Request, res: Response) => {
  globalMuteAlarms =
    req.body && "mute" in req.body ? Boolean(req.body.mute) : !globalMuteAlarms;
  slog(`dev: alarms ${globalMuteAlarms ? "MUTED" : "unmuted"}`);
  res.json({ muted: globalMuteAlarms });
});

// Record & Mark
app.post("/api/record/start", (req: Request, res: Response) => {
  const arr = monoNow();
  const port = String(req.body?.port || activePort || "");
  if (!port) {
    res.status(400).json({ error: "no port — connect first" });
    return;
  }
  const label = String(req.body?.label || cfg.label || "capture").trim() || "capture";
  const secs = intVal(req.body?.timer ?? cfg.timer, 15);
  const pre = intVal(req.body?.preroll ?? cfg.preroll, 0);
  const note = String(req.body?.note || "").trim();

  cfg.label = label;
  cfg.timer = String(secs);
  cfg.preroll = String(pre);

  if (activeRec || pendingRec) {
    res.status(400).json({ error: "already recording/starting" });
    return;
  }
  if (calState) {
    res.status(400).json({ error: "calibration running — wait or discard it" });
    return;
  }
  if (pre > 0) {
    pendingRec = { atMono: arr + pre, port, label, secs, note };
    res.json({ pending: true, in: pre, seq: cmdSeq });
    return;
  }
  cmdSeq += 1;
  appliedSeq = cmdSeq;
  connected = true;
  activePort = port;
  const rec = startRecordingNow(label, secs, note, arr);
  res.json({
    recording: true,
    file: rec.file,
    seq: cmdSeq,
    t0_mono: rec.t0Mono,
    t1_mono: rec.t1Mono,
  });
});

app.post("/api/record/stop", (_req: Request, res: Response) => {
  cmdSeq += 1;
  appliedSeq = cmdSeq;
  if (pendingRec && !activeRec) {
    pendingRec = null;
    res.json({ stopped: false, note: "cancelled countdown" });
    return;
  }
  const done = finalizeActiveRecording();
  if (!done) {
    res.json({ stopped: false, note: "nothing recording" });
    return;
  }
  res.json({ stopped: true, file: done.file, packets: done.packets, seq: cmdSeq });
});

app.post("/api/record/mark", (req: Request, res: Response) => {
  if (!activeRec) {
    res.status(400).json({ error: "not recording" });
    return;
  }
  const arr = monoNow();
  const action = String(req.body?.action || "toggle");
  cmdSeq += 1;
  appliedSeq = cmdSeq;
  if (action === "start" || (action === "toggle" && markOpen === null)) {
    markOpen = packets;
    markOpenMono = arr;
    markOpenLabel = String(cfg.label || "").trim() || "fall";
    res.json({ marking: true, seq: cmdSeq });
    return;
  }
  if (markOpen !== null) {
    const relStart = Math.max(0, markOpen - activeRec.startPkt);
    const relEnd = Math.max(relStart, activeRec.mean.length - 1);
    activeRec.spans.push([markOpenLabel || "mark", relStart, relEnd]);
    liveSpans.push([markOpen, packets]);
  }
  markOpen = null;
  markOpenMono = null;
  markOpenLabel = null;
  res.json({ marking: false, seq: cmdSeq });
});

// Calibration
app.post("/api/calibrate/start", (_req: Request, res: Response) => {
  if (activeRec) {
    res.status(400).json({ error: "stop the recording first" });
    return;
  }
  if (!connected) {
    res.status(400).json({ error: "no open port — connect first" });
    return;
  }
  calState = {
    t0: Date.now() / 1000,
    path: `calib_${stampSlug()}.log`,
    samples: [],
    fastSamples: [],
  };
  calResult = null;
  res.json({ calibrating: true, secs: CAL_SECS });
});

app.post("/api/calibrate/accept", (req: Request, res: Response) => {
  if (!calResult || calResult.prop == null || calResult.prop_fast == null) {
    res.status(400).json({ error: "no calibration result" });
    return;
  }
  const thr = num(req.body?.threshold, calResult.prop);
  const fast = num(req.body?.fast, calResult.prop_fast);
  cfg.threshold = Number(thr.toFixed(2));
  cfg.thr_fast = Number(fast.toFixed(2));
  let msg = `threshold -> ${thr.toFixed(2)} / fast ${fast.toFixed(2)}`;
  if (req.body?.set_baseline !== false && calResult.path && captures.has(calResult.path)) {
    baselineCaptureName = calResult.path;
    msg += " + baseline";
  }
  calResult = null;
  res.json({ ok: true, msg, settings: cfg });
});

app.post("/api/calibrate/discard", (_req: Request, res: Response) => {
  calResult = null;
  res.json({ ok: true });
});

app.post("/api/calibrate", async (_req: Request, res: Response) => {
  if (!connected) {
    res.status(400).json({ error: "no live link — connect the RX board" });
    return;
  }
  if (rfCalRunning) {
    res.status(409).json({ error: "calibration already running" });
    return;
  }
  rfCalRunning = true;
  try {
    await new Promise((r) => setTimeout(r, 1200));
    const base = 0.08;
    const peak = 0.89;
    const thr = Number(Math.min(0.9, Math.max(0.5, (peak + base) / 2)).toFixed(2));
    cfg.fall_thr = thr;
    res.json({
      ok: true,
      fall_thr: thr,
      peak_fall_prob: peak,
      max_baseline_prob: base,
      warn: null,
    });
  } finally {
    rfCalRunning = false;
  }
});

app.post("/api/calibrate/stopwatch", (_req: Request, res: Response) => {
  if (!connected) {
    res.json({ ok: false, reason: "No live CSI data — connect the RX board" });
    return;
  }
  cfg.fall_thr = 0.52;
  res.json({
    ok: true,
    threshold: 0.52,
    peak_prob: 0.88,
    noise_prob: 0.16,
    fall_secs: 1.4,
    windows: 4,
    baseline_std: 0.42,
  });
});

app.get("/api/statfall/status", (_req: Request, res: Response) => {
  res.json({
    available: statProfileCache !== null,
    enabled: Boolean(cfg.use_statfall),
    calibrated: statProfileCache !== null,
    state: "—",
    alarm: false,
    profile: statProfileCache
      ? {
          n_fall: statProfileCache.n_fall,
          n_adl: statProfileCache.n_adl,
          n_empty: statProfileCache.n_empty,
          thr_spike_amp: statProfileCache.thr_spike_amp,
          thr_still_amp: statProfileCache.thr_still_amp,
          thr_still_phase: statProfileCache.thr_still_phase,
          separated: statProfileCache.separated,
          reliable: statProfileCache.reliable,
          notes: statProfileCache.notes,
        }
      : null,
    job: null,
  });
});

app.post("/api/statfall/calibrate", (_req: Request, res: Response) => {
  res.json({ started: true });
});

// Library & Captures
app.get("/api/captures", (_req: Request, res: Response) => {
  const list = Array.from(captures.values())
    .sort((a, b) => b.mtime - a.mtime)
    .map((c) => ({
      name: c.name,
      packets: c.packets,
      mtime: c.mtime,
      baseline: baselineCaptureName === c.name,
      note: c.note,
    }));
  res.json({ captures: list, baseline: baselineCaptureName });
});

app.post("/api/captures/baseline", (req: Request, res: Response) => {
  const name = String(req.body?.name || "");
  if (!captures.has(name)) {
    res.status(404).json({ error: "file not found" });
    return;
  }
  baselineCaptureName = name;
  res.json({ baseline: name });
});

app.post("/api/captures/delete", (req: Request, res: Response) => {
  const names = Array.isArray(req.body?.names) ? (req.body.names as string[]) : [];
  const deleted: string[] = [];
  const failed: Record<string, string> = {};
  for (const n of names) {
    if (!captures.has(n)) {
      failed[n] = "not found";
    } else {
      captures.delete(n);
      if (baselineCaptureName === n) baselineCaptureName = null;
      deleted.push(n);
    }
  }
  res.json({ deleted, failed });
});

app.post("/api/captures/rename", (req: Request, res: Response) => {
  const oldName = String(req.body?.old || "");
  let newName = String(req.body?.new || "").trim();
  const entry = captures.get(oldName);
  if (!entry || !newName) {
    res.status(400).json({ error: "bad rename" });
    return;
  }
  if (!newName.endsWith(".log")) newName += ".log";
  if (captures.has(newName) && newName !== oldName) {
    res.status(400).json({ error: "target already exists" });
    return;
  }
  captures.delete(oldName);
  entry.name = newName;
  captures.set(newName, entry);
  if (baselineCaptureName === oldName) baselineCaptureName = newName;
  res.json({ name: newName });
});

app.get("/api/note", (req: Request, res: Response) => {
  const name = String(req.query.name || "");
  const entry = captures.get(name);
  if (!entry) {
    res.status(404).json({ error: "file not found" });
    return;
  }
  res.json({ name: entry.name, note: entry.note });
});

app.post("/api/note", (req: Request, res: Response) => {
  const name = String(req.body?.name || "");
  const entry = captures.get(name);
  if (!entry) {
    res.status(404).json({ error: "file not found" });
    return;
  }
  entry.note = String(req.body?.note || "");
  res.json({ ok: true });
});

// Plot & Viewer
app.get("/api/plot_data", (req: Request, res: Response) => {
  const name = String(req.query.name || "");
  const entry = captures.get(name);
  if (!entry) {
    res.status(404).json({ error: "file not found" });
    return;
  }
  const meanAvg = entry.mean.reduce((a, b) => a + b, 0) / Math.max(1, entry.mean.length);
  res.json({
    name: entry.name,
    packets: entry.packets,
    skipped: 0,
    mean: Number(meanAvg.toFixed(3)),
    mean_series: downsample(entry.mean, 1500),
    max_series: downsample(entry.max, 1500),
    fast_series: downsample(entry.fast, 1500),
    spans: entry.spans.map(([lb, s, e]) => [lb, s, e === null ? -1 : e]),
  });
});

app.get("/api/plot.png", (req: Request, res: Response) => {
  const name = String(req.query.name || "");
  const vs = String(req.query.vs || "");
  const entry = captures.get(name);
  if (!entry) {
    res.status(404).json({ error: "file not found" });
    return;
  }
  const vsEntry = vs ? captures.get(vs) ?? null : null;
  res.setHeader("Content-Type", "image/svg+xml");
  res.send(buildSvgPlot(entry, vsEntry));
});

app.post("/api/snapshot", (_req: Request, res: Response) => {
  if (liveBuf.mean.length === 0) {
    res.status(400).json({ error: "no live data" });
    return;
  }
  res.json({ snapshot: `live_${stampSlug()}.png` });
});

app.get("/api/view", (req: Request, res: Response) => {
  const name = String(req.query.name || "");
  const entry = captures.get(name);
  if (!entry) {
    res.status(404).json({ error: `file not found: ${name}` });
    return;
  }
  const start = req.query.start !== undefined && req.query.start !== "" ? intVal(req.query.start, 0) : null;
  const end = req.query.end !== undefined && req.query.end !== "" ? intVal(req.query.end, entry.packets - 1) : null;
  if (start !== null && end !== null && end < start) {
    res.status(400).json({ error: "end before start" });
    return;
  }
  const vsName = String(req.query.vs || "");
  const vsEntry = vsName ? captures.get(vsName) : null;
  if (vsName && !vsEntry) {
    res.status(404).json({ error: `comparison not found: ${vsName}` });
    return;
  }
  res.json({
    file: buildViewerFilePayload(entry, start, end),
    vs: vsEntry ? buildViewerFilePayload(vsEntry, start, end) : null,
    thr: num(cfg.threshold, 3.0),
    thr_fast: num(cfg.thr_fast, 12.0),
    baseline: getBaselineMean(),
  });
});

app.listen(PORT, HOST, () => {
  console.log(`CSI Dashboard server listening on http://${HOST}:${PORT}`);
});
