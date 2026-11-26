// 구멍 벽 통과하기 (상체 버전) — MediaPipe Image Segmenter
// 흐름: 소개 → 캘리브레이션(차렷 자세로 어깨 폭·위치 측정) → 벽 10개 → 총점
// 좌표계: 모든 형상은 "화면에 보이는 그대로(거울 모드 반영)의 비디오 픽셀" 기준으로 정의한다.

// npm 에서 확인한 버전 고정: 모듈·WASM 을 같은 패키지 버전에서 받아 상호 호환을 보장한다.
const MP_VERSION = "1.2.3";
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite";

const IS_MOBILE = matchMedia("(pointer: coarse)").matches || /Android|iPhone|iPad/i.test(navigator.userAgent);
const BASE_SEG_INTERVAL = IS_MOBILE ? 1000 / 12 : 1000 / 20; // 분리 실행 빈도 상한 (12fps / 20fps)
const MAX_SEG_INTERVAL = 250;
const MAX_DPR = IS_MOBILE ? 1.5 : 2;
const PERSON_MAX_W = IS_MOBILE ? 480 : 720; // 인물 합성 버퍼 최대 폭

// ── 게임 규칙 ──
const GW = 160; // 판정 격자 폭 (높이는 영상 비율로 결정)
const TOTAL_WALLS = 10;
const APPROACH_FIRST = 3.4; // 첫 벽이 다가오는 시간(초)
const APPROACH_LAST = 1.8; // 마지막 벽
const READY_TIME = 1.2; // 첫 벽 전 "준비!"
const RESULT_TIME = 1.3; // 판정 표시 시간
const CALIB_TIME = 2000; // 차렷 자세 유지 시간(ms)
const PERFECT_AT = 0.4; // 일치율 기준 (넉넉하게: 차렷 자세로 서 있으면 0.2 미만)
const GOOD_AT = 0.22;
const POINTS = { perfect: 100, good: 50, hit: 0 };
const LIVES = 3; // 벽에 부딪힐 때마다 하나씩 잃는다
const WALL_DEPTH = 7; // 시작 거리 (1/7 크기에서 출발)

const $ = (s) => document.querySelector(s);
const canvas = $("#stage");
const ctx = canvas.getContext("2d");
const video = $("#cam");
const ui = {
  hud: $("#hud"), wall: $("#hudWall"), score: $("#hudScore"),
  lives: $("#lives"),
  meter: $("#meter"), meterFill: $("#meterFill"), meterText: $("#meterText"),
  msg: $("#msg"), intro: $("#intro"), over: $("#over"),
  overScore: $("#overScore"), overDetail: $("#overDetail"), overRank: $("#overRank"),
  btnStart: $("#btnStart"), btnAgain: $("#btnAgain"),
  btnMirror: $("#btnMirror"), btnCalib: $("#btnCalib"), btnRetry: $("#btnRetry"),
  alerts: $("#alerts"),
};
ui.meter.querySelector(".good").style.left = `${GOOD_AT * 100}%`;
ui.meter.querySelector(".perfect").style.left = `${PERFECT_AT * 100}%`;

// 인물 합성용 오프스크린 버퍼
const personCv = document.createElement("canvas");
const pctx = personCv.getContext("2d");
const maskCv = document.createElement("canvas");
const mctx = maskCv.getContext("2d", { willReadFrequently: true });
const SUPPORTS_FILTER = "filter" in pctx;
let maskImg = null;
let smoothMask = null;

// 판정 격자
const gridCv = document.createElement("canvas");
const gctx = gridCv.getContext("2d", { willReadFrequently: true });
let GH = 90;
let personGrid = new Uint8Array(GW * GH);

const state = {
  session: 0,
  stream: null,
  cam: "idle", // idle | starting | live | stopped | error
  mirror: true,
  model: null,
  modelStatus: "loading", // loading | ready | error
  modelLoadId: 0,
  seg: "idle", // idle | active | error
  segErrors: 0,
  segInterval: BASE_SEG_INTERVAL,
  lastSegAt: 0,
  lastVideoTime: -1,
  hasPerson: false,
  phase: "intro", // intro | calib | ready | play | result | over
  phaseAt: 0,
  calib: [],
  calibStart: 0,
  body: null,
  order: [],
  idx: 0,
  wall: null,
  match: 0,
  results: [],
  score: 0,
  lives: LIVES,
  last: null,
  disposed: false,
};

// ───────────────────────── 안내 메시지 ─────────────────────────
const alerts = new Map();
function showAlert(key, title, text) {
  let el = alerts.get(key);
  if (!el) {
    el = document.createElement("div");
    el.className = "alert";
    ui.alerts.appendChild(el);
    alerts.set(key, el);
  }
  el.innerHTML = "";
  const b = document.createElement("b");
  b.textContent = title;
  el.append(b, document.createTextNode(text));
}
function clearAlert(key) {
  alerts.get(key)?.remove();
  alerts.delete(key);
}

let msgKey = "";
function setMsg(key, html) {
  if (key === msgKey) return;
  msgKey = key;
  ui.msg.hidden = !html;
  ui.msg.innerHTML = html || "";
}

// ───────────────────────── 카메라 ─────────────────────────
function describeCameraError(err) {
  const name = err?.name || "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
    return ["카메라 권한 거부", "주소창의 카메라 아이콘(또는 사이트 설정)에서 권한을 허용한 뒤 새로고침해 주세요."];
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError") {
    return ["카메라 없음", "연결된 카메라를 찾을 수 없습니다. 카메라 연결을 확인한 뒤 새로고침해 주세요."];
  }
  if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
    return ["카메라 사용 중", "다른 앱(화상회의, 다른 탭 등)이 카메라를 쓰고 있습니다. 종료한 뒤 새로고침해 주세요."];
  }
  return ["카메라 오류", `카메라를 시작하지 못했습니다. (${name || "알 수 없는 오류"})`];
}

function stopTracks(stream) {
  stream?.getTracks().forEach((t) => t.stop());
}

async function startCamera() {
  if (state.cam === "starting" || state.cam === "live") return;
  const id = ++state.session;
  state.cam = "starting";
  clearAlert("cam");

  if (!navigator.mediaDevices?.getUserMedia) {
    state.cam = "error";
    showAlert("cam", "지원되지 않음", "이 브라우저 또는 접속 환경(HTTPS가 아닌 주소)에서는 카메라를 사용할 수 없습니다.");
    return;
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30, max: 30 } },
    });
  } catch (err) {
    if (id !== state.session) return;
    state.cam = "error";
    const [title, text] = describeCameraError(err);
    showAlert("cam", title, text);
    return;
  }
  if (id !== state.session || state.disposed) {
    stopTracks(stream);
    return;
  }

  state.stream = stream;
  stream.getVideoTracks()[0]?.addEventListener("ended", () => {
    if (state.stream !== stream) return;
    stopCamera("error");
    showAlert("cam", "카메라 연결 끊김", "카메라를 다시 연결한 뒤 새로고침해 주세요.");
  });

  video.srcObject = stream;
  try {
    await video.play();
    if (!video.videoWidth) {
      await new Promise((res) => video.addEventListener("loadedmetadata", res, { once: true }));
    }
  } catch {
    if (id !== state.session) return;
    stopCamera("error");
    showAlert("cam", "재생 오류", "카메라 영상을 재생하지 못했습니다. 새로고침해 주세요.");
    return;
  }
  if (id !== state.session) return;
  state.lastVideoTime = -1;
  state.cam = "live";
}

function stopCamera(status = "stopped") {
  state.session++;
  stopTracks(state.stream);
  state.stream = null;
  video.pause();
  video.srcObject = null;
  state.hasPerson = false;
  smoothMask = null;
  maskImg = null;
  state.cam = status;
}

// ───────────────────────── MediaPipe 모델 ─────────────────────────
async function loadModel() {
  const loadId = ++state.modelLoadId;
  state.modelStatus = "loading";
  ui.btnRetry.hidden = true;
  clearAlert("model");
  try {
    const { FilesetResolver, ImageSegmenter } = await import(`${MP_BASE}/vision_bundle.mjs`);
    const fileset = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
    const options = (delegate) => ({
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: "VIDEO",
      outputConfidenceMasks: true,
      outputCategoryMask: false,
    });
    let segmenter;
    try {
      segmenter = await ImageSegmenter.createFromOptions(fileset, options("GPU"));
    } catch (gpuErr) {
      console.warn("GPU delegate unavailable, falling back to CPU", gpuErr);
      segmenter = await ImageSegmenter.createFromOptions(fileset, options("CPU"));
    }
    if (loadId !== state.modelLoadId || state.disposed) {
      segmenter.close();
      return;
    }
    state.model = segmenter;
    state.modelStatus = "ready";
    state.seg = "idle";
    state.segErrors = 0;
  } catch (err) {
    if (loadId !== state.modelLoadId) return;
    console.error(err);
    state.modelStatus = "error";
    ui.btnRetry.hidden = false;
    showAlert("model", "모델을 불러오지 못함", "네트워크를 확인한 뒤 ‘모델 재시도’를 눌러 주세요.");
  }
}

// ───────────────────────── 인물 분리 ─────────────────────────
const smoothstep = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

function maybeSegment(now) {
  if (!state.model || state.seg === "error" || state.cam !== "live" || document.hidden) return;
  if (video.readyState < 2 || !video.videoWidth) return;
  if (now - state.lastSegAt < state.segInterval) return;
  if (video.currentTime === state.lastVideoTime) return;
  state.lastVideoTime = video.currentTime;
  state.lastSegAt = now;

  const t0 = performance.now();
  try {
    state.model.segmentForVideo(video, now, (result) => {
      const masks = result.confidenceMasks;
      if (!masks?.length) return;
      // selfie_segmenter 는 단일 채널(인물 확률). 다중 채널이면 마지막이 인물.
      composePerson(masks[masks.length - 1]);
    });
    state.segErrors = 0;
    state.seg = "active";
  } catch (err) {
    console.error(err);
    if (++state.segErrors >= 3) {
      state.seg = "error";
      state.hasPerson = false;
      showAlert("seg", "인물 분리 오류", "‘모델 재시도’를 눌러 주세요.");
      ui.btnRetry.hidden = false;
    }
    return;
  }
  const cost = performance.now() - t0;
  state.segInterval = Math.min(MAX_SEG_INTERVAL, Math.max(BASE_SEG_INTERVAL, cost * 2.5));
  onGrid(now);
}

function composePerson(mask) {
  const mw = mask.width;
  const mh = mask.height;
  const conf = mask.getAsFloat32Array();

  if (maskCv.width !== mw || maskCv.height !== mh || !maskImg) {
    maskCv.width = mw;
    maskCv.height = mh;
    maskImg = mctx.createImageData(mw, mh);
    maskImg.data.fill(255);
    smoothMask = null;
  }
  if (!smoothMask || smoothMask.length !== conf.length) smoothMask = Float32Array.from(conf);

  // 시간 평활화(깜빡임 감소) + smoothstep(부드러운 경계)
  const d = maskImg.data;
  for (let i = 0, n = conf.length; i < n; i++) {
    const c = (smoothMask[i] = smoothMask[i] * 0.35 + conf[i] * 0.65);
    d[i * 4 + 3] = smoothstep(0.18, 0.72, c) * 255;
  }
  mctx.putImageData(maskImg, 0, 0);

  // 판정 격자: 화면에 보이는 방향(거울 모드 반영)으로 샘플링
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const gh = Math.max(1, Math.round((GW * vh) / vw));
  if (gh !== GH) {
    GH = gh;
    personGrid = new Uint8Array(GW * GH);
    if (state.wall) state.wall.grids = null;
  }
  for (let gy = 0; gy < GH; gy++) {
    const my = Math.min(mh - 1, Math.floor(((gy + 0.5) / GH) * mh));
    for (let gx = 0; gx < GW; gx++) {
      const u = (gx + 0.5) / GW;
      const mx = Math.min(mw - 1, Math.floor((state.mirror ? 1 - u : u) * mw));
      personGrid[gy * GW + gx] = smoothMask[my * mw + mx] > 0.5 ? 1 : 0;
    }
  }

  // 마스크를 만든 바로 그 프레임으로 인물 컷아웃
  const scale = Math.min(1, PERSON_MAX_W / vw);
  const w = Math.round(vw * scale);
  const h = Math.round(vh * scale);
  if (personCv.width !== w || personCv.height !== h) {
    personCv.width = w;
    personCv.height = h;
  }
  pctx.globalCompositeOperation = "copy";
  pctx.drawImage(video, 0, 0, w, h);
  pctx.globalCompositeOperation = "destination-in";
  if (SUPPORTS_FILTER) pctx.filter = `blur(${Math.max(0.6, w / 640).toFixed(2)}px)`;
  pctx.drawImage(maskCv, 0, 0, w, h);
  if (SUPPORTS_FILTER) pctx.filter = "none";
  pctx.globalCompositeOperation = "source-over";
  state.hasPerson = true;
}

// ───────────────────────── 캘리브레이션 ─────────────────────────
// 차렷 자세의 실루엣에서 머리 꼭대기, 어깨선, 어깨(팔 포함) 폭, 머리 크기를 잰다.
function measure(g) {
  const rows = [];
  let total = 0;
  for (let y = 0; y < GH; y++) {
    let c = 0, sx = 0;
    for (let x = 0; x < GW; x++) {
      if (g[y * GW + x]) { c++; sx += x; }
    }
    rows.push({ c, mid: c ? sx / c : GW / 2 });
    total += c;
  }
  if (total < GW * GH * 0.05) return null;

  const top = rows.findIndex((r) => r.c >= 3);
  if (top < 0) return null;
  let maxW = 0;
  for (let y = top; y < GH; y++) maxW = Math.max(maxW, rows[y].c);
  let sy = -1;
  for (let y = top; y < GH; y++) if (rows[y].c >= maxW * 0.8) { sy = y; break; }
  if (sy - top < GH * 0.12) return null;

  const below = [];
  for (let y = sy; y < Math.min(GH, sy + Math.max(3, (sy - top) * 0.5)); y++) below.push(rows[y]);
  const W = median(below.map((r) => r.c));
  const cx = below.reduce((a, r) => a + r.mid, 0) / below.length;

  const headRows = rows.slice(top, top + Math.max(2, Math.round((sy - top) * 0.5)));
  const headW = Math.max(...headRows.map((r) => r.c));
  const headCx = headRows.reduce((a, r) => a + r.mid, 0) / headRows.length;
  if (W < GW * 0.18 || headW >= W * 0.9) return null;

  // 격자 → 비디오 픽셀
  const kx = video.videoWidth / GW;
  const ky = video.videoHeight / GH;
  const headRx = (headW / 2) * kx;
  return {
    cx: cx * kx,
    sy: sy * ky,
    W: W * kx,
    headCx: headCx * kx,
    headCy: top * ky + headRx * 1.2,
    headRx,
    headRy: headRx * 1.2,
  };
}

function median(a) {
  const s = [...a].sort((x, y) => x - y);
  return s[Math.floor(s.length / 2)];
}

function finishCalib(samples) {
  const pick = (k) => median(samples.map((s) => s[k]));
  const m = Object.fromEntries(["cx", "sy", "W", "headCx", "headCy", "headRx", "headRy"].map((k) => [k, pick(k)]));
  // 몸 좌표계(원점 = 어깨선 중앙, 단위 = 어깨 폭)로 정리
  state.body = {
    cx: m.cx,
    sy: m.sy,
    W: m.W,
    hx: (m.headCx - m.cx) / m.W,
    hd: (m.sy - m.headCy) / m.W,
    rx: m.headRx / m.W,
    ry: m.headRy / m.W,
  };
  ui.btnCalib.hidden = false;
  startGame();
}

// ───────────────────────── 구멍 모양 ─────────────────────────
// 몸 좌표: x 오른쪽(+), y 아래(+), 원점 = 어깨선 중앙, 1 = 차렷 자세 어깨(팔 포함) 폭
const ARM = 0.17; // 팔 두께
const PAD = 0.045; // 구멍 여유
const RAD = Math.PI / 180;

const cap = (pts, w = ARM) => ({ t: "cap", pts, w });
const arm = (s, pts) => cap(pts.map(([x, y]) => [x * s, y]));
const head = (b) => [
  cap([[b.hx, -b.hd], [0, 0]], b.rx * 1.1),
  { t: "ell", x: b.hx, y: -b.hd, rx: b.rx, ry: b.ry },
];
const NARROW = { t: "box", x0: -0.37, y0: -0.05, x1: 0.37, y1: 3, r: 0.12 }; // 몸통만
const WIDE = { t: "box", x0: -0.5, y0: -0.02, x1: 0.5, y1: 3, r: 0.18 }; // 팔을 내린 몸통
const rotate = (prims, pivot, ang) => prims.map((p) => ({ ...p, pivot, ang }));

const POSES = {
  hooray: {
    name: "만세",
    prims: (b) => [...head(b), NARROW, ...[1, -1].map((s) => arm(s, [[0.3, 0.06], [0.5, -0.5], [0.58, -1.4]]))],
  },
  tee: {
    name: "T자",
    prims: (b) => [...head(b), NARROW, ...[1, -1].map((s) => arm(s, [[0.3, 0.08], [1.0, 0.06], [1.9, 0.04]]))],
  },
  upL: {
    name: "한 팔 위로",
    prims: (b) => oneUp(b, -1),
  },
  upR: {
    name: "한 팔 위로",
    prims: (b) => oneUp(b, 1),
  },
  heart: {
    name: "머리 위 손하트",
    prims: (b) => {
      const top = -b.hd - b.ry;
      return [
        ...head(b), NARROW,
        ...[1, -1].map((s) => arm(s, [[0.3, 0.06], [0.72, -0.42], [0.08, top - 0.06]])),
        { t: "ell", x: 0, y: top - 0.1, rx: 0.14, ry: 0.12 },
      ];
    },
  },
  tiltL: {
    name: "고개 기울이기",
    prims: (b) => [...rotate(head(b), [0, 0], -32 * RAD), WIDE],
  },
  tiltR: {
    name: "고개 기울이기",
    prims: (b) => [...rotate(head(b), [0, 0], 32 * RAD), WIDE],
  },
  leanL: {
    name: "몸 쏠리기",
    prims: (b) => rotate([...head(b), WIDE], [0, 1.6], -14 * RAD),
  },
  leanR: {
    name: "몸 쏠리기",
    prims: (b) => rotate([...head(b), WIDE], [0, 1.6], 14 * RAD),
  },
};

function oneUp(b, s) {
  return [
    ...head(b), NARROW,
    arm(s, [[0.3, 0.06], [0.42, -0.55], [0.45, -1.4]]),
    arm(-s, [[0.42, 0.12], [0.46, 2]]), // 내린 팔
  ];
}

// g 의 현재 변환이 "비디오 픽셀 → 대상" 이라고 가정하고 몸 좌표의 도형을 칠한다.
function paintPrims(g, prims, body, pad) {
  g.save();
  g.translate(body.cx, body.sy);
  g.scale(body.W, body.W);
  g.lineCap = "round";
  g.lineJoin = "round";
  for (const p of prims) {
    g.save();
    if (p.pivot) {
      g.translate(p.pivot[0], p.pivot[1]);
      g.rotate(p.ang);
      g.translate(-p.pivot[0], -p.pivot[1]);
    }
    g.beginPath();
    if (p.t === "cap") {
      g.lineWidth = Math.max(0.001, p.w + pad * 2);
      g.moveTo(p.pts[0][0], p.pts[0][1]);
      for (const [x, y] of p.pts.slice(1)) g.lineTo(x, y);
      g.stroke();
    } else if (p.t === "ell") {
      g.ellipse(p.x, p.y, Math.max(0.001, p.rx + pad), Math.max(0.001, p.ry + pad), 0, 0, Math.PI * 2);
      g.fill();
    } else {
      g.roundRect(p.x0 - pad, p.y0 - pad, p.x1 - p.x0 + pad * 2, p.y1 - p.y0 + pad * 2, Math.max(0, p.r + pad));
      g.fill();
    }
    g.restore();
  }
  g.restore();
}

function rasterize(prims, body, pad) {
  gridCv.width = GW;
  gridCv.height = GH;
  gctx.setTransform(GW / video.videoWidth, 0, 0, GH / video.videoHeight, 0, 0);
  gctx.fillStyle = gctx.strokeStyle = "#fff";
  paintPrims(gctx, prims, body, pad);
  const d = gctx.getImageData(0, 0, GW, GH).data;
  const out = new Uint8Array(GW * GH);
  for (let i = 0; i < out.length; i++) out[i] = d[i * 4 + 3] > 127 ? 1 : 0;
  return out;
}

// 판정 격자: 구멍 + 무시 영역(차렷 자세와 겹치는 몸통·머리는 가만히 서 있어도 채워지므로 점수에서 제외)
function wallGrids(wall) {
  if (wall.grids) return wall.grids;
  const hole = rasterize(wall.prims, state.body, PAD);
  const core = rasterize([NARROW, ...head(state.body)], state.body, 0);
  const ignore = new Uint8Array(hole.length);
  for (let i = 0; i < hole.length; i++) ignore[i] = hole[i] & core[i];
  return (wall.grids = { hole, ignore });
}

// 일치율 = 구멍 안 내 픽셀 ÷ (구멍 면적 + 구멍 밖으로 삐져나온 픽셀), 기준선 박스 안만
function evaluate(grid, wall) {
  const { hole, ignore } = wallGrids(wall);
  const v = judgeRegion();
  let inside = 0, area = 0, out = 0;
  for (let y = v.y0; y < v.y1; y++) {
    for (let x = v.x0; x < v.x1; x++) {
      const i = y * GW + x;
      if (ignore[i]) continue;
      if (hole[i]) {
        area++;
        if (grid[i]) inside++;
      } else if (grid[i]) out++;
    }
  }
  return { ratio: area ? inside / (area + out) : 0, inside, area, out };
}

// ───────────────────────── 레이아웃 ─────────────────────────
let L = { W: 1, H: 1 };
let dpr = 1;
function resize() {
  L = { W: window.innerWidth, H: window.innerHeight };
  dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
  canvas.width = Math.round(L.W * dpr);
  canvas.height = Math.round(L.H * dpr);
}

// 비디오를 화면에 cover 로 배치
function videoRect() {
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;
  const sc = Math.max(L.W / vw, L.H / vh);
  const w = vw * sc;
  const h = vh * sc;
  return { x: (L.W - w) / 2, y: (L.H - h) / 2, w, h, sc };
}

// 벽이 도착해 멈추는 자리(기준선). 아래쪽은 몸통이 지나가도록 화면 끝까지.
function wallBox() {
  const mx = Math.max(16, L.W * 0.05);
  const my = Math.max(16, L.H * 0.06);
  return { x: mx, y: my, w: L.W - mx * 2, h: L.H - my };
}

// 판정 영역 = 기준선 박스 안 (격자 좌표)
function judgeRegion() {
  const r = videoRect();
  const b = wallBox();
  const clamp = (v, n) => Math.min(n, Math.max(0, v));
  return {
    x0: clamp(Math.ceil(((b.x - r.x) / r.w) * GW), GW),
    x1: clamp(Math.floor(((b.x + b.w - r.x) / r.w) * GW), GW),
    y0: clamp(Math.ceil(((b.y - r.y) / r.h) * GH), GH),
    y1: clamp(Math.floor(((b.y + b.h - r.y) / r.h) * GH), GH),
  };
}

// ── 벽 그래픽 (화면 크기 오프스크린, 벽마다/리사이즈마다 한 번 생성) ──
let wallPattern = null;
function getPattern() {
  if (wallPattern) return wallPattern;
  const t = document.createElement("canvas");
  t.width = 80;
  t.height = 48;
  const g = t.getContext("2d");
  g.fillStyle = "#2f7cf6";
  g.fillRect(0, 0, 80, 48);
  g.strokeStyle = "rgba(10,30,80,0.45)";
  g.lineWidth = 2;
  g.beginPath();
  g.moveTo(0, 1); g.lineTo(80, 1);
  g.moveTo(0, 25); g.lineTo(80, 25);
  g.moveTo(1, 0); g.lineTo(1, 24);
  g.moveTo(41, 24); g.lineTo(41, 48);
  g.stroke();
  return (wallPattern = ctx.createPattern(t, "repeat"));
}

function wallGraphics(wall) {
  const key = `${canvas.width}x${canvas.height}|${video.videoWidth}x${video.videoHeight}`;
  if (wall.gfx?.key === key) return wall.gfx;
  const r = videoRect();
  const toScreen = (g) => g.setTransform(dpr * r.sc, 0, 0, dpr * r.sc, dpr * r.x, dpr * r.y);
  const make = () => {
    const c = document.createElement("canvas");
    c.width = canvas.width;
    c.height = canvas.height;
    return [c, c.getContext("2d")];
  };

  // 벽: 무늬 → 구멍 뚫기 → 구멍 테두리 그림자
  const [wallCv, w] = make();
  const b = wallBox();
  w.setTransform(dpr, 0, 0, dpr, 0, 0);
  w.fillStyle = getPattern();
  w.fillRect(b.x, b.y, b.w, b.h);
  w.lineWidth = 8;
  w.strokeStyle = "#1b4fb0";
  w.strokeRect(b.x + 4, b.y + 4, b.w - 8, b.h - 8);
  toScreen(w);
  w.globalCompositeOperation = "destination-out";
  w.fillStyle = w.strokeStyle = "#000";
  paintPrims(w, wall.prims, state.body, PAD);
  w.globalCompositeOperation = "source-atop";
  w.fillStyle = w.strokeStyle = "rgba(5,15,40,0.55)";
  paintPrims(w, wall.prims, state.body, PAD + 0.03);

  return (wall.gfx = { key, wallCv });
}

// ───────────────────────── 게임 진행 ─────────────────────────
function setPhase(p, now = performance.now()) {
  state.phase = p;
  state.phaseAt = now;
}

function startCalib() {
  state.calib = [];
  state.calibStart = 0;
  state.wall = null;
  ui.over.hidden = true;
  setPhase("calib");
}

function makeOrder() {
  const keys = Object.keys(POSES);
  const order = [];
  while (order.length < TOTAL_WALLS) {
    const bag = [...keys].sort(() => Math.random() - 0.5);
    for (const k of bag) {
      // 같은 모양(좌/우 포함)이 연달아 나오지 않게
      const prev = order[order.length - 1];
      if (prev && POSES[prev].name === POSES[k].name) continue;
      order.push(k);
      if (order.length === TOTAL_WALLS) break;
    }
  }
  return order;
}

function startGame() {
  state.order = makeOrder();
  state.idx = 0;
  state.results = [];
  state.score = 0;
  state.lives = LIVES;
  state.match = 0;
  ui.over.hidden = true;
  loadWall(0);
  setPhase("ready");
}

function loadWall(i) {
  const key = state.order[i];
  const pose = POSES[key];
  const dur = APPROACH_FIRST + (APPROACH_LAST - APPROACH_FIRST) * (i / (TOTAL_WALLS - 1));
  state.wall = { key, prims: pose.prims(state.body), dur, grids: null, gfx: null };
}

function judge(now) {
  const e = evaluate(personGrid, state.wall);
  const grade = e.ratio >= PERFECT_AT ? "perfect" : e.ratio >= GOOD_AT ? "good" : "hit";
  state.score += POINTS[grade];
  state.results.push(grade);
  if (grade === "hit") state.lives--;
  state.last = { grade, ratio: e.ratio, snapshot: personGrid.slice() };
  setPhase("result", now);
}

function finishGame() {
  setPhase("over");
  const n = (g) => state.results.filter((r) => r === g).length;
  ui.overScore.textContent = state.score;
  ui.overDetail.textContent = `PERFECT ${n("perfect")} · GOOD ${n("good")} · 쾅 ${n("hit")}`;
  ui.overRank.textContent =
    state.lives <= 0 ? `목숨을 모두 잃었어요 (벽 ${state.results.length}개 도전)`
    : state.score >= 800 ? "벽이 당신을 피해 갑니다 🧱✨"
    : state.score >= 500 ? "꽤 유연하시네요!"
    : state.score >= 200 ? "몸이 좀 굳으셨군요. 한 판 더?"
    : "벽이랑 친해지셨네요…";
  ui.over.hidden = false;
  ui.btnAgain.focus();
}

function onGrid(now) {
  if (state.phase === "calib") {
    const m = measure(personGrid);
    if (!m) {
      state.calib = [];
      state.calibStart = 0;
      return;
    }
    if (!state.calibStart) state.calibStart = now;
    state.calib.push(m);
    if (now - state.calibStart >= CALIB_TIME && state.calib.length >= 8) finishCalib(state.calib.slice(-20));
  } else if (state.phase === "play") {
    state.match = evaluate(personGrid, state.wall).ratio;
  }
}

function update(now) {
  const dt = (now - state.phaseAt) / 1000;
  if (state.phase === "ready" && dt >= READY_TIME) {
    setPhase("play", now);
  } else if (state.phase === "play" && dt >= state.wall.dur) {
    judge(now);
  } else if (state.phase === "result" && dt >= RESULT_TIME) {
    state.idx++;
    if (state.idx < TOTAL_WALLS && state.lives > 0) {
      loadWall(state.idx);
      state.match = 0;
      setPhase("play", now);
    } else {
      finishGame();
    }
  }
}

// ───────────────────────── 렌더링 ─────────────────────────
function drawMirrored(src, r) {
  ctx.save();
  if (state.mirror) {
    ctx.translate(r.x + r.w, r.y);
    ctx.scale(-1, 1);
    ctx.drawImage(src, 0, 0, r.w, r.h);
  } else {
    ctx.drawImage(src, r.x, r.y, r.w, r.h);
  }
  ctx.restore();
}

const hitCv = document.createElement("canvas");
const hctx = hitCv.getContext("2d");
function drawHits(snapshot, wall, r) {
  const { hole, ignore } = wallGrids(wall);
  hitCv.width = GW;
  hitCv.height = GH;
  const img = hctx.createImageData(GW, GH);
  const v = judgeRegion();
  for (let i = 0; i < snapshot.length; i++) {
    const x = i % GW;
    const y = (i - x) / GW;
    if (x < v.x0 || x >= v.x1 || y < v.y0 || y >= v.y1) continue;
    if (snapshot[i] && !hole[i] && !ignore[i]) {
      img.data[i * 4] = 255;
      img.data[i * 4 + 1] = 60;
      img.data[i * 4 + 2] = 80;
      img.data[i * 4 + 3] = 210;
    }
  }
  hctx.putImageData(img, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(hitCv, r.x, r.y, r.w, r.h);
  ctx.restore();
}

function render(now) {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const bg = ctx.createLinearGradient(0, 0, 0, L.H);
  bg.addColorStop(0, "#16203a");
  bg.addColorStop(1, "#0b0f18");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, L.W, L.H);

  const live = state.cam === "live" && video.videoWidth;
  const r = videoRect();
  if (live) {
    ctx.globalAlpha = 0.22; // 배경으로 원본을 옅게
    drawMirrored(video, r);
    ctx.globalAlpha = 1;
    if (state.hasPerson) drawMirrored(personCv, r);
  }

  const wall = state.wall;
  const p = state.phase;
  if (live && wall && state.body && (p === "ready" || p === "play" || p === "result")) {
    const gfx = wallGraphics(wall);
    const prog = p === "play" ? Math.min(1, (now - state.phaseAt) / 1000 / wall.dur) : p === "result" ? 1 : 0;
    // 원근: 거리 z 가 일정하게 줄어들면 크기는 1/z 로 점점 빨리 커진다
    const s = 1 / (1 + (WALL_DEPTH - 1) * (1 - prog));
    const ax = r.x + (state.body.cx) * r.sc;
    const ay = r.y + (state.body.sy - state.body.W * 0.3) * r.sc;
    ctx.save();
    ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * ax * (1 - s), dpr * ay * (1 - s));
    ctx.globalAlpha = p === "result" ? 0.92 : 0.3 + 0.55 * prog;
    ctx.drawImage(gfx.wallCv, 0, 0, L.W, L.H);
    ctx.restore();

    if (p === "result") drawHits(state.last.snapshot, wall, r);

    // 기준선: 벽이 이 박스에 꼭 맞으면 도착
    const b = wallBox();
    ctx.save();
    ctx.setLineDash([14, 10]);
    ctx.lineWidth = 3;
    ctx.strokeStyle = p === "result" ? "rgba(255,255,255,0.35)" : `rgba(255,255,255,${0.55 + 0.25 * prog})`;
    ctx.strokeRect(b.x, b.y, b.w, b.h + 4); // 아래 변은 화면 밖으로
    ctx.restore();
  }

  drawUI(now);
}

let lastHud = "";
function drawUI(now) {
  const p = state.phase;
  const inGame = p === "ready" || p === "play" || p === "result" || p === "over";

  const hudKey = `${inGame}|${state.idx}|${state.score}|${state.lives}|${p}`;
  if (hudKey !== lastHud) {
    lastHud = hudKey;
    ui.hud.hidden = !inGame;
    ui.wall.textContent = `벽 ${Math.min(state.idx + 1, TOTAL_WALLS)}/${TOTAL_WALLS}`;
    ui.score.textContent = `${state.score}점`;
    ui.lives.hidden = !inGame;
    ui.lives.textContent = "♥".repeat(Math.max(0, state.lives)) + "♡".repeat(LIVES - Math.max(0, state.lives));
    ui.lives.setAttribute("aria-label", `목숨 ${state.lives}개`);
    ui.meter.hidden = p !== "play";
  }
  if (p === "play") {
    const m = state.match;
    ui.meterFill.style.width = `${Math.min(100, m * 100).toFixed(0)}%`;
    ui.meterFill.style.background = m >= PERFECT_AT ? "var(--perfect)" : m >= GOOD_AT ? "var(--good)" : "var(--hit)";
    ui.meterText.textContent = `일치율 ${(m * 100).toFixed(0)}%`;
  }

  // 가운데 메시지
  if (p === "intro" || p === "over") return setMsg("", "");
  if (state.cam === "starting" || state.cam === "idle") return setMsg("cam", `<span class="sub">카메라 권한을 허용해 주세요</span>`);
  if (state.cam !== "live") return setMsg("", "");
  if (state.modelStatus === "loading") return setMsg("model", `<span class="sub">인물 분리 모델 불러오는 중…</span>`);
  if (state.modelStatus === "error" || state.seg === "error") return setMsg("", "");

  if (p === "calib") {
    const pct = state.calibStart ? Math.min(100, ((now - state.calibStart) / CALIB_TIME) * 100) : 0;
    const key = `calib${Math.round(pct / 5)}`;
    return setMsg(key,
      `<span class="big">차렷!</span>` +
      `<span class="sub">${state.calibStart ? "그대로 멈춰 주세요…" : "머리부터 가슴까지 화면에 들어오게 팔을 내리고 서세요"}</span>` +
      `<span class="bar"><i style="width:${pct.toFixed(0)}%"></i></span>`);
  }
  if (p === "ready") return setMsg("ready", `<span class="big">준비!</span><span class="sub">다가오는 벽의 구멍 모양대로 자세를 잡으세요</span>`);
  if (p === "result") {
    const { grade, ratio } = state.last;
    const label = grade === "perfect" ? "PERFECT!" : grade === "good" ? "GOOD" : "쾅!";
    const sub = grade === "hit" ? `벽에 부딪혔어요 · 일치율 ${(ratio * 100).toFixed(0)}%` : `+${POINTS[grade]}점 · 일치율 ${(ratio * 100).toFixed(0)}%`;
    return setMsg(`res${state.idx}`, `<span class="big ${grade}">${label}</span><span class="sub">${sub}</span>`);
  }
  setMsg("", "");
}

function loop(now) {
  if (state.disposed) return;
  maybeSegment(now);
  update(now);
  render(now);
  requestAnimationFrame(loop);
}

// ───────────────────────── 이벤트 / 정리 ─────────────────────────
ui.btnStart.addEventListener("click", () => {
  ui.intro.hidden = true;
  startCamera();
  startCalib();
});

ui.btnAgain.addEventListener("click", startGame);

ui.btnCalib.addEventListener("click", startCalib);

ui.btnMirror.addEventListener("click", () => {
  state.mirror = !state.mirror;
  ui.btnMirror.setAttribute("aria-pressed", String(state.mirror));
  ui.btnMirror.textContent = `거울 모드 ${state.mirror ? "ON" : "OFF"}`;
  // 측정값과 구멍은 화면 기준이므로 좌우를 뒤집어 준다
  if (state.body && video.videoWidth) {
    state.body.cx = video.videoWidth - state.body.cx;
    state.body.hx = -state.body.hx;
    if (state.wall) loadWallKeep();
  }
  smoothMask = null;
});

// 현재 벽을 그대로 두고 도형만 다시 계산
function loadWallKeep() {
  const w = state.wall;
  w.prims = POSES[w.key].prims(state.body);
  w.grids = null;
  w.gfx = null;
}

ui.btnRetry.addEventListener("click", () => {
  clearAlert("seg");
  if (state.modelStatus === "ready" && state.seg === "error") {
    state.seg = "idle";
    state.segErrors = 0;
    ui.btnRetry.hidden = true;
    return;
  }
  state.model?.close();
  state.model = null;
  loadModel();
});

window.addEventListener("resize", resize);

function dispose() {
  if (state.disposed) return;
  state.disposed = true;
  stopCamera();
  state.modelLoadId++;
  try {
    state.model?.close();
  } catch {}
  state.model = null;
}
window.addEventListener("pagehide", (e) => {
  if (!e.persisted) dispose();
  else stopCamera();
});
window.addEventListener("pageshow", (e) => {
  if (e.persisted && !state.disposed && state.phase !== "intro") startCamera();
});

resize();
requestAnimationFrame(loop);
loadModel(); // 소개 화면을 보는 동안 모델을 미리 받는다
