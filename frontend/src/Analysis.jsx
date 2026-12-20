import { useState, useEffect, useRef } from "react";
import { useFiles } from "./FileContent.jsx";
import { API_URL, MEDIA_ERRORS, errorFromResponse } from "./api.js";

import "./Analysis.css";
import "./Results.css";          // must come after Analysis.css
import AnalysisShell, { VideoThumb } from "./AnalysisShell.jsx";

const formatSize = (bytes) => {
    if (!bytes) return "";
    if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

// Transition timing (ms). COVER_MS is a little shorter than the 1.2 s grass slide in Results.css,
// so the results fade in just as the green finishes covering the screen.
const COVER_MS = 1000;
const LEAVE_MS = 380;

// Badminton half court, in metres (BWF). Net at y = 0.
const COURT_W = 6.10;
const HALF_L = 6.70;
const SINGLES_INSET = 0.46;
const SHORT_SERVICE = 1.98;
const LONG_SERVICE = HALF_L - 0.76;

const COURT_LINES = [
    [0, SHORT_SERVICE, COURT_W, SHORT_SERVICE],
    [0, LONG_SERVICE, COURT_W, LONG_SERVICE],
    [0, HALF_L, COURT_W, HALF_L],
    [0, 0, 0, HALF_L],
    [SINGLES_INSET, 0, SINGLES_INSET, HALF_L],
    [COURT_W - SINGLES_INSET, 0, COURT_W - SINGLES_INSET, HALF_L],
    [COURT_W, 0, COURT_W, HALF_L],
    [COURT_W / 2, SHORT_SERVICE, COURT_W / 2, HALF_L],
];

// Same colours as the exported video (PALETTE in utils/render.py, as RGB)
const PLAYER_COLOURS = ["#e74c3c", "#2ecc71", "#3498db", "#f1c40f",  "#9b59b6", "#1abc9c", "#e67e22", "#34b6c1"];

// Detection boxes get a colour per class (bright, so black label text stays readable)
const DET_COLOURS = ["#00e5ff", "#ffea00", "#ff4081", "#76ff03", "#ff9100", "#e040fb"];

const colourFor = (id) => PLAYER_COLOURS[(id ?? 0) % PLAYER_COLOURS.length];

const FONT_PIXEL = '"Press Start 2P", "Courier New", monospace';

// Court map: pixels per metre, metres of margin around the court
const MAP_S = 90;
const MAP_PAD = 0.45;
const MAP_W = Math.round((COURT_W + 2 * MAP_PAD) * MAP_S);
const MAP_H = Math.round((HALF_L + 2 * MAP_PAD) * MAP_S);

// Heatmap: same idea, tighter margin
const HEAT_S = 80;
const HEAT_PAD = 0.25;
const HEAT_CELL = 0.25;      // heatmap cell size in metres
const HEAT_W = Math.round((COURT_W + 2 * HEAT_PAD) * HEAT_S);
const HEAT_H = Math.round((HALF_L + 2 * HEAT_PAD) * HEAT_S);

const TRAIL_SECONDS = 1.5;   // how much recent movement the court map shows as a tail
const MAX_GAP_S = 1.0;       // never interpolate or hold a result across a gap longer than this

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

// Draggable divider between the court map and the video + heatmap column
const SPLIT_DEFAULT = 0.48;   // share of the width given to the court map
const SPLIT_MIN = 0.3;
const SPLIT_MAX = 0.68;
const SPLIT_GUTTER = 40;      // px, must match the middle column in Results.css

function project(H, x, y) {
    const w = H[6] * x + H[7] * y + H[8];
    return [
        (H[0] * x + H[1] * y + H[2]) / w,
        (H[3] * x + H[4] * y + H[5]) / w,
    ];
}

// The court matrix at a video time: blend the two surrounding analysed frames
function homographyAt(frames, index, time) {
    if (frames.length === 0) return null;
    if (index < 0) return frames[0].H;
    const a = frames[index];
    const b = frames[index + 1];
    if (!b) return a.H;
    const span = b.t - a.t;
    if (span <= 0 || span > MAX_GAP_S) return a.H;
    const k = (time - a.t) / span;
    const H = a.H.map((v, i) => v + (b.H[i] - v) * k);
    return H.map(v => v / H[8]);
}

// Index of the last analysed frame with t <= time (frames are sorted by t); -1 if none
function findRecord(frames, time) {
    let lo = 0;
    let hi = frames.length - 1;
    let answer = -1;
    while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (frames[mid].t <= time) {
            answer = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return answer;
}

// Players at a video time. The backend analyses a few frames per second, so positions and
// boxes between two analysed frames are interpolated to keep everything moving smoothly.
function playersAt(frames, index, time) {
    if (index < 0) return [];
    const a = frames[index];
    if (time - a.t > MAX_GAP_S) return [];          // nobody tracked for a while

    const b = frames[index + 1];
    const span = b ? b.t - a.t : 0;
    const k = b && span > 0 && span <= MAX_GAP_S ? (time - a.t) / span : 0;

    return a.players.map(p => {
        const next = k > 0 ? b.players.find(o => o.id === p.id) : null;
        if (!next) return p;
        return {
            id: p.id,
            x: p.x + (next.x - p.x) * k,
            y: p.y + (next.y - p.y) * k,
            box: p.box.map((v, i) => v + (next.box[i] - v) * k),
        };
    });
}

// Recent positions per player, newest first
function trailsUntil(frames, index, time) {
    const trails = new Map();
    for (let j = index; j >= 0 && frames[j].t >= time - TRAIL_SECONDS; j--) {
        for (const p of frames[j].players) {
            if (!trails.has(p.id)) trails.set(p.id, []);
            trails.get(p.id).push(p);
        }
    }
    return trails;
}

/* ------------------------------------------------------ court drawing ---- */

// Grass floor with mown stripes
function paintFloor(ctx, S, pad, outside = true) {
    const W = (COURT_W + 2 * pad) * S;
    const H = (HALF_L + 2 * pad) * S;
    const x0 = pad * S;
    const y0 = pad * S;

    ctx.clearRect(0, 0, W, H);
    if (outside) {
        ctx.fillStyle = "#0f4d2b";
        ctx.fillRect(0, 0, W, H);
    }

    ctx.fillStyle = "#1f7a42";
    ctx.fillRect(x0, y0, COURT_W * S, HALF_L * S);

    ctx.fillStyle = "rgba(255, 255, 255, 0.05)";
    const band = (HALF_L / 10) * S;
    for (let i = 0; i < 10; i += 2) ctx.fillRect(x0, y0 + i * band, COURT_W * S, band);
}

// Court lines and the net (net at the top)
function paintMarkings(ctx, S, pad, label) {
    const k = S / 50;
    const px = (x, y) => [(x + pad) * S, (y + pad) * S];

    ctx.strokeStyle = "#f4f9ff";
    ctx.lineWidth = Math.max(2, 1.6 * k);
    ctx.lineCap = "butt";
    for (const [x1, y1, x2, y2] of COURT_LINES) {
        const [ax, ay] = px(x1, y1);
        const [bx, by] = px(x2, y2);
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.stroke();
    }

    const over = Math.min(0.25, pad * 0.7);
    const [nx1, ny] = px(-over, 0);
    const [nx2] = px(COURT_W + over, 0);

    ctx.fillStyle = "#d6e2f5";
    ctx.fillRect(nx1, ny - 3 * k, nx2 - nx1, 6 * k);
    ctx.fillStyle = "rgba(244, 249, 255, 0.4)";
    for (let x = nx1; x < nx2; x += 8 * k) ctx.fillRect(x, ny + 3 * k, 4 * k, 3 * k);
    ctx.fillStyle = "#ff4d7a";
    ctx.fillRect(nx1 - 3 * k, ny - 7 * k, 6 * k, 14 * k);
    ctx.fillRect(nx2 - 3 * k, ny - 7 * k, 6 * k, 14 * k);

    if (label) {
        ctx.fillStyle = "#f4f9ff";
        ctx.font = `${Math.round(8 * k)}px ${FONT_PIXEL}`;
        ctx.textBaseline = "bottom";
        ctx.fillText("NET", nx1 + 10 * k, ny - 10 * k);
        ctx.textBaseline = "alphabetic";
    }
}

// cyan -> amber -> pink, matching the page palette
const HEAT_STOPS = [
    [0, [63, 224, 255]],
    [0.5, [255, 200, 61]],
    [1, [255, 77, 122]],
];

function heatColour(t) {
    const [a, b] = t < 0.5 ? [HEAT_STOPS[0], HEAT_STOPS[1]] : [HEAT_STOPS[1], HEAT_STOPS[2]];
    const k = (t - a[0]) / (b[0] - a[0]);
    const [r, g, bl] = a[1].map((v, i) => Math.round(v + (b[1][i] - v) * k));
    return `rgba(${r}, ${g}, ${bl}, ${(0.25 + 0.7 * t).toFixed(3)})`;
}

/* ------------------------------------------------------ video overlay ---- */

// Transparent canvas on top of the video. It is the size of the analysed frames, so every
// box from the JSON is drawn at its own pixel position and the browser scales it with the video.
function VideoOverlay({ data, videoRef, showDetections, showPlayers, showCourt }) {

    const canvasRef = useRef(null);
    const [frameW, frameH] = data.frame_size;

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");

        const frames = data.frames;
        const unit = frameH / 720;                  // strokes and text scale with the frame

        let request = 0;
        let lastTime = -1;

        const draw = () => {
            const video = videoRef.current;
            const time = video ? video.currentTime : 0;

            // Only redraw when the video moved (playing, seeking or scrubbing)
            if (time !== lastTime) {
                lastTime = time;
                ctx.clearRect(0, 0, frameW, frameH);
                ctx.lineJoin = "round";

                const index = findRecord(frames, time);

                // Court lines, projected with the matrix of THIS moment of the video
                if (showCourt) {
                    const H = homographyAt(frames, index, time);
                    if (H) {
                        ctx.strokeStyle = "#00dcff";
                        ctx.lineWidth = Math.max(1, 1.5 * unit);
                        for (const [x1, y1, x2, y2] of COURT_LINES) {
                            const a = project(H, x1, y1);
                            const b = project(H, x2, y2);
                            if (!a.every(Number.isFinite) || !b.every(Number.isFinite)) continue;
                            ctx.beginPath();
                            ctx.moveTo(a[0], a[1]);
                            ctx.lineTo(b[0], b[1]);
                            ctx.stroke();
                        }
                    }
                }

                // Every vision.pt detection of the latest analysed frame
                if (showDetections && index >= 0 && time - frames[index].t <= MAX_GAP_S) {
                    const lineW = Math.max(3, 4 * unit);
                    const fontPx = Math.max(14, 22 * unit);
                    const padX = 6 * unit;
                    const padY = 4 * unit;

                    ctx.font = `bold ${fontPx}px sans-serif`;
                    ctx.textBaseline = "middle";
                    ctx.lineWidth = lineW;

                    for (const [cls, conf, x1, y1, x2, y2] of frames[index].det) {
                        const colour = DET_COLOURS[cls % DET_COLOURS.length];

                        ctx.strokeStyle = colour;
                        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

                        // Label on a solid chip so it never disappears into the video
                        const text = `${data.classes[cls] ?? cls} ${conf.toFixed(2)}`;
                        const chipW = ctx.measureText(text).width + 2 * padX;
                        const chipH = fontPx + 2 * padY;
                        const chipY = y1 - chipH >= 0 ? y1 - chipH : y1;   // flip inside if at the top edge

                        ctx.fillStyle = colour;
                        ctx.fillRect(x1 - lineW / 2, chipY, chipW, chipH);
                        ctx.fillStyle = "#000000";
                        ctx.fillText(text, x1 - lineW / 2 + padX, chipY + chipH / 2);
                    }
                    ctx.textBaseline = "alphabetic";
                }

                // Tracked players on the court, with their court position
                if (showPlayers) {
                    for (const p of playersAt(frames, index, time)) {
                        const [x1, y1, x2, y2] = p.box;
                        const colour = colourFor(p.id);

                        ctx.strokeStyle = colour;
                        ctx.lineWidth = Math.max(4, 5 * unit);
                        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

                        // Foot point: midpoint of the bottom edge of the box
                        const fx = (x1 + x2) / 2;
                        ctx.fillStyle = "#000000";
                        ctx.beginPath();
                        ctx.arc(fx, y2, 9 * unit, 0, 2 * Math.PI);
                        ctx.fill();
                        ctx.fillStyle = "#ffff00";
                        ctx.beginPath();
                        ctx.arc(fx, y2, 6 * unit, 0, 2 * Math.PI);
                        ctx.fill();

                        const label = `P${p.id}  ${p.x.toFixed(2)}, ${p.y.toFixed(2)} m`;
                        const labelY = Math.max(24 * unit, y1 - 10 * unit);
                        ctx.font = `bold ${Math.max(14, 24 * unit)}px sans-serif`;
                        ctx.lineWidth = 6 * unit;
                        ctx.strokeStyle = "#000000";
                        ctx.strokeText(label, x1, labelY);
                        ctx.fillStyle = colour;
                        ctx.fillText(label, x1, labelY);
                    }
                }

            }

            request = requestAnimationFrame(draw);
        };
        draw();
        return () => cancelAnimationFrame(request);

    }, [data, videoRef, showDetections, showPlayers, showCourt, frameW, frameH]);

    return (
        <canvas
            ref={canvasRef}
            width={frameW}
            height={frameH}
            style={{ position: "absolute", left: 0, top: 0, width: "100%", height: "100%",
                     objectFit: "contain", pointerEvents: "none" }}
        />
    );
}

/* ----------------------------------------------------------- court map --- */

// Top-down court that follows the video: it reads the video's current time and draws
// where each player was at that moment (from the same JSON).
function MiniCourt({ frames, videoRef }) {

    const canvasRef = useRef(null);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        const k = MAP_S / 50;

        // The static court is painted once and copied in on every redraw
        const base = document.createElement("canvas");
        base.width = MAP_W;
        base.height = MAP_H;
        const baseCtx = base.getContext("2d");
        const paintBase = () => {
            paintFloor(baseCtx, MAP_S, MAP_PAD, false);   // no backdrop: the court lies on the grass
            paintMarkings(baseCtx, MAP_S, MAP_PAD, true);
        };
        paintBase();

        const px = (x, y) => [(x + MAP_PAD) * MAP_S, (y + MAP_PAD) * MAP_S];
        // Players slightly outside the court are pinned to the edge of the drawing
        const pxClamped = (x, y) => px(
            clamp(x, -MAP_PAD, COURT_W + MAP_PAD),
            clamp(y, -MAP_PAD, HALF_L + MAP_PAD)
        );

        let request = 0;
        let lastTime = -1;

        // the pixel font may still be loading the first time: repaint once it is there
        document.fonts?.ready.then(() => {
            paintBase();
            lastTime = -1;
        });

        const draw = () => {
            const video = videoRef.current;
            const time = video ? video.currentTime : 0;

            if (time !== lastTime) {
                lastTime = time;
                ctx.drawImage(base, 0, 0);

                const index = findRecord(frames, time);

                // Tails
                if (index >= 0) {
                    ctx.lineCap = "round";
                    ctx.lineJoin = "round";
                    for (const [id, points] of trailsUntil(frames, index, time)) {
                        if (points.length < 2) continue;
                        ctx.strokeStyle = colourFor(id);
                        ctx.globalAlpha = 0.55;
                        ctx.lineWidth = 3 * k;
                        ctx.beginPath();
                        points.forEach((p, n) => {
                            const [x, y] = pxClamped(p.x, p.y);
                            if (n === 0) ctx.moveTo(x, y);
                            else ctx.lineTo(x, y);
                        });
                        ctx.stroke();
                        ctx.globalAlpha = 1;
                    }
                }

                // Players
                for (const p of playersAt(frames, index, time)) {
                    const [x, y] = pxClamped(p.x, p.y);
                    const colour = colourFor(p.id);

                    ctx.globalAlpha = 0.3;
                    ctx.strokeStyle = colour;
                    ctx.lineWidth = 2 * k;
                    ctx.beginPath();
                    ctx.arc(x, y, 13 * k, 0, 2 * Math.PI);
                    ctx.stroke();
                    ctx.globalAlpha = 1;

                    ctx.fillStyle = "#0a1128";
                    ctx.beginPath();
                    ctx.arc(x, y, 8 * k, 0, 2 * Math.PI);
                    ctx.fill();
                    ctx.fillStyle = colour;
                    ctx.beginPath();
                    ctx.arc(x, y, 6 * k, 0, 2 * Math.PI);
                    ctx.fill();

                    ctx.font = `${Math.round(8 * k)}px ${FONT_PIXEL}`;
                    ctx.lineWidth = 4 * k;
                    ctx.strokeStyle = "#0a1128";
                    ctx.strokeText(`P${p.id}`, x + 12 * k, y + 4 * k);
                    ctx.fillStyle = "#f4f9ff";
                    ctx.fillText(`P${p.id}`, x + 12 * k, y + 4 * k);
                }
            }

            request = requestAnimationFrame(draw);
        };

        draw();
        return () => cancelAnimationFrame(request);

    }, [frames, videoRef]);

    return <canvas ref={canvasRef} width={MAP_W} height={MAP_H} />;
}

// Where one player spent time on the court (net at the top)
function CourtHeatmap({ frames, playerId }) {

    const canvasRef = useRef(null);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || playerId === null) return;
        const ctx = canvas.getContext("2d");

        const draw = () => {
            const cols = Math.ceil(COURT_W / HEAT_CELL);
            const rows = Math.ceil(HALF_L / HEAT_CELL);
            const grid = new Array(cols * rows).fill(0);
            let max = 0;

            for (const frame of frames) {
                for (const p of frame.players) {
                    if (p.id !== playerId) continue;
                    const cx = Math.floor(p.x / HEAT_CELL);
                    const cy = Math.floor(p.y / HEAT_CELL);
                    if (cx < 0 || cy < 0 || cx >= cols || cy >= rows) continue;
                    const i = cy * cols + cx;
                    grid[i] += 1;
                    if (grid[i] > max) max = grid[i];
                }
            }

            paintFloor(ctx, HEAT_S, HEAT_PAD);

            if (max > 0) {
                for (let cy = 0; cy < rows; cy++) {
                    for (let cx = 0; cx < cols; cx++) {
                        const count = grid[cy * cols + cx];
                        if (!count) continue;
                        ctx.fillStyle = heatColour(Math.sqrt(count / max));
                        ctx.fillRect(
                            (HEAT_PAD + cx * HEAT_CELL) * HEAT_S,
                            (HEAT_PAD + cy * HEAT_CELL) * HEAT_S,
                            HEAT_CELL * HEAT_S,
                            HEAT_CELL * HEAT_S
                        );
                    }
                }
            }

            paintMarkings(ctx, HEAT_S, HEAT_PAD, false);
        };

        draw();

    }, [frames, playerId]);

    return <canvas ref={canvasRef} width={HEAT_W} height={HEAT_H} />;
}

// Front / mid / rear split as one coloured bar
function ZoneBar({ zones }) {
    const parts = [["front", "Front"], ["mid", "Mid"], ["rear", "Rear"]];
    return (
        <div className="ga-zones">
            <div className="ga-zonebar">
                {parts.map(([key, label]) => (
                    <span
                        key={key}
                        className={`ga-zone ga-zone--${key}`}
                        style={{ flexGrow: zones[key] }}
                        title={`${label} ${Math.round(zones[key] * 100)}%`}
                    />
                ))}
            </div>
            <div className="ga-zonekey">
                {parts.map(([key, label]) => (
                    <span key={key} className={`is-${key}`}>
                        {label} {Math.round(zones[key] * 100)}%
                    </span>
                ))}
            </div>
        </div>
    );
}

function toCsv(frames) {
    const rows = ["frame,time_s,player_id,x_m,y_m"];
    for (const f of frames) {
        for (const p of f.players) {
            rows.push(`${f.frame},${f.t},${p.id},${p.x},${p.y}`);
        }
    }
    return rows.join("\n");
}

// Offer a Blob as a download. Revoke later: some browsers cancel a download whose URL is revoked at once.
function saveBlob(name, blob) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
}

/* -------------------------------------------------------- results view --- */

// Two snapping pages drawn on top of the grass:
//   1. court map | video with the inference + heatmap
//   2. player stats and exports
function ResultStage({ item, data, leaving }) {

    const videoRef = useRef(null);
    const pagesRef = useRef(null);
    const liveRef = useRef(null);
    const statsRef = useRef(null);

    const [videoUrl, setVideoUrl] = useState("");
    const [videoError, setVideoError] = useState("");
    const [page, setPage] = useState(0);

    const players = data.summary.players;
    const warnings = data.warnings ?? [];
    const [playerId, setPlayerId] = useState(players.length > 0 ? players[0].id : null);
    const selected = players.find(p => p.id === playerId) ?? players[0] ?? null;

    const [showDetections, setShowDetections] = useState(true);
    const [showPlayers, setShowPlayers] = useState(true);
    const [showCourt, setShowCourt] = useState(true);

    const [exporting, setExporting] = useState(false);
    const [exportError, setExportError] = useState("");

    const baseName = item.file.name.replace(/\.[^.]+$/, "");
    const [frameW, frameH] = data.frame_size;
    const duration = data.frames.length > 0 ? data.frames[data.frames.length - 1].t : 0;

        const videoBoxRef = useRef(null);
    const [isFullscreen, setIsFullscreen] = useState(false);

    useEffect(() => {
        const onChange = () => {
            const el = document.fullscreenElement || document.webkitFullscreenElement;
            setIsFullscreen(el === videoBoxRef.current);
        };
        document.addEventListener("fullscreenchange", onChange);
        document.addEventListener("webkitfullscreenchange", onChange);
        return () => {
            document.removeEventListener("fullscreenchange", onChange);
            document.removeEventListener("webkitfullscreenchange", onChange);
        };
    }, []);

    // Fullscreen the wrapper (video + overlay canvas), not just the <video>
    const toggleFullscreen = () => {
        const box = videoBoxRef.current;
        if (!box) return;
        const current = document.fullscreenElement || document.webkitFullscreenElement;
        if (current) {
            (document.exitFullscreen || document.webkitExitFullscreen).call(document);
        } else if (box.requestFullscreen) {
            box.requestFullscreen();
        } else if (box.webkitRequestFullscreen) {
            box.webkitRequestFullscreen();
        } else if (videoRef.current?.webkitEnterFullscreen) {
            videoRef.current.webkitEnterFullscreen();   // iPhone Safari: video only, no overlay
        }
    };

    // The video is played from the file the person uploaded: nothing comes back from the server
    useEffect(() => {
        const url = URL.createObjectURL(item.file);
        setVideoUrl(url);
        return () => URL.revokeObjectURL(url);
    }, [item.file]);

    // Snap between the pages only when the stats page fits on one screen
    const [canSnap, setCanSnap] = useState(false);

    useEffect(() => {
        const pages = pagesRef.current;
        const stats = statsRef.current;
        if (!pages || !stats) return undefined;

        const measure = () => setCanSnap(stats.offsetHeight <= pages.clientHeight + 1);
        measure();

        const observer = new ResizeObserver(measure);
        observer.observe(pages);
        observer.observe(stats);
        return () => observer.disconnect();
    }, []);

    // Which page is in view (drives the pager dots)
    const handleScroll = () => {
        const pages = pagesRef.current;
        const stats = statsRef.current;
        if (!pages || !stats) return;
        setPage(stats.offsetTop - pages.scrollTop < pages.clientHeight * 0.5 ? 1 : 0);
    };

    const goTo = (index) => {
        const pages = pagesRef.current;
        const target = [liveRef, statsRef][index].current;
        if (pages && target) pages.scrollTo({ top: target.offsetTop, behavior: "smooth" });
    };

    const showHeatmapFor = (id) => {
        setPlayerId(id);
        goTo(0);
    };

    // Divider between the court map and the right column
    const gridRef = useRef(null);
    const [split, setSplit] = useState(SPLIT_DEFAULT);
    const [dragging, setDragging] = useState(false);

    const moveSplit = (clientX) => {
        const grid = gridRef.current;
        if (!grid) return;
        const rect = grid.getBoundingClientRect();
        const usable = rect.width - SPLIT_GUTTER;
        setSplit(clamp((clientX - rect.left - SPLIT_GUTTER / 2) / usable, SPLIT_MIN, SPLIT_MAX));
    };

    const handleSplitDown = (event) => {
        event.currentTarget.setPointerCapture(event.pointerId);
        setDragging(true);
        moveSplit(event.clientX);
    };

    const handleSplitMove = (event) => {
        if (dragging) moveSplit(event.clientX);
    };

    const handleSplitKey = (event) => {
        const step = event.shiftKey ? 0.06 : 0.025;
        if (event.key === "ArrowLeft") setSplit(v => clamp(v - step, SPLIT_MIN, SPLIT_MAX));
        else if (event.key === "ArrowRight") setSplit(v => clamp(v + step, SPLIT_MIN, SPLIT_MAX));
        else if (event.key === "Home") setSplit(SPLIT_MIN);
        else if (event.key === "End") setSplit(SPLIT_MAX);
        else if (event.key === "Enter") setSplit(SPLIT_DEFAULT);
        else return;
        event.preventDefault();
    };

    // Draw the stored annotations onto the video on the server. No detection is run again.
    const handleExport = async () => {

        setExporting(true);
        setExportError("");

        try {

            const formData = new FormData();
            formData.append("video", item.file);
            // The analysis goes up as a FILE part: ordinary form fields are limited to 1 MB
            formData.append("data",
                new Blob([JSON.stringify(data)], { type: "application/json" }), "analysis.json");
            formData.append("detections", String(showDetections));
            formData.append("players", String(showPlayers));
            formData.append("court", String(showCourt));
            formData.append("minimap", "true");

            const response = await fetch(`${API_URL}/export`, { method: "POST", body: formData });

            if (!response.ok) {
                throw await errorFromResponse(response, "Export failed");
            }

            const blob = await response.blob();
            if (blob.size === 0) {
                throw new Error("The server returned an empty video.");
            }

            saveBlob(`${baseName}_annotated.mp4`, blob);

        } catch (err) {

            console.error("[export] failed:", err);
            setExportError(
                err.message === "Failed to fetch"
                    ? `The request to ${API_URL} failed before a usable response arrived. ` +
                      `Check that the backend is running and look at the backend terminal for errors.`
                    : err.message
            );

        } finally {

            setExporting(false);

        }
    };

    const toggles = [
        ["Detections", showDetections, setShowDetections],
        ["Players", showPlayers, setShowPlayers],
        ["Court lines", showCourt, setShowCourt],
    ];

    return (
        <div className={`ga-stage ${leaving ? "is-leaving" : ""}`}>

            <div
                className={`ga-pages ${canSnap ? "is-snap" : ""}`}
                ref={pagesRef}
                onScroll={handleScroll}
            >

                {/* ------------------------------------------- page 1 */}
                <section className="ga-page ga-page--live" ref={liveRef} aria-label="Live analysis">

                    <div
                        ref={gridRef}
                        className={`ga-live-grid ${dragging ? "is-dragging" : ""}`}
                        style={{ "--l": `${split * 1000}fr`, "--r": `${(1 - split) * 1000}fr` }}
                    >

                        {/* LEFT: court lines + estimated player positions, straight on the grass */}
                        <section className="ga-court" style={{ "--i": 0 }} aria-label="Court map">

                            <div className="ga-fit ga-fit--court">
                                <div className="ga-fit-box ga-fit-box--court" style={{ "--ar": MAP_W / MAP_H }}>
                                    <MiniCourt frames={data.frames} videoRef={videoRef} />
                                </div>
                            </div>

                            <div className="ga-court-caption">
                                <span>Net at the top, in metres</span>
                                <div className="ga-keys">
                                    {players.map(p => (
                                        <span key={p.id} className="ga-key" style={{ "--pc": colourFor(p.id) }}>
                                            <i />P{p.id}
                                        </span>
                                    ))}
                                </div>
                            </div>

                        </section>

                        {/* MIDDLE: drag to trade court map space for video + heatmap space */}
                        <div
                            className="ga-split"
                            role="separator"
                            aria-orientation="vertical"
                            aria-label="Resize the court map and the video"
                            aria-valuemin={Math.round(SPLIT_MIN * 100)}
                            aria-valuemax={Math.round(SPLIT_MAX * 100)}
                            aria-valuenow={Math.round(split * 100)}
                            tabIndex={0}
                            title="Drag to resize · double-click to reset"
                            onPointerDown={handleSplitDown}
                            onPointerMove={handleSplitMove}
                            onPointerUp={() => setDragging(false)}
                            onLostPointerCapture={() => setDragging(false)}
                            onDoubleClick={() => setSplit(SPLIT_DEFAULT)}
                            onKeyDown={handleSplitKey}
                        >
                        </div>

                        {/* RIGHT: video with inference, heatmap underneath */}
                        <div className="ga-col">

                            <section className="ga-card ga-card--video" style={{ "--i": 1 }}>

                                <span className="ga-tag">Live analysis</span>

                                <div className="ga-card-head">
                                    <span className="ga-card-sub" title={item.file.name}>{item.file.name}</span>
                                    <div className="ga-chips">
                                        {toggles.map(([label, on, set]) => (
                                            <button
                                                key={label}
                                                type="button"
                                                className={`ga-chip ${on ? "is-on" : ""}`}
                                                aria-pressed={on}
                                                onClick={() => set(!on)}
                                            >
                                                {label}
                                            </button>
                                        ))}
                                    </div>
                                </div>

                                <div className="ga-fit">
                                    <div
                                        ref={videoBoxRef}
                                        className="ga-fit-box ga-fit-box--video"
                                        style={{
                                            "--ar": frameW / frameH,
                                            position: "relative",
                                            ...(isFullscreen && {
                                                width: "100%",
                                                height: "100%",
                                                maxWidth: "none",
                                                maxHeight: "none",
                                                aspectRatio: "auto",
                                                background: "#000",
                                            }),
                                        }}
                                    >
                                        <video
                                            ref={videoRef}
                                            src={videoUrl || undefined}
                                            controls
                                            controlsList="nofullscreen"
                                            autoPlay
                                            muted
                                            playsInline
                                            style={{ width: "100%", height: "100%", objectFit: "contain" }}
                                            onError={(e) =>
                                                setVideoError(
                                                    MEDIA_ERRORS[e.currentTarget.error?.code] ||
                                                    "The video could not be played."
                                                )
                                            }
                                        />
                                        <VideoOverlay
                                            data={data}
                                            videoRef={videoRef}
                                            showDetections={showDetections}
                                            showPlayers={showPlayers}
                                            showCourt={showCourt}
                                        />
                                        <button
                                            type="button"
                                            className="ga-fs-btn"
                                            onClick={toggleFullscreen}
                                            aria-label={isFullscreen ? "Exit full screen" : "Full screen with analysis"}
                                            title={isFullscreen ? "Exit full screen" : "Full screen with analysis"}
                                        >
                                            {isFullscreen ? "EXIT" : "FULL"}
                                        </button>
                                    </div>
                                </div>
                                
                                {videoError && <p className="ga-note ga-note--error">{videoError}</p>}

                            </section>

                            <section className="ga-card ga-card--heat ga-card--hot" style={{ "--i": 2 }}>

                                <span className="ga-tag">Heatmap</span>

                                {!selected ? (

                                    <div className="ga-empty">
                                        <p>No players were tracked on the court.</p>
                                    </div>

                                ) : (

                                    <>
                                        <div className="ga-card-head">
                                            <span className="ga-card-sub">Where time was spent</span>
                                            <div className="ga-chips">
                                                {players.map(p => (
                                                    <button
                                                        key={p.id}
                                                        type="button"
                                                        className={`ga-chip ${playerId === p.id ? "is-on" : ""}`}
                                                        style={{ "--pc": colourFor(p.id) }}
                                                        aria-pressed={playerId === p.id}
                                                        onClick={() => setPlayerId(p.id)}
                                                    >
                                                        P{p.id}
                                                    </button>
                                                ))}
                                            </div>
                                        </div>

                                        <div className="ga-heat-body">

                                            <div className="ga-fit-box ga-fit-box--heat" style={{ "--ar": HEAT_W / HEAT_H }}>
                                                <CourtHeatmap frames={data.frames} playerId={selected.id} />
                                            </div>

                                            <div className="ga-heat-side" style={{ "--pc": colourFor(selected.id) }}>
                                                <div className="ga-mini">
                                                    <span>Distance</span><b>{selected.distance_m} m</b>
                                                </div>
                                                <div className="ga-mini">
                                                    <span>Avg speed</span><b>{selected.avg_speed_mps} m/s</b>
                                                </div>
                                                <div className="ga-mini">
                                                    <span>Peak speed</span><b>{selected.peak_speed_mps} m/s</b>
                                                </div>
                                                <ZoneBar zones={selected.zones} />
                                                <div className="ga-ramp">
                                                    <span>Less</span><i /><span>More</span>
                                                </div>
                                            </div>

                                        </div>
                                    </>

                                )}

                            </section>

                        </div>

                    </div>

                    <button type="button" className="ga-hint" onClick={() => goTo(1)}>
                        Player stats
                    </button>

                </section>

                {/* ------------------------------------------- page 2 */}
                <section className="ga-page ga-page--stats" ref={statsRef} aria-label="Player stats">

                    <div className="ga-stats">
                        <section className="ga-card ga-card--stats" style={{ "--i": 0 }}>

                            <span className="ga-tag">Step 3 · Results</span>

                            <div className="ga-summary">
                                <div className="ga-stat">
                                    <span className="ga-stat-label">Players</span>
                                    <span className="ga-stat-value">{players.length}</span>
                                    <span className="ga-stat-sub">tracked on court</span>
                                </div>
                                <div className="ga-stat">
                                    <span className="ga-stat-label">Court found</span>
                                    <span className="ga-stat-value">
                                        {data.calibration.frames_used}/{data.calibration.frames_tried}
                                    </span>
                                    <span className="ga-stat-sub">sampled frames</span>
                                </div>
                                <div className="ga-stat">
                                    <span className="ga-stat-label">Line match</span>
                                    <span className="ga-stat-value">
                                        {Math.round(data.calibration.quality * 100)}%
                                    </span>
                                    <span className="ga-stat-sub">court fit quality</span>
                                </div>
                                <div className="ga-stat">
                                    <span className="ga-stat-label">Frames</span>
                                    <span className="ga-stat-value">{data.frames.length}</span>
                                    <span className="ga-stat-sub">analysed</span>
                                </div>
                                <div className="ga-stat">
                                    <span className="ga-stat-label">Length</span>
                                    <span className="ga-stat-value">{duration.toFixed(1)} s</span>
                                    <span className="ga-stat-sub">of video</span>
                                </div>
                            </div>

                            {warnings.map((warning, i) => (
                                <p key={i} className="ga-note ga-note--warn">Warning: {warning}</p>
                            ))}

                            <h2 className="ga-sec">Players</h2>

                            {players.length === 0 ? (

                                <div className="ga-empty">
                                    <p>No players were tracked on the court.</p>
                                </div>

                            ) : (

                                <div className="ga-players">
                                    {players.map(p => (
                                        <article
                                            key={p.id}
                                            className={`ga-player ${playerId === p.id ? "is-selected" : ""}`}
                                            style={{ "--pc": colourFor(p.id) }}
                                        >
                                            <div className="ga-player-head">
                                                <h3>Player {p.id}</h3>
                                                <button
                                                    type="button"
                                                    className="ga-view"
                                                    onClick={() => showHeatmapFor(p.id)}
                                                >
                                                    Heatmap
                                                </button>
                                            </div>

                                            <dl className="ga-kv">
                                                <div>
                                                    <dt>Distance</dt>
                                                    <dd>{p.distance_m} <small>m</small></dd>
                                                </div>
                                                <div>
                                                    <dt>Avg speed</dt>
                                                    <dd>{p.avg_speed_mps} <small>m/s</small></dd>
                                                </div>
                                                <div>
                                                    <dt>Peak speed</dt>
                                                    <dd>{p.peak_speed_mps} <small>m/s</small></dd>
                                                </div>
                                            </dl>

                                            <ZoneBar zones={p.zones} />
                                        </article>
                                    ))}
                                </div>

                            )}

                            <h2 className="ga-sec">Export</h2>

                            <div className="ga-exports">
                                <button
                                    type="button"
                                    className={`ga-analyse ${exporting ? "is-busy" : ""}`}
                                    onClick={handleExport}
                                    disabled={exporting}
                                >
                                    {exporting ? "Rendering video..." : "Annotated video (.mp4)"}
                                </button>
                                <button
                                    type="button"
                                    className="ga-analyse"
                                    onClick={() => saveBlob(`${baseName}_positions.csv`,
                                                            new Blob([toCsv(data.frames)], { type: "text/csv" }))}
                                >
                                    Positions (.csv)
                                </button>
                                <button
                                    type="button"
                                    className="ga-analyse"
                                    onClick={() => saveBlob(`${baseName}_analysis.json`,
                                                            new Blob([JSON.stringify(data, null, 2)],
                                                                     { type: "application/json" }))}
                                >
                                    All data (.json)
                                </button>
                            </div>

                            <p className="ga-fineprint">
                                The video uses the layers switched on above the video. Detection is not run again.
                            </p>

                            {exportError && <p className="ga-note ga-note--error">{exportError}</p>}

                        </section>
                    </div>

                    <button type="button" className="ga-hint ga-hint--up" onClick={() => goTo(0)}>
                        Back to video
                    </button>

                </section>

            </div>

            <nav className="ga-pager" aria-label="Result pages">
                {["Live analysis", "Player stats"].map((label, index) => (
                    <button
                        key={label}
                        type="button"
                        className={page === index ? "is-on" : ""}
                        aria-label={label}
                        aria-current={page === index}
                        title={label}
                        onClick={() => goTo(index)}
                    />
                ))}
            </nav>

        </div>
    );
}

function ProgressNote({ progress }) {
    const phase = progress?.phase;
    const done = progress?.done ?? 0;
    const total = progress?.total ?? 0;

    let text = "Uploading video...";
    let mode = "sweep";                       // sweep = unknown length
    let pct = 0;

    if (phase === "queued") {
        text = "Waiting for another analysis to finish...";
    } else if (phase === "inferring" && total > 0) {
        pct = Math.min(100, (done / total) * 100);
        text = `Analysing video... ${done.toLocaleString()} / ${total.toLocaleString()} frames inferred`;
        mode = "fill";
    } else if (phase === "finishing") {
        pct = 100;
        text = "Inference done. Tracking players and mapping the court...";
        mode = "pulse";
    }

    return (
        <div className="ga-note ga-note--progress" role="status">
            <span>{text}</span>
            {mode === "fill" && <b>{Math.round(pct)}%</b>}
            <div className={`ga-progress is-${mode}`} aria-hidden="true">
                <i style={{ "--p": `${pct}%` }} />
            </div>
        </div>
    );
}

/* ----------------------------------------------------------- the page --- */

export default function Analysis() {

    const { files, results, saveResult } = useFiles();

    const [loadingId, setLoadingId] = useState(null);
    const [status, setStatus] = useState("");
    const [error, setError] = useState("");
    const [activeId, setActiveId] = useState(null);

    // "results" = the grass is up. stageMounted / leaving drive the content drawn on top of it.
    const [mode, setMode] = useState("list");
    const [stageMounted, setStageMounted] = useState(false);
    const [leaving, setLeaving] = useState(false);
    const timers = useRef([]);

    // Progress Bar Progress
    const [progress, setProgress] = useState(null);
    const pollRef = useRef(null);

    useEffect(() => () => clearInterval(pollRef.current), []);   // stop polling if the page unmounts

    const clearTimers = () => {
        timers.current.forEach(clearTimeout);
        timers.current = [];
    };

    useEffect(() => clearTimers, []);

    const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    // Grass slides up, then the results fade in on top of it
    const openResults = (id) => {
        clearTimers();
        setActiveId(id);
        setLeaving(false);
        setMode("results");
        timers.current.push(setTimeout(() => setStageMounted(true), reducedMotion() ? 0 : COVER_MS));
    };

    // Results fade out, then the grass slides back down
    const closeResults = () => {
        if (leaving) return;
        clearTimers();
        setLeaving(true);
        timers.current.push(setTimeout(() => {
            setStageMounted(false);
            setLeaving(false);
            setMode("list");
        }, reducedMotion() ? 0 : LEAVE_MS));
    };

    // Only display videos
    const videos = files.filter(item =>
        item.file.type.startsWith("video/")
    );

    const shown = videos.find(item => item.id === activeId);
    const shownData = shown ? results[shown.id] : null;

    // The ONLY inference: send the video, get the JSON back. The video is played from the
    // local file and everything on top of it is drawn from the JSON.
    const handleAnalysis = async (item) => {

        setLoadingId(item.id);
        setError("");
        setProgress(null);

        const jobId = crypto.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`;
        let active = true;

        const poll = async () => {
            try {
                const r = await fetch(`${API_URL}/analysis/progress/${jobId}`, { cache: "no-store" });
                if (r.ok && active) setProgress(await r.json());
            } catch { /* the server may be busy: try again next tick */ }
        };
        pollRef.current = setInterval(poll, 500);

        try {

            const formData = new FormData();
            formData.append("video", item.file);   // must match `video` in analysis_routes.py
            formData.append("job_id", jobId);

            const response = await fetch(`${API_URL}/analysis`, {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                throw await errorFromResponse(response, "Video analysis failed");
            }

            const data = await response.json();

            saveResult(item.id, data);       // kept in FileContext: leaving the page keeps it
            setStatus("");
            openResults(item.id);            // the grass slides up and the results appear

        } catch (err) {

            console.error("[analysis] failed:", err);
            setStatus("");

            setError(
                err.message === "Failed to fetch"
                    ? `The request to ${API_URL} failed before a usable response arrived. ` +
                      `Check that the backend is running, look at the backend terminal for errors, ` +
                      `and make sure this page's address (${window.location.origin}) is allowed by CORS in main.py.`
                    : err.message
            );

        } finally {

            active = false;
            clearInterval(pollRef.current);
            setProgress(null);
            setLoadingId(null);
        }
    };

    return (
        <AnalysisShell
            busy={loadingId !== null}
            covered={mode === "results"}
            onBack={closeResults}
            overlay={
                stageMounted && shown && shownData
                    ? <ResultStage key={shown.id} item={shown} data={shownData} leaving={leaving} />
                    : null
            }
        >

            <section className="ga-panel">

                <span className="ga-tag">Step 2 · Analyse</span>

                <div className="ga-panel-head">
                    <h1>Badminton Analysis</h1>
                    <span>{videos.length} video(s)</span>
                </div>

                {videos.length === 0 ? (

                    <div className="ga-empty">
                        <p>No videos available for analysis.</p>
                        <p className="ga-empty-hint">Go back and upload an MP4.</p>
                    </div>

                ) : (

                    <ul className="ga-list">
                        {videos.map(item => {

                            const extension = item.file.name.split(".").pop().toUpperCase();
                            const size = formatSize(item.file.size);
                            const isLoading = loadingId === item.id;

                            return (
                                <li
                                    key={item.id}
                                    className={`ga-tile ${activeId === item.id && results[item.id] ? "is-active" : ""}`}
                                >
                                    <VideoThumb file={item.file} />

                                    <div className="ga-tile-info">
                                        <span className="ga-tile-name" title={item.file.name}>
                                            {item.file.name}
                                        </span>
                                        <span className="ga-tile-meta">
                                            {extension}{size && ` · ${size}`}
                                        </span>
                                    </div>

                                    <div className="ga-tile-actions">
                                        {results[item.id] && (
                                            <button
                                                className="ga-view"
                                                onClick={() => openResults(item.id)}
                                                disabled={loadingId !== null}
                                            >
                                                View results
                                            </button>
                                        )}
                                        <button
                                            className={`ga-analyse ${isLoading ? "is-busy" : ""}`}
                                            onClick={() => handleAnalysis(item)}
                                            disabled={loadingId !== null}
                                        >
                                            {isLoading
                                                ? "Analysing..."
                                                : results[item.id] ? "Analyse again" : "Analyse Video"}
                                        </button>
                                    </div>
                                </li>
                            );
                        })}
                    </ul>

                )}

                {loadingId !== null && <ProgressNote progress={progress} />}
                {error && <p className="ga-note ga-note--error">{error}</p>}

            </section>

        </AnalysisShell>
    );
}