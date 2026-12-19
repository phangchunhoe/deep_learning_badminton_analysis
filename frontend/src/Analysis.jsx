import { useState, useEffect, useRef } from "react";
import { useFiles } from "./FileContent.jsx";
import { API_URL, MEDIA_ERRORS, errorFromResponse } from "./api.js";

import "./Analysis.css";
import AnalysisShell, { VideoThumb } from "./AnalysisShell.jsx";

const formatSize = (bytes) => {
    if (!bytes) return "";
    if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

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
const PLAYER_COLOURS = ["#e74c3c", "#2ecc71", "#3498db", "#f1c40f",
                        "#9b59b6", "#1abc9c", "#e67e22", "#34b6c1"];
const colourFor = (id) => PLAYER_COLOURS[(id ?? 0) % PLAYER_COLOURS.length];

const MAP_S = 50;            // minimap: pixels per metre
const MAP_PAD = 0.8;         // minimap: metres of margin around the court
const TRAIL_SECONDS = 1.5;   // how much recent movement the minimap shows as a tail
const MAX_GAP_S = 1.0;       // never interpolate or hold a result across a gap longer than this

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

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
                    ctx.font = `${12 * unit}px sans-serif`;
                    ctx.lineWidth = Math.max(1, unit);
                    for (const [cls, conf, x1, y1, x2, y2] of frames[index].det) {
                        ctx.strokeStyle = "rgba(255,255,255,0.75)";
                        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                        ctx.fillStyle = "rgba(255,255,255,0.9)";
                        ctx.fillText(`${data.classes[cls] ?? cls} ${conf.toFixed(2)}`,
                                    x1, Math.max(12 * unit, y1 - 3 * unit));
                    }
                }

                // Tracked players on the court, with their court position
                if (showPlayers) {
                    for (const p of playersAt(frames, index, time)) {
                        const [x1, y1, x2, y2] = p.box;
                        const colour = colourFor(p.id);

                        ctx.strokeStyle = colour;
                        ctx.lineWidth = Math.max(2, 2 * unit);
                        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

                        // Foot point: midpoint of the bottom edge of the box
                        const fx = (x1 + x2) / 2;
                        ctx.fillStyle = "#000000";
                        ctx.beginPath();
                        ctx.arc(fx, y2, 6 * unit, 0, 2 * Math.PI);
                        ctx.fill();
                        ctx.fillStyle = "#ffff00";
                        ctx.beginPath();
                        ctx.arc(fx, y2, 4 * unit, 0, 2 * Math.PI);
                        ctx.fill();

                        const label = `P${p.id}  ${p.x.toFixed(2)}, ${p.y.toFixed(2)} m`;
                        ctx.font = `bold ${15 * unit}px sans-serif`;
                        ctx.lineWidth = 4 * unit;
                        ctx.strokeStyle = "#000000";
                        ctx.strokeText(label, x1, Math.max(16 * unit, y1 - 6 * unit));
                        ctx.fillStyle = colour;
                        ctx.fillText(label, x1, Math.max(16 * unit, y1 - 6 * unit));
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
                     pointerEvents: "none" }}
        />
    );
}

// Top-down court that follows the video: it reads the video's current time and draws
// where each player was at that moment (from the same JSON).
function MiniCourt({ frames, videoRef }) {

    const canvasRef = useRef(null);
    const width = Math.round((COURT_W + 2 * MAP_PAD) * MAP_S);
    const height = Math.round((HALF_L + 2 * MAP_PAD) * MAP_S);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");

        const px = (x, y) => [(x + MAP_PAD) * MAP_S, (y + MAP_PAD) * MAP_S];
        // Players slightly outside the court are pinned to the edge of the drawing
        const pxClamped = (x, y) => px(
            clamp(x, -MAP_PAD, COURT_W + MAP_PAD),
            clamp(y, -MAP_PAD, HALF_L + MAP_PAD)
        );

        const drawCourt = () => {
            ctx.clearRect(0, 0, width, height);
            ctx.fillStyle = "#1f6b3b";
            ctx.fillRect(0, 0, width, height);

            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 2;
            for (const [x1, y1, x2, y2] of COURT_LINES) {
                const [ax, ay] = px(x1, y1);
                const [bx, by] = px(x2, y2);
                ctx.beginPath();
                ctx.moveTo(ax, ay);
                ctx.lineTo(bx, by);
                ctx.stroke();
            }

            // The net
            const [nx1, ny] = px(-0.2, 0);
            const [nx2] = px(COURT_W + 0.2, 0);
            ctx.strokeStyle = "#c8c8c8";
            ctx.lineWidth = 4;
            ctx.beginPath();
            ctx.moveTo(nx1, ny);
            ctx.lineTo(nx2, ny);
            ctx.stroke();
            ctx.fillStyle = "#ffffff";
            ctx.font = "12px sans-serif";
            ctx.fillText("net", 6, ny - 6);
        };

        let request = 0;
        let lastTime = -1;

        const draw = () => {
            const video = videoRef.current;
            const time = video ? video.currentTime : 0;

            if (time !== lastTime) {
                lastTime = time;
                drawCourt();

                const index = findRecord(frames, time);

                // Tails
                if (index >= 0) {
                    for (const [id, points] of trailsUntil(frames, index, time)) {
                        if (points.length < 2) continue;
                        ctx.strokeStyle = colourFor(id);
                        ctx.globalAlpha = 0.5;
                        ctx.lineWidth = 3;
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
                    ctx.fillStyle = "#000000";
                    ctx.beginPath();
                    ctx.arc(x, y, 8, 0, 2 * Math.PI);
                    ctx.fill();
                    ctx.fillStyle = colourFor(p.id);
                    ctx.beginPath();
                    ctx.arc(x, y, 6, 0, 2 * Math.PI);
                    ctx.fill();

                    ctx.font = "bold 12px sans-serif";
                    ctx.lineWidth = 3;
                    ctx.strokeStyle = "#000000";
                    ctx.strokeText(`P${p.id}`, x + 10, y + 4);
                    ctx.fillStyle = "#ffffff";
                    ctx.fillText(`P${p.id}`, x + 10, y + 4);
                }
            }

            request = requestAnimationFrame(draw);
        };

        draw();
        return () => cancelAnimationFrame(request);

    }, [frames, videoRef, width, height]);

    return <canvas ref={canvasRef} width={width} height={height} style={{ maxWidth: "100%" }} />;
}

// Where one player spent time on the court (net at the top)
function CourtHeatmap({ frames, playerId }) {

    const canvasRef = useRef(null);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || playerId === null) return;

        const ctx = canvas.getContext("2d");
        const S = 50;           // pixels per metre
        const CELL = 0.25;      // heatmap cell size in metres
        const cols = Math.ceil(COURT_W / CELL);
        const rows = Math.ceil(HALF_L / CELL);
        const grid = new Array(cols * rows).fill(0);
        let max = 0;

        for (const frame of frames) {
            for (const p of frame.players) {
                if (p.id !== playerId) continue;
                const cx = Math.floor(p.x / CELL);
                const cy = Math.floor(p.y / CELL);
                if (cx < 0 || cy < 0 || cx >= cols || cy >= rows) continue;
                const i = cy * cols + cx;
                grid[i] += 1;
                if (grid[i] > max) max = grid[i];
            }
        }

        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "#1f6b3b";
        ctx.fillRect(0, 0, COURT_W * S, HALF_L * S);

        if (max > 0) {
            for (let cy = 0; cy < rows; cy++) {
                for (let cx = 0; cx < cols; cx++) {
                    const count = grid[cy * cols + cx];
                    if (!count) continue;
                    ctx.fillStyle = `rgba(255, 90, 20, ${Math.sqrt(count / max)})`;
                    ctx.fillRect(cx * CELL * S, cy * CELL * S, CELL * S, CELL * S);
                }
            }
        }

        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        for (const [x1, y1, x2, y2] of COURT_LINES) {
            ctx.beginPath();
            ctx.moveTo(x1 * S, y1 * S);
            ctx.lineTo(x2 * S, y2 * S);
            ctx.stroke();
        }
        ctx.fillStyle = "#ffffff";
        ctx.font = "12px sans-serif";
        ctx.fillText("net", 4, 14);

    }, [frames, playerId]);

    return <canvas ref={canvasRef} width={COURT_W * 50} height={HALF_L * 50} />;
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

// Everything shown for one analysed video: original video + overlay, minimap, tables, exports
function ResultViewer({ item, data }) {

    const videoRef = useRef(null);
    const [videoUrl, setVideoUrl] = useState("");
    const [videoError, setVideoError] = useState("");

    const players = data.summary.players;
    const [playerId, setPlayerId] = useState(players.length > 0 ? players[0].id : null);

    const [showDetections, setShowDetections] = useState(true);
    const [showPlayers, setShowPlayers] = useState(true);
    const [showCourt, setShowCourt] = useState(true);

    const [exporting, setExporting] = useState(false);
    const [exportError, setExportError] = useState("");

    const baseName = item.file.name.replace(/\.[^.]+$/, "");

    // The video is played from the file the person uploaded: nothing comes back from the server
    useEffect(() => {
        const url = URL.createObjectURL(item.file);
        setVideoUrl(url);
        return () => URL.revokeObjectURL(url);
    }, [item.file]);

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

    return (
        <div>

            <h3>Results for {item.file.name}</h3>

            <p>
                Court found in {data.calibration.frames_used} of {data.calibration.frames_tried} sampled
                frames, line match {Math.round(data.calibration.quality * 100)}%.
            </p>

            {data.warnings.map((warning, i) => (
                <p key={i} style={{ color: "darkorange" }}>Warning: {warning}</p>
            ))}

            <p>
                <label>
                    <input type="checkbox" checked={showDetections}
                           onChange={(e) => setShowDetections(e.target.checked)} />
                    {" "}Detections
                </label>
                {" "}
                <label>
                    <input type="checkbox" checked={showPlayers}
                           onChange={(e) => setShowPlayers(e.target.checked)} />
                    {" "}Players
                </label>
                {" "}
                <label>
                    <input type="checkbox" checked={showCourt}
                           onChange={(e) => setShowCourt(e.target.checked)} />
                    {" "}Court lines
                </label>
            </p>

            {/* The original video with the analysis drawn on top, and the live top-down court */}
            <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-start" }}>

                <div style={{ position: "relative", width: 640, maxWidth: "100%" }}>
                    <video
                        ref={videoRef}
                        src={videoUrl || undefined}
                        controls
                        style={{ display: "block", width: "100%" }}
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
                </div>

                <div>
                    <MiniCourt frames={data.frames} videoRef={videoRef} />
                    <p style={{ fontSize: 12, margin: "4px 0 0" }}>
                        Court position in metres, net at the top. It follows the video.
                    </p>
                </div>

            </div>

            {videoError && <p style={{ color: "crimson" }}>{videoError}</p>}

            <p>
                <button onClick={handleExport} disabled={exporting}>
                    {exporting ? "Rendering video..." : "Download annotated video (.mp4)"}
                </button>
                {" "}
                <span style={{ fontSize: 12 }}>
                    Uses the layers ticked above. The detections are not run again.
                </span>
            </p>

            {exportError && <p style={{ color: "crimson" }}>{exportError}</p>}

            <h3>Players</h3>

            {players.length === 0 ? (

                <p>No players were tracked on the court.</p>

            ) : (

                <div>

                    <table>
                        <thead>
                            <tr>
                                <th>Player</th>
                                <th>Distance (m)</th>
                                <th>Avg speed (m/s)</th>
                                <th>Peak speed (m/s)</th>
                                <th>Front</th>
                                <th>Mid</th>
                                <th>Rear</th>
                            </tr>
                        </thead>
                        <tbody>
                            {players.map(p => (
                                <tr key={p.id}>
                                    <td>
                                        <label>
                                            <input
                                                type="radio"
                                                name={`heatmap-player-${item.id}`}
                                                checked={playerId === p.id}
                                                onChange={() => setPlayerId(p.id)}
                                            />
                                            {" "}
                                            <span style={{ color: colourFor(p.id) }}>&#9679;</span>
                                            {" "}P{p.id}
                                        </label>
                                    </td>
                                    <td>{p.distance_m}</td>
                                    <td>{p.avg_speed_mps}</td>
                                    <td>{p.peak_speed_mps}</td>
                                    <td>{Math.round(p.zones.front * 100)}%</td>
                                    <td>{Math.round(p.zones.mid * 100)}%</td>
                                    <td>{Math.round(p.zones.rear * 100)}%</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>

                    <h3>Where P{playerId} spent time</h3>

                    <CourtHeatmap frames={data.frames} playerId={playerId} />

                </div>

            )}

            <p>
                <button onClick={() => saveBlob(`${baseName}_positions.csv`,
                                                new Blob([toCsv(data.frames)], { type: "text/csv" }))}>
                    Download positions (.csv)
                </button>
                {" "}
                <button onClick={() => saveBlob(`${baseName}_analysis.json`,
                                                new Blob([JSON.stringify(data, null, 2)],
                                                         { type: "application/json" }))}>
                    Download all data (.json)
                </button>
            </p>

        </div>
    );
}

export default function Analysis() {

    const { files, results, saveResult } = useFiles();

    const [loadingId, setLoadingId] = useState(null);
    const [status, setStatus] = useState("");
    const [error, setError] = useState("");
    const [activeId, setActiveId] = useState(null);

    // Only display videos
    const videos = files.filter(item =>
        item.file.type.startsWith("video/")
    );

    // Show the clicked video, otherwise the first one that already has a result
    const shownId = activeId ?? videos.find(item => results[item.id])?.id ?? null;
    const shown = videos.find(item => item.id === shownId);

    // The ONLY inference: send the video, get the JSON back. The video is played from the
    // local file and everything on top of it is drawn from the JSON.
    const handleAnalysis = async (item) => {

        setLoadingId(item.id);
        setError("");
        setStatus("Uploading and analysing. This can take a few minutes, please keep this page open.");

        try {

            const formData = new FormData();
            formData.append("video", item.file);   // must match `video` in analysis_routes.py

            const response = await fetch(`${API_URL}/analysis`, {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                throw await errorFromResponse(response, "Video analysis failed");
            }

            const data = await response.json();

            saveResult(item.id, data);       // kept in FileContext: leaving the page keeps it
            setActiveId(item.id);
            setStatus("Done.");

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

            setLoadingId(null);

        }
    };

    return (
        <AnalysisShell busy={loadingId !== null}>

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
                                    className={`ga-tile ${shownId === item.id && results[item.id] ? "is-active" : ""}`}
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
                                            <button className="ga-view" onClick={() => setActiveId(item.id)}>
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

                {status && <p className="ga-note ga-note--busy">{status}</p>}
                {error && <p className="ga-note ga-note--error">{error}</p>}

            </section>

            {shown && results[shown.id] && (
                <div className="ga-results">
                    <ResultViewer key={shown.id} item={shown} data={results[shown.id]} />
                </div>
            )}

        </AnalysisShell>
    );
}