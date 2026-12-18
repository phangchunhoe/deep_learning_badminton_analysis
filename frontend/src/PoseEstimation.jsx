import { useState, useEffect, useRef } from "react";
import { Link } from "react-router-dom";
import { useFiles } from "./FileContent.jsx";
import { API_URL, MEDIA_ERRORS, errorFromResponse } from "./api.js";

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

// Same colours as the skeletons drawn into the video (PALETTE in pose_analyzer.py, as RGB)
const PLAYER_COLOURS = ["#e74c3c", "#2ecc71", "#3498db", "#f1c40f",
                        "#9b59b6", "#1abc9c", "#e67e22", "#34b6c1"];
const colourFor = (id) => PLAYER_COLOURS[(id ?? 0) % PLAYER_COLOURS.length];

const MAP_S = 50;            // pixels per metre
const MAP_PAD = 0.8;         // metres of margin around the court
const TRAIL_SECONDS = 1.5;   // how much recent movement the minimap shows as a tail
const MAX_GAP_S = 1.0;       // never interpolate or hold a position across a gap longer than this

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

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

// Player positions at a video time. The backend analyses a few frames per second, so the
// positions between two analysed frames are interpolated to keep the dots moving smoothly.
function playersAt(frames, index, time) {
    if (index < 0) return [];
    const a = frames[index];
    if (time - a.t > MAX_GAP_S) return [];          // nobody tracked for a while

    const b = frames[index + 1];
    const span = b ? b.t - a.t : 0;
    const k = b && span > 0 && span <= MAX_GAP_S ? (time - a.t) / span : 0;

    return a.players.map(p => {
        const next = k > 0 && p.id !== null ? b.players.find(o => o.id === p.id) : null;
        return next
            ? { id: p.id, x: p.x + (next.x - p.x) * k, y: p.y + (next.y - p.y) * k }
            : { id: p.id, x: p.x, y: p.y };
    });
}

// Recent positions per player, newest first
function trailsUntil(frames, index, time) {
    const trails = new Map();
    for (let j = index; j >= 0 && frames[j].t >= time - TRAIL_SECONDS; j--) {
        for (const p of frames[j].players) {
            if (p.id === null) continue;
            if (!trails.has(p.id)) trails.set(p.id, []);
            trails.get(p.id).push(p);
        }
    }
    return trails;
}

// Top-down court that follows the video: it reads the video's current time and draws
// where each player was at that moment (taken from the JSON the backend returned).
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

        let frameRequest = 0;
        let lastTime = -1;

        const draw = () => {
            const video = videoRef.current;
            const time = video ? video.currentTime : 0;

            // Only redraw when the video moved (playing, seeking or scrubbing)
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
                    ctx.strokeText(`P${p.id ?? "?"}`, x + 10, y + 4);
                    ctx.fillStyle = "#ffffff";
                    ctx.fillText(`P${p.id ?? "?"}`, x + 10, y + 4);
                }
            }

            frameRequest = requestAnimationFrame(draw);
        };

        draw();
        return () => cancelAnimationFrame(frameRequest);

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
            rows.push(`${f.frame},${f.t},${p.id ?? ""},${p.x},${p.y}`);
        }
    }
    return rows.join("\n");
}

function saveText(name, text, type) {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
    URL.revokeObjectURL(url);
}

export default function PoseEstimation() {

    const { files } = useFiles();

    const [loadingId, setLoadingId] = useState(null);
    const [status, setStatus] = useState("");
    const [result, setResult] = useState(null);   // { url, name, baseName, sizeMb, data }
    const [playerId, setPlayerId] = useState(null);
    const [error, setError] = useState("");

    // The <video> element. The minimap reads its currentTime to stay in sync.
    const videoRef = useRef(null);

    // Free the previous result's blob URL when it is replaced or we leave the page
    useEffect(() => {
        return () => {
            if (result) {
                URL.revokeObjectURL(result.url);
            }
        };
    }, [result]);

    // 1. Send the video to FastAPI (calibration + tracking happens there)
    // 2. Receive the JSON (positions per frame) and download the annotated video
    const handleEstimate = async (item) => {

        setLoadingId(item.id);
        setError("");
        setResult(null);
        setPlayerId(null);
        setStatus("Uploading, finding the court and tracking players. This can take a few minutes, please keep this page open.");

        try {

            const formData = new FormData();
            formData.append("video", item.file);   // must match `video` in pose_routes.py

            const response = await fetch(`${API_URL}/pose_estimation`, {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                throw await errorFromResponse(response, "Pose estimation failed");
            }

            const data = await response.json();

            setStatus("Downloading the annotated video...");

            const videoResponse = await fetch(`${API_URL}${data.video_url}`);
            if (!videoResponse.ok) {
                throw await errorFromResponse(videoResponse, "Could not download the annotated video");
            }

            const blob = await videoResponse.blob();
            if (blob.size === 0) {
                throw new Error("The server returned an empty video.");
            }

            const baseName = item.file.name.replace(/\.[^.]+$/, "");

            setResult({
                url: URL.createObjectURL(blob),
                name: `${baseName}_court_positions.mp4`,
                baseName,
                sizeMb: (blob.size / 1e6).toFixed(1),
                data
            });
            setPlayerId(data.summary.players.length > 0 ? data.summary.players[0].id : null);
            setStatus("Done.");

        } catch (err) {

            console.error("[pose_estimation] failed:", err);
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

    // Only display videos
    const videos = files.filter(item =>
        item.file.type.startsWith("video/")
    );

    const data = result ? result.data : null;
    const players = data ? data.summary.players : [];

    return (
        <div>

            <p>
                <Link to="/">Back to uploads</Link>
                {" | "}
                <Link to="/analysis">Detection analysis</Link>
            </p>

            <h1>Court Position Estimation</h1>

            <h3>Uploaded Videos</h3>

            {videos.length === 0 ? (

                <p>No videos available for analysis.</p>

            ) : (

                videos.map(item => (

                    <div key={item.id}>

                        <p>{item.file.name}</p>

                        <button
                            onClick={() => handleEstimate(item)}
                            disabled={loadingId !== null}
                        >
                            {loadingId === item.id
                                ? "Estimating..."
                                : "Estimate Positions"}
                        </button>

                    </div>

                ))

            )}

            {status && <p>{status}</p>}

            {error && <p style={{ color: "crimson" }}>{error}</p>}

            {result && (

                <div>

                    <h3>Results</h3>

                    <p>
                        Court found in {data.calibration.frames_used} of {data.calibration.frames_tried} sampled
                        frames, line match {Math.round(data.calibration.quality * 100)}%.
                    </p>

                    {data.warnings.map((warning, i) => (
                        <p key={i} style={{ color: "darkorange" }}>Warning: {warning}</p>
                    ))}

                    {/* Annotated video on the left, live top-down court on the right */}
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-start" }}>

                        <div>
                            <video
                                ref={videoRef}
                                src={result.url}
                                controls
                                width="640"
                                style={{ maxWidth: "100%" }}
                                onError={(e) =>
                                    setError(
                                        MEDIA_ERRORS[e.currentTarget.error?.code] ||
                                        "The video could not be played."
                                    )
                                }
                            />
                        </div>

                        <div>
                            <MiniCourt frames={data.frames} videoRef={videoRef} />
                            <p style={{ fontSize: 12, margin: "4px 0 0" }}>
                                Court position in metres, net at the top. It follows the video.
                            </p>
                        </div>

                    </div>

                    <p>
                        <a href={result.url} download={result.name}>
                            Download annotated video (.mp4, {result.sizeMb} MB)
                        </a>
                    </p>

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
                                                        name="heatmap-player"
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
                        <button onClick={() => saveText(`${result.baseName}_positions.csv`, toCsv(data.frames), "text/csv")}>
                            Download positions (.csv)
                        </button>
                        {" "}
                        <button onClick={() => saveText(`${result.baseName}_positions.json`, JSON.stringify(data, null, 2), "application/json")}>
                            Download all data (.json)
                        </button>
                    </p>

                </div>

            )}

        </div>
    );
}