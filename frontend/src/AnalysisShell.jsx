import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { getPixelArt } from "./pixelArt.js";
import { API_URL } from "./api.js";

// TODO: keep in sync with Upload.jsx
const GITHUB_REPO_URL = "https://github.com/phangchunhoe/deep_learning_badminton_analysis";

// Same animation-delay values as .gm-cloud--1..3 in Upload.css (seconds)
const CLOUD_DELAYS = [-40, -150, -190];

const CHECK_EVERY_MS = 8000;
const CHECK_TIMEOUT_MS = 4000;

// 9x9 pixel arrow, drawn as SVG rects so it stays razor sharp at any size
const BACK_ICON = [
    "....#....",
    "...##....",
    "..###....",
    ".########",
    "#########",
    ".########",
    "..###....",
    "...##....",
    "....#...."
];

function PixelBack() {
    return (
        <svg className="ga-back-icon" viewBox="0 0 9 9" aria-hidden="true" shapeRendering="crispEdges">
            {BACK_ICON.flatMap((row, y) =>
                [...row].map((ch, x) =>
                    ch === "#"
                        ? <rect key={`${x}-${y}`} x={x} y={y} width="1" height="1" fill="currentColor" />
                        : null
                )
            )}
        </svg>
    );
}

// Thumbnail made from the File itself. Upload.jsx revokes its preview URLs when you
// leave that page, so the analysis page needs its own object URL.
export function VideoThumb({ file }) {

    const [url, setUrl] = useState("");

    useEffect(() => {
        const objectUrl = URL.createObjectURL(file);
        setUrl(objectUrl);
        return () => URL.revokeObjectURL(objectUrl);
    }, [file]);

    return (
        <video
            className="ga-thumb"
            src={url ? `${url}#t=0.1` : undefined}
            muted
            loop
            playsInline
            preload="metadata"
            onMouseEnter={(event) => event.currentTarget.play().catch(() => {})}
            onMouseLeave={(event) => event.currentTarget.pause()}
        />
    );
}

/**
 * Props
 *   busy     a video is being analysed (the status check pauses, the server may be slow)
 *   covered  the front grass has slid up over the whole screen (results view)
 *   onBack   called by the back button while covered, instead of leaving the page
 *   overlay  content drawn on top of the grass, below the top bar
 */
export default function AnalysisShell({ busy = false, covered = false, onBack, overlay = null, children }) {

    const art = useMemo(() => getPixelArt(), []);

    // Upload.jsx passes how long its clouds have been drifting, so they carry on from the same spot
    const location = useLocation();
    const skyOffset = useRef(location.state?.sky ?? 0).current;

    // null = still checking, true = reachable, false = unreachable
    const [backend, setBackend] = useState(null);

    // While a video is being analysed the server may be too busy to answer, so don't turn red then.
    // In the results view the status plate is hidden, so there is nothing to keep up to date either.
    const pausedRef = useRef(busy || covered);
    useEffect(() => {
        pausedRef.current = busy || covered;
    }, [busy, covered]);

    useEffect(() => {

        let cancelled = false;
        let timer;

        const check = async () => {

            if (!pausedRef.current) {

                const controller = new AbortController();
                const timeout = setTimeout(() => controller.abort(), CHECK_TIMEOUT_MS);

                try {
                    // no-cors: any HTTP answer counts as "connected"; only a network failure rejects
                    await fetch(API_URL, { mode: "no-cors", cache: "no-store", signal: controller.signal });
                    if (!cancelled) setBackend(true);
                } catch {
                    if (!cancelled) setBackend(false);
                } finally {
                    clearTimeout(timeout);
                }
            }

            if (!cancelled) timer = setTimeout(check, CHECK_EVERY_MS);
        };

        check();

        return () => {
            cancelled = true;
            clearTimeout(timer);
        };
    }, []);

    const label =
        backend === null ? "checking backend..."
        : backend ? "can connect to backend port"
        : "womp womp cannot connect to backend";

    const dotState = backend === null ? "is-wait" : backend ? "is-up" : "is-down";

    const backToVideos = covered && Boolean(onBack);

    return (
        <div
            className={`ga-scene ${covered ? "is-covered" : ""}`}
            style={{ "--bush-h": art.bushBack.h }}
        >

            <div className="ga-sky" aria-hidden="true">
                <img className="ga-sun" src={art.sun.src} alt="" style={{ "--w": art.sun.w }} />
                {art.clouds.map((cloud, index) => (
                    <img
                        key={index}
                        className={`ga-cloud ga-cloud--${index + 1}`}
                        src={cloud.src}
                        alt=""
                        style={{
                            "--w": cloud.w,
                            animationDelay: `${CLOUD_DELAYS[index] - skyOffset}s`
                        }}
                    />
                ))}
            </div>

            <div
                className="ga-bushes ga-bushes--back"
                aria-hidden="true"
                style={{
                    backgroundImage: `url(${art.bushBack.src})`,
                    "--tw": art.bushBack.w,
                    "--th": art.bushBack.h
                }}
            />

            {/* back | dot + status | GOODMINTON | github */}
            <header className="ga-header">

                <div className="ga-header-side ga-header-left">

                    <Link
                        className="ga-back"
                        to="/"
                        aria-label={backToVideos ? "Back to videos" : "Back to uploads"}
                        title={backToVideos ? "Back to videos" : "Back to uploads"}
                        onClick={(event) => {
                            // In the results view "back" lowers the grass instead of leaving the page
                            if (backToVideos) {
                                event.preventDefault();
                                onBack();
                            }
                        }}
                    >
                        <PixelBack />
                    </Link>

                    <div
                        className={`ga-status ${covered ? "is-hidden" : ""}`}
                        role="status"
                        title={label}
                        aria-hidden={covered}
                    >
                        <span className={`ga-dot ${dotState}`} aria-hidden="true" />
                        <span className="ga-status-text">{label}</span>
                    </div>

                </div>

                {/* lands exactly where the title from the upload page flies to */}
                <div className="ga-logo">Goodminton</div>

                <div className="ga-header-side ga-header-right">

                    <a
                        className="ga-github"
                        href={GITHUB_REPO_URL}
                        target="_blank"
                        rel="noopener noreferrer"
                    >
                        <svg className="ga-github-icon" viewBox="0 0 16 16" aria-hidden="true">
                            <path
                                fill="currentColor"
                                d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"
                            />
                        </svg>
                        <span>Visit GitHub Repo</span>
                    </a>

                </div>

            </header>

            <main className="ga-main">
                <div className="ga-content">
                    {children}
                </div>
            </main>

            {/* The front grass. At rest only its bushy top edge peeks up from the bottom;
                when `covered` it slides up until the dark green fill fills the whole screen. */}
            <div
                className="ga-curtain"
                aria-hidden="true"
                style={{ "--tw": art.bushFront.w, "--th": art.bushFront.h }}
            >
                <div
                    className="ga-bushes ga-curtain-edge"
                    style={{ backgroundImage: `url(${art.bushFront.src})` }}
                />
            </div>

            {overlay}

        </div>
    );
}