import { useEffect, useMemo, useRef, useState } from "react";
import "./Upload.css";
import { useNavigate } from "react-router-dom";
import { useFiles } from "./FileContent.jsx";
import { getPixelArt } from "./pixelArt.js";


// TODO: replace with your repository URL
const GITHUB_REPO_URL = "https://github.com/phangchunhoe/deep_learning_badminton_analysis";

// Human readable file size, e.g. "12.3 MB"
const formatSize = (bytes) => {
    if (!bytes) return "";
    if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

export default function Upload() {
    const navigate = useNavigate();

    // Handle Logo Transitioning
    const titleRef = useRef(null);
    const mountedAt = useRef(performance.now());
    const [leaving, setLeaving] = useState(false);

    // Get shared file state
    const { files, setFiles } = useFiles();

    const [isDragging, setIsDragging] = useState(false);

    // Pixel art sprites (generated once, no image files needed)
    const art = useMemo(() => getPixelArt(), []);

    // Marina Bay Sands easter egg: click it and the rooftop boat grows an engine and flies off
    const [flying, setFlying] = useState(false);
    const rocketRef = useRef(null);
    const padRef = useRef(null);
    const boatRef = useRef(null);
    const startRectRef = useRef(null);

    const launchRocket = () => {
        if (flying) return;
        if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
        // remember exactly where the boat is right now (it may be floating on hover)
        startRectRef.current = boatRef.current.getBoundingClientRect();
        setFlying(true);
    };

    useEffect(() => {
        if (!flying) return undefined;

        let cancelled = false;
        const animations = [];
        const rocket = rocketRef.current;
        const pad = padRef.current;
        const engine = rocket.querySelector(".gm-engine");
        const thrust = rocket.querySelector(".gm-thrust");
        const start = startRectRef.current;

        const center = (rect) => ({
            x: rect.left + rect.width / 2,
            y: rect.top + rect.height / 2
        });

        // keyframes from absolute times in ms: [ms, transform, easing to the next one]
        const frames = (list, total) =>
            list.map(([ms, transform, easing]) => ({
                transform,
                offset: ms / total,
                ...(easing ? { easing } : {})
            }));

        const fly = async () => {
            try {
                const vh = window.innerHeight;
                const rw = rocket.offsetWidth;
                const rh = rocket.offsetHeight;
                const p = (x, y, deg) =>
                    `translate(${x - rw / 2}px, ${y - rh / 2}px) rotate(${deg}deg)`;

                // ---- 1) engine grows, flame ignites, the boat climbs and leaves through the left edge
                const s = center(start);
                const yFly = Math.min(Math.max(vh * 0.22, rh), s.y - 160);
                const p1 = { x: s.x - 150, y: s.y - 90 };
                const x2 = Math.max(p1.x - (p1.y - yFly) / Math.tan(Math.PI / 6), 140);
                const climb = (Math.atan2(p1.y - yFly, p1.x - x2) * 180) / Math.PI;
                const D1 = 2850 + (x2 - 80 + rw) / 0.55;

                const out = rocket.animate(
                    frames([
                        [0, p(s.x, s.y, 0)],
                        [750, p(s.x, s.y, 0)],
                        [850, p(s.x + 2, s.y, 0)],
                        [950, p(s.x - 2, s.y, 0)],
                        [1050, p(s.x + 2, s.y, 0)],
                        [1150, p(s.x - 2, s.y - 2, 0)],
                        [1400, p(s.x, s.y - 8, 0), "ease-in"],
                        [2100, p(p1.x, p1.y, climb), "linear"],
                        [2700, p(x2, yFly, climb)],
                        [2850, p(x2 - 80, yFly, 0), "linear"],
                        [D1, p(-rw, yFly, 0)]
                    ], D1),
                    { duration: D1, fill: "forwards" }
                );
                const grow = engine.animate(
                    [
                        { transform: "scaleX(0)", offset: 0, easing: "steps(5)" },
                        { transform: "scaleX(1)", offset: 600 / D1 },
                        { transform: "scaleX(1)", offset: 1 }
                    ],
                    { duration: D1, fill: "forwards" }
                );
                const ignite = thrust.animate(
                    [
                        { opacity: 0, offset: 0 },
                        { opacity: 0, offset: 600 / D1, easing: "steps(2)" },
                        { opacity: 1, offset: 700 / D1 },
                        { opacity: 1, offset: 1 }
                    ],
                    { duration: D1, fill: "forwards" }
                );
                animations.push(out, grow, ignite);
                await out.finished;
                if (cancelled) return;

                // ---- 2) back in from the right edge, hover, rise a little, retract the engine, land
                const vw = window.innerWidth;
                const land = center(pad.getBoundingClientRect());
                const hoverY = land.y - 100;
                const enterY = Math.max(land.y - 210, rh);
                const tilt = (Math.atan2(hoverY - enterY, vw + rw - land.x) * 180) / Math.PI;
                const D2 = 3100;

                const back = rocket.animate(
                    frames([
                        [0, p(vw + rw, enterY, -tilt), "cubic-bezier(.15,.7,.3,1)"],
                        [1300, p(land.x, hoverY, 0), "ease-in-out"],
                        [1750, p(land.x, hoverY - 16, 0)],
                        [2250, p(land.x, hoverY - 16, 0), "ease-in-out"],
                        [2950, p(land.x, land.y, 0)],
                        [D2, p(land.x, land.y, 0)]
                    ], D2),
                    { duration: D2, fill: "forwards" }
                );
                const shutOff = thrust.animate(
                    [
                        { opacity: 1, offset: 0 },
                        { opacity: 1, offset: 1500 / D2, easing: "steps(2)" },
                        { opacity: 0, offset: 1600 / D2 },
                        { opacity: 0, offset: 1 }
                    ],
                    { duration: D2, fill: "forwards" }
                );
                const retract = engine.animate(
                    [
                        { transform: "scaleX(1)", offset: 0 },
                        { transform: "scaleX(1)", offset: 1800 / D2, easing: "steps(5)" },
                        { transform: "scaleX(0)", offset: 2300 / D2 },
                        { transform: "scaleX(0)", offset: 1 }
                    ],
                    { duration: D2, fill: "forwards" }
                );
                animations.push(back, shutOff, retract);
                out.cancel();
                grow.cancel();
                ignite.cancel();
                await back.finished;
            } catch (error) {
                // the animation was cancelled (page left or reset)
            }

            if (!cancelled) setFlying(false);
        };

        fly();

        return () => {
            cancelled = true;
            animations.forEach((animation) => animation.cancel());
        };
    }, [flying]);

    // Keep track of files for preview cleanup
    const filesRef = useRef(files);

    useEffect(() => {
        filesRef.current = files;
    }, [files]);

    // Clean up preview URLs when leaving Upload
    useEffect(() => {
        return () => {
            filesRef.current.forEach((item) => {
                URL.revokeObjectURL(item.preview);
            });
        };
    }, []);

    // Process selected or dropped files
    const processFiles = (selectedFiles) => {

        const validFiles = Array.from(selectedFiles).filter(file => {
            const extension = file.name.split('.').pop().toLowerCase();

            return ['jpg', 'jpeg', 'png', 'mp4'].includes(extension);
        });

        const newFiles = validFiles.map(file => ({
            id: crypto.randomUUID(),
            file: file,
            preview: URL.createObjectURL(file)
        }));

        setFiles(previousFiles => [...previousFiles, ...newFiles]);
    };

    // Handle normal file selection
    const handleFileUpload = (event) => {
        processFiles(event.target.files);
        event.target.value = '';
    };

    // Handle drag and drop
    const handleDrop = (event) => {
        event.preventDefault();
        setIsDragging(false);

        processFiles(event.dataTransfer.files);
    };

    // Remove uploaded file
    const removeFile = (id) => {

        const selectedFile = files.find(item => item.id === id);

        if (selectedFile) {
            URL.revokeObjectURL(selectedFile.preview);
        }

        setFiles(previousFiles =>
            previousFiles.filter(item => item.id !== id)
        );
    };

    // Navigate to analysis page
    const handleAnalysis = () => {
        if (leaving) return;

        const title = titleRef.current;
        const sky = (performance.now() - mountedAt.current) / 1000;   // keeps the clouds in place
        const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

        if (!title || reduced) {
            navigate("/analysis", { state: { sky } });
            return;
        }

        setLeaving(true);

        // Target = where .ga-logo sits on the analysis page (centred, vertically in the header)
        const small = window.matchMedia("(max-width: 480px)").matches;
        const targetSize = small ? 14 : 18;
        const targetY = small ? 31 : 41;

        const rect = title.getBoundingClientRect();
        const scale = targetSize / parseFloat(getComputedStyle(title).fontSize);
        const dx = window.innerWidth / 2 - (rect.left + rect.width / 2);
        const dy = targetY - (rect.top + rect.height / 2);

        title.animate(
            [
                { transform: "translate(0, 0) scale(1)" },
                { transform: `translate(${dx}px, ${dy}px) scale(${scale})` }
            ],
            { duration: 900, easing: "cubic-bezier(.65, 0, .35, 1)", fill: "forwards" }
        ).finished
            .then(() => navigate("/analysis", { state: { sky } }))
            .catch(() => setLeaving(false));
    };

    // Navigate to court position estimation page
    const handlePoseEstimation = () => {
        navigate("/pose_estimation");
    };

    return (
        <div className={`gm-scene ${leaving ? "is-leaving" : ""}`} style={{ "--bush-h": art.bushBack.h }}>

            {/* Sky decorations */}
            <div className="gm-sky" aria-hidden="true">
                <img
                    className="gm-sun"
                    src={art.sun.src}
                    alt=""
                    style={{ "--w": art.sun.w }}
                />
                {art.clouds.map((cloud, index) => (
                    <img
                        key={index}
                        className={`gm-cloud gm-cloud--${index + 1}`}
                        src={cloud.src}
                        alt=""
                        style={{ "--w": cloud.w }}
                    />
                ))}
            </div>

            {/* Floating GitHub button */}
            <a
                className="gm-github"
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noopener noreferrer"
            >
                <svg
                    className="gm-github-icon"
                    viewBox="0 0 16 16"
                    aria-hidden="true"
                >
                    <path
                        fill="currentColor"
                        d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"
                    />
                </svg>
                <span>Visit GitHub Repo</span>
            </a>

            {/* Back row of bushes */}
            <div
                className="gm-bushes gm-bushes--back"
                aria-hidden="true"
                style={{
                    backgroundImage: `url(${art.bushBack.src})`,
                    "--tw": art.bushBack.w,
                    "--th": art.bushBack.h
                }}
            />

            <main className="gm-stage">

                {/* LEFT: upload box */}
                <section
                    className={`gm-left gm-panel ${isDragging ? 'is-dragging' : ''}`}
                    onDragEnter={(event) => {
                        event.preventDefault();
                        setIsDragging(true);
                    }}
                    onDragOver={(event) => {
                        event.preventDefault();
                        setIsDragging(true);
                    }}
                    onDragLeave={(event) => {
                        event.preventDefault();

                        if (!event.currentTarget.contains(event.relatedTarget)) {
                            setIsDragging(false);
                        }
                    }}
                    onDrop={handleDrop}
                >

                    <span className="gm-tag">Step 1 · Upload</span>

                    <div className="gm-dropzone">

                        <img
                            className="gm-arrow"
                            src={art.arrow.src}
                            alt=""
                            aria-hidden="true"
                            style={{ "--w": art.arrow.w }}
                        />

                        <h3>{isDragging ? "Drop it!" : "Upload your files"}</h3>

                        <p>
                            Drag and drop your badminton images or videos here.
                        </p>

                        <label htmlFor="file-upload" className="gm-btn">
                            Browse Files
                        </label>

                        <input
                            id="file-upload"
                            type="file"
                            accept=".jpg,.jpeg,.png,.mp4,image/jpeg,image/png,video/mp4"
                            multiple
                            onChange={handleFileUpload}
                            hidden
                        />

                        <span className="gm-formats">
                            Supported formats: JPG, PNG, MP4
                        </span>

                    </div>

                    <div className="gm-queue">

                        <div className="gm-queue-head">
                            <h3>Uploaded Assets</h3>
                            <span>{files.length} file(s) selected</span>
                        </div>

                        {files.length === 0 ? (

                            <div className="gm-empty">
                                <p>No files uploaded yet.</p>
                            </div>

                        ) : (

                            <div className="gm-file-list">

                                {files.map((item) => {

                                    const isImage = item.file.type.startsWith("image/");
                                    const extension = item.file.name.split(".").pop().toUpperCase();
                                    const size = formatSize(item.file.size);

                                    return (
                                        <div className="gm-file-tile" key={item.id}>

                                            {isImage ? (

                                                <img
                                                    src={item.preview}
                                                    alt={item.file.name}
                                                    className="gm-file-preview"
                                                />

                                            ) : (

                                                <video
                                                    src={item.preview}
                                                    className="gm-file-preview"
                                                    muted
                                                    loop
                                                    playsInline
                                                    preload="metadata"
                                                    onMouseEnter={(event) => event.currentTarget.play().catch(() => {})}
                                                    onMouseLeave={(event) => event.currentTarget.pause()}
                                                />

                                            )}

                                            <div className="gm-file-info">

                                                <span className="gm-file-name" title={item.file.name}>
                                                    {item.file.name}
                                                </span>

                                                <span className="gm-file-meta">
                                                    {extension}{size && ` · ${size}`}
                                                </span>

                                            </div>

                                            <button
                                                className="gm-remove"
                                                onClick={() => removeFile(item.id)}
                                            >
                                                Remove
                                            </button>

                                        </div>
                                    );
                                })}

                            </div>

                        )}

                    </div>

                </section>

                {/* RIGHT: hero art, title, analyse button */}
                <section className="gm-right">

                    <div className="gm-hero-wrap">
                        <img
                            className="gm-hero"
                            src={art.hero.src}
                            alt="Pixel art badminton racket and shuttlecock"
                            style={{ "--w": art.hero.w }}
                        />
                        <span className="gm-sparkle gm-sparkle--1" aria-hidden="true" />
                        <span className="gm-sparkle gm-sparkle--2" aria-hidden="true" />
                        <span className="gm-sparkle gm-sparkle--3" aria-hidden="true" />
                    </div>

                    <h1 className="gm-title" ref={titleRef}>Goodminton</h1>

                    <p className="gm-tagline">
                        Deep Learning for Badminton Enthusiasts
                    </p>

                    <div className="gm-cta">
                        <button
                            className="gm-analyse"
                            onClick={handleAnalysis}
                            disabled={files.length === 0}
                        >
                            Start Analysis
                        </button>

                        {files.length === 0 && (
                            <p className="gm-hint">add a file to unlock</p>
                        )}
                    </div>

                </section>

            </main>

            {/* Front row of bushes + grass */}
            <div
                className="gm-bushes gm-bushes--front"
                aria-hidden="true"
                style={{
                    backgroundImage: `url(${art.bushFront.src})`,
                    "--tw": art.bushFront.w,
                    "--th": art.bushFront.h
                }}
            />

            {/* Marina Bay Sands: hover = boat floats up, click = rocket loop */}
            <button
                type="button"
                className={`gm-mbs ${flying ? "is-flying" : ""}`}
                onClick={launchRocket}
                aria-label="Marina Bay Sands. Click to launch the rooftop boat as a rocket."
                style={{
                    "--tw": art.mbsTowers.w,
                    "--bw": art.mbsBoat.w,
                    "--overlap": 2
                }}
            >
                <span className="gm-mbs-boat-wrap" ref={padRef}>
                    <img className="gm-mbs-boat" ref={boatRef} src={art.mbsBoat.src} alt="" />
                </span>
                <img className="gm-mbs-towers" src={art.mbsTowers.src} alt="" />
            </button>

            {/* The flying boat: grows an engine on its right end and takes off */}
            <div
                className={`gm-rocket ${flying ? "is-on" : ""}`}
                ref={rocketRef}
                aria-hidden="true"
                style={{
                    "--bw": art.mbsBoat.w,
                    "--ew": art.engine.w,
                    "--eh": art.engine.h,
                    "--fw": art.thrustA.w
                }}
            >
                <img className="gm-rocket-boat" src={art.mbsBoat.src} alt="" />
                <div className="gm-engine-mount">
                    <div className="gm-thrust">
                        <img className="gm-thrust-a" src={art.thrustA.src} alt="" />
                        <img className="gm-thrust-b" src={art.thrustB.src} alt="" />
                    </div>
                    <img className="gm-engine" src={art.engine.src} alt="" />
                </div>
            </div>

        </div>
    );
}