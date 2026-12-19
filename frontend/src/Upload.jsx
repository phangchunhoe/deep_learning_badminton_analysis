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

    // Get shared file state
    const { files, setFiles } = useFiles();

    const [isDragging, setIsDragging] = useState(false);

    // Pixel art sprites (generated once, no image files needed)
    const art = useMemo(() => getPixelArt(), []);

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
        navigate("/analysis");
    };

    // Navigate to court position estimation page
    const handlePoseEstimation = () => {
        navigate("/pose_estimation");
    };

    return (
        <div className="gm-scene" style={{ "--bush-h": art.bushBack.h }}>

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

                    <h1 className="gm-title">Goodminton</h1>

                    <p className="gm-tagline">
                        upload footage · spot your weak shots · level up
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

        </div>
    );
}