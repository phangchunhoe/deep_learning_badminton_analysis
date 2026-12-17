import { useState, useEffect } from "react";
import { useFiles } from "./FileContent.jsx";

// Must match HOST / PORT in the backend's config.py
const API_URL = "http://localhost:8001";

// Human-readable text for <video> element errors
const MEDIA_ERRORS = {
    1: "Video loading was aborted.",
    2: "A network error stopped the video from loading.",
    3: "The browser could not decode the video.",
    4: "The browser does not support this video format.",
};

export default function Analysis() {

    const { files } = useFiles();

    const [loadingId, setLoadingId] = useState(null);
    const [status, setStatus] = useState("");
    const [result, setResult] = useState(null);   // { url, name, truncated, sizeMb }
    const [error, setError] = useState("");

    // Free the previous result's blob URL when it is replaced or we leave the page
    useEffect(() => {
        return () => {
            if (result) {
                URL.revokeObjectURL(result.url);
            }
        };
    }, [result]);

    // Send video to FastAPI
    const handleAnalysis = async (item) => {

        setLoadingId(item.id);
        setError("");
        setResult(null);
        setStatus("Uploading and analysing. This can take a few minutes, please keep this page open.");

        try {

            const formData = new FormData();
            formData.append("video", item.file);   // must match `video` in main.py

            console.log("[analysis] sending", item.file.name,
                (item.file.size / 1e6).toFixed(1), "MB to", `${API_URL}/analyze`);

            const response = await fetch(`${API_URL}/analyze`, {
                method: "POST",
                body: formData
            });

            console.log("[analysis] response received:", response.status,
                "content-length:", response.headers.get("content-length"));

            if (!response.ok) {
                // FastAPI sends { "detail": "..." } for HTTPException errors
                let message = `Video analysis failed (HTTP ${response.status})`;

                try {
                    const body = await response.json();
                    if (typeof body.detail === "string") {
                        message = body.detail;
                    }
                } catch {
                    // response wasn't JSON, keep the default message
                }

                throw new Error(message);
            }

            setStatus("Analysis finished. Downloading the result...");

            const blob = await response.blob();

            console.log("[analysis] blob downloaded:", blob.size, "bytes, type:", blob.type);

            if (blob.size === 0) {
                throw new Error("The server returned an empty video.");
            }

            const baseName = item.file.name.replace(/\.[^.]+$/, "");

            setResult({
                url: URL.createObjectURL(blob),
                name: `${baseName}_annotated.mp4`,
                truncated: response.headers.get("X-Truncated") === "true",
                sizeMb: (blob.size / 1e6).toFixed(1)
            });

            setStatus("Done.");

        } catch (err) {

            console.error("[analysis] failed:", err);
            setStatus("");

            // fetch() throws "Failed to fetch" when the server is unreachable,
            // the port is wrong, CORS blocks the response, or the page was
            // interrupted mid-download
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

    return (
        <div>

            <h1>Badminton Analysis</h1>

            <h3>Uploaded Videos</h3>

            {videos.length === 0 ? (

                <p>No videos available for analysis.</p>

            ) : (

                videos.map(item => (

                    <div key={item.id}>

                        <p>{item.file.name}</p>

                        <button
                            onClick={() => handleAnalysis(item)}
                            disabled={loadingId !== null}
                        >
                            {loadingId === item.id
                                ? "Analysing..."
                                : "Analyse Video"}
                        </button>

                    </div>

                ))

            )}

            {status && <p>{status}</p>}

            {error && <p style={{ color: "crimson" }}>{error}</p>}

            {result && (

                <div>
                    <h3>Analysis Results</h3>

                    {result.truncated && (
                        <p>
                            Warning: part of the video could not be read, so the
                            result is shorter than the original.
                        </p>
                    )}

                    <video
                        src={result.url}
                        controls
                        width="640"
                        onLoadedMetadata={(e) =>
                            console.log("[analysis] video ready:",
                                e.currentTarget.videoWidth, "x",
                                e.currentTarget.videoHeight)
                        }
                        onError={(e) =>
                            setError(
                                MEDIA_ERRORS[e.currentTarget.error?.code] ||
                                "The video could not be played."
                            )
                        }
                    />

                    <p>
                        <a href={result.url} download={result.name}>
                            Download annotated video (.mp4, {result.sizeMb} MB)
                        </a>
                    </p>

                </div>

            )}

        </div>
    );
}