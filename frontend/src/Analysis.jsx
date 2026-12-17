import { useState, useEffect } from "react";
import { useFiles } from "./FileContent.jsx";

// Must match HOST / PORT in the backend's config.py
const API_URL = "http://localhost:8001";

export default function Analysis() {

    const { files } = useFiles();

    const [loadingId, setLoadingId] = useState(null);
    const [result, setResult] = useState(null);   // { url, name, truncated }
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

        try {

            const formData = new FormData();
            formData.append("video", item.file);   // must match `video` in main.py

            const response = await fetch(`${API_URL}/analyze`, {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                // FastAPI sends { "detail": "..." } for HTTPException errors
                let message = "Video analysis failed";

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

            const blob = await response.blob();
            const baseName = item.file.name.replace(/\.[^.]+$/, "");

            setResult({
                url: URL.createObjectURL(blob),
                name: `${baseName}_annotated.mp4`,
                truncated: response.headers.get("X-Truncated") === "true"
            });

        } catch (err) {

            console.error(err);

            // fetch() throws "Failed to fetch" when the server is unreachable,
            // the port is wrong, or CORS blocks the response
            setError(
                err.message === "Failed to fetch"
                    ? "Could not reach the analysis server. Check that the backend is running and the port is correct."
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

            {loadingId !== null && (
                <p>
                    Analysing video. This can take a few minutes, please keep
                    this page open.
                </p>
            )}

            {error && <p>{error}</p>}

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
                    />

                    <p>
                        <a href={result.url} download={result.name}>
                            Download annotated video (.mp4)
                        </a>
                    </p>

                </div>

            )}

        </div>
    );
}