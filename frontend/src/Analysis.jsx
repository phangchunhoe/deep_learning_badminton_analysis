
import { useState, useEffect } from "react";
import { useFiles } from "./context/FileContext.jsx";

export default function Analysis() {

    const { files } = useFiles();

    const [loadingId, setLoadingId] = useState(null);
    const [resultVideo, setResultVideo] = useState(null);
    const [error, setError] = useState("");

    // Clean up previous result URL
    useEffect(() => {
        return () => {
            if (resultVideo) {
                URL.revokeObjectURL(resultVideo);
            }
        };
    }, [resultVideo]);

    // Send video to FastAPI
    const handleAnalysis = async (item) => {

        setLoadingId(item.id);
        setError("");

        try {

            const formData = new FormData();

            formData.append("video", item.file);

            const response = await fetch(
                "http://localhost:8000/analyze",
                {
                    method: "POST",
                    body: formData
                }
            );

            if (!response.ok) {
                throw new Error("Video analysis failed");
            }

            const blob = await response.blob();

            const videoURL = URL.createObjectURL(blob);

            setResultVideo(videoURL);

        } catch (err) {

            console.error(err);
            setError(err.message);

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

            {error && <p>{error}</p>}

            {resultVideo && (

                <div>
                    <h3>Analysis Results</h3>

                    <video
                        src={resultVideo}
                        controls
                        width="640"
                    />

                </div>

            )}

        </div>
    );
}
