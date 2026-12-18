// Shared by Analysis.jsx and PoseEstimation.jsx

// Must match HOST / PORT in the backend's config.py
export const API_URL = "http://localhost:8001";

// Human-readable text for <video> element errors
export const MEDIA_ERRORS = {
    1: "Video loading was aborted.",
    2: "A network error stopped the video from loading.",
    3: "The browser could not decode the video.",
    4: "The browser does not support this video format.",
};

// Turn a failed fetch Response into an Error with the backend's message (FastAPI sends { detail })
export async function errorFromResponse(response, fallback) {
    let message = `${fallback} (HTTP ${response.status})`;
    try {
        const body = await response.json();
        if (typeof body.detail === "string") {
            message = body.detail;
        }
    } catch {
        // response wasn't JSON, keep the default message
    }
    return new Error(message);
}