import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import "./index.css";
import Upload from "./Upload.jsx";
import Analysis from "./Analysis.jsx";
import PoseEstimation from "./PoseEstimation.jsx";
import { FileProvider } from "./FileContent.jsx";

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <FileProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<Upload />} />
          <Route path="/analysis" element={<Analysis />} />
          <Route path="/pose_estimation" element={<PoseEstimation />} />
        </Routes>
      </BrowserRouter>
    </FileProvider>
  </StrictMode>,
);