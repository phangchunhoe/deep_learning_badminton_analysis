
import { useEffect, useRef, useState } from "react";
import "./Upload.css";
import { useNavigate } from "react-router-dom";
import { useFiles } from "./FileContent.jsx";

export default function Upload() {

    const navigate = useNavigate();

    // Get shared file state
    const { files, setFiles } = useFiles();

    const [isDragging, setIsDragging] = useState(false);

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
        <div className="app">

            <nav className="navbar">
                <h2>Badminton Analysis</h2>
            </nav>

            <main className="main-content">

                <h1>Badminton Performance Analysis</h1>

                <p className="subtitle">
                    Upload your badminton footage or images to get started with
                    performance analysis.
                </p>

                <section
                    className={`upload-section ${isDragging ? 'drag-active' : ''}`}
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

                    <div className="upload-icon">↑</div>

                    <h3>Upload your files</h3>

                    <p>
                        Drag and drop your badminton images or videos here.
                    </p>

                    <label htmlFor="file-upload" className="upload-button">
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

                    <span className="file-types">
                        Supported formats: JPG, PNG, MP4
                    </span>

                </section>

                <section className="preview-section">

                    <div className="preview-heading">
                        <h3>Uploaded Assets</h3>
                        <span>{files.length} file(s) selected</span>
                    </div>

                    {files.length === 0 ? (

                        <div className="empty-state">
                            <p>No files uploaded yet.</p>
                        </div>

                    ) : (

                        <div className="file-grid">

                            {files.map((item) => (

                                <div className="file-card" key={item.id}>

                                    {item.file.type.startsWith("image/") ? (

                                        <img
                                            src={item.preview}
                                            alt={item.file.name}
                                            className="file-preview"
                                        />

                                    ) : (

                                        <video
                                            src={item.preview}
                                            className="file-preview"
                                            controls
                                        />

                                    )}

                                    <div className="file-info">

                                        <span className="file-name">
                                            {item.file.name}
                                        </span>

                                        <button
                                            className="remove-button"
                                            onClick={() => removeFile(item.id)}
                                        >
                                            Remove
                                        </button>

                                    </div>

                                </div>

                            ))}

                        </div>

                    )}

                </section>

                <button
                    className="analyse-button"
                    onClick={handleAnalysis}
                    disabled={files.length === 0}
                >
                    Start Analysis →
                </button>

                <button
                    className="analyse-button"
                    onClick={handlePoseEstimation}
                    disabled={files.length === 0}
                >
                    Estimate Court Positions →
                </button>

            </main>

        </div>
    );
}
