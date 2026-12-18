// To hold onto the uploaded files AND their analysis results.
// useFiles() allows other components to access them.
// Upload and Analysis share the same state, so leaving the Analysis page and coming back
// shows the saved result instead of running the analysis again.

import { createContext, useContext, useState } from "react";

const FileContext = createContext(null);

export function FileProvider({ children }) {
    const [files, setFiles] = useState([]);
    const [results, setResults] = useState({});   // file id -> JSON returned by POST /analysis

    const saveResult = (id, data) => {
        setResults(previous => ({ ...previous, [id]: data }));
    };

    const clearResult = (id) => {
        setResults(previous => {
            const next = { ...previous };
            delete next[id];
            return next;
        });
    };

    return (
        <FileContext.Provider value={{ files, setFiles, results, saveResult, clearResult }}>
            {children}
        </FileContext.Provider>
    );
}

export function useFiles() {
    return useContext(FileContext);
}