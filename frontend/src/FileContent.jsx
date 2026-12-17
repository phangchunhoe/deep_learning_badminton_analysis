// To hold onto the uploaded files
// useFiles() allows other components to access those files
// Both upload and analysis can access the same state.

import { createContext, useContext, useState } from "react";

const FileContext = createContext(null);

export function FileProvider({ children }) {
    const [files, setFiles] = useState([]);

    return (
        <FileContext.Provider value={{ files, setFiles }}>
            {children}
        </FileContext.Provider>
    );
}

export function useFiles() {
    return useContext(FileContext);
}
