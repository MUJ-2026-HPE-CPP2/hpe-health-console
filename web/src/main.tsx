import { StrictMode, lazy, Suspense } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/inter";
import "@xyflow/react/dist/style.css";
import App from "./App";
import "./styles.css";

// /operations is the operator console; every other path is the workflow canvas.
const OperatorApp = lazy(() => import("./operator/OperatorApp"));
const isOperator = window.location.pathname.startsWith("/operations");
if (isOperator) document.body.classList.add("operator-view");

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {isOperator ? (
      <Suspense fallback={null}>
        <OperatorApp />
      </Suspense>
    ) : (
      <App />
    )}
  </StrictMode>,
);
