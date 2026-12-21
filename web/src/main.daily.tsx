import { StrictMode, Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/inter";
import "@xyflow/react/dist/style.css";
import "./styles.css";

const DailyOperatorApp = lazy(() => import("./operator-daily/OperatorApp"));
document.body.classList.add("operator-view");

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Suspense fallback={null}>
      <DailyOperatorApp />
    </Suspense>
  </StrictMode>,
);
