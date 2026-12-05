import { useCallback, useEffect } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import { useT } from "./i18n";

/** Where a cross-page jump came from, carried in the history entry so the target page can offer a way back. */
export type Back = { to: string; label: string };
type NavState = { back?: Back } | null;

/**
 * Navigate to another page and remember the current one, so the target shows a "back to …" button.
 * `from` overrides the remembered location (e.g. to pin a selected row that is not in the URL yet).
 */
export function useJump() {
  const nav = useNavigate();
  const location = useLocation();
  return useCallback(
    (to: string, label: string, from?: string) => nav(to, { state: { back: { to: from ?? location.pathname + location.search, label } } satisfies NavState }),
    [nav, location.pathname, location.search],
  );
}

/**
 * Read a one-shot query parameter (e.g. `?model=…`), hand it to `apply`, then drop it from the URL
 * without leaving a history entry and without losing the "back" state of the current entry.
 */
export function useConsumeParam(name: string, apply: (value: string) => void) {
  const [search] = useSearchParams();
  const nav = useNavigate();
  const location = useLocation();
  const value = search.get(name);
  useEffect(() => {
    if (value === null) return;
    apply(value);
    const rest = new URLSearchParams(search);
    rest.delete(name);
    const query = rest.toString();
    nav(location.pathname + (query ? `?${query}` : ""), { replace: true, state: location.state });
  }, [value]); // eslint-disable-line react-hooks/exhaustive-deps
}

/** "← Back to …" bar shown above any page that was reached through useJump. */
export function BackBar() {
  const t = useT();
  const nav = useNavigate();
  const location = useLocation();
  const back = (location.state as NavState)?.back;
  if (!back) return null;
  const go = () => {
    // The jump pushed exactly one entry, so stepping back restores the source page; fall back when opened fresh.
    if ((window.history.state?.idx ?? 0) > 0) nav(-1);
    else nav(back.to, { replace: true });
  };
  return (
    <div className="back-bar">
      <button className="btn sm back-btn" onClick={go} title={back.to}>
        <ArrowLeft size={13} /> {t("back_to", { page: back.label })}
      </button>
    </div>
  );
}
