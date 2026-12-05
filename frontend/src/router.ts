/** Tiny History-API router: `/share/:code`, `#/share/:code`, or `?share=:code`; else the app shell. */
import { useSyncExternalStore } from "react";

export type Route = { name: "app" } | { name: "share"; code: string };
const EVT = "papercraft:navigate";

export function parseRoute(loc: Pick<Location, "pathname" | "hash" | "search"> = window.location): Route {
  const m = /^\/share\/([^/?#]+)/.exec(loc.pathname) ?? /^#\/?share\/([^/?#]+)/.exec(loc.hash) ?? (loc.search ? /[?&]share=([^&#]+)/.exec(loc.search) : null);
  return m ? { name: "share", code: decodeURIComponent(m[1]) } : { name: "app" };
}

let cached: { key: string; route: Route } | null = null;
function snapshot(): Route {
  const key = window.location.pathname + window.location.search + window.location.hash;
  if (cached?.key !== key) cached = { key, route: parseRoute() };
  return cached.route;
}

function subscribe(cb: () => void): () => void {
  for (const e of ["popstate", "hashchange", EVT]) window.addEventListener(e, cb);
  return () => { for (const e of ["popstate", "hashchange", EVT]) window.removeEventListener(e, cb); };
}

export const useRoute = (): Route => useSyncExternalStore(subscribe, snapshot, () => ({ name: "app" }) as Route);

export function navigate(path: string, replace = false): void {
  window.history[replace ? "replaceState" : "pushState"](null, "", path);
  window.dispatchEvent(new Event(EVT));
}

export const sharePath = (code: string): string => `/share/${encodeURIComponent(code)}`;
