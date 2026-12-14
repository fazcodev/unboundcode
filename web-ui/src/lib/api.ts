/**
 * Same-origin API fetch with the dashboard mutation header.
 *
 * The server rejects any non-GET /api request that lacks
 * X-UnboundCode-Client: dashboard. Attaching it here, instead of in every
 * page, keeps a cookie-only request from being treated as CSRF-safe.
 */
export async function apiFetch(
  input: RequestInfo | URL,
  init: RequestInit = {},
): Promise<Response> {
  const method = (
    init.method ??
    (typeof input === "object" && "method" in input ? input.method : "GET") ??
    "GET"
  ).toUpperCase();

  const headers = new Headers(init.headers);
  if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
    headers.set("X-UnboundCode-Client", "dashboard");
  }

  return fetch(input, {
    ...init,
    headers,
    credentials: init.credentials ?? "same-origin",
  });
}
