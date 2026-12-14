import type { NextConfig } from "next";

const isDev = process.env.NODE_ENV === "development";

const nextConfig: NextConfig = {
  // Production is a static export bundled with the Python package; the dev
  // server proxies API calls to the local FastAPI process instead.
  ...(isDev ? {} : { output: "export" as const }),
  trailingSlash: true,

  // Disable image optimization (not compatible with static export)
  images: {
    unoptimized: true,
  },

  ...(isDev
    ? {
        async rewrites() {
          return [
            {
              source: "/api/:path*",
              destination: "http://127.0.0.1:8765/api/:path*",
            },
          ];
        },
      }
    : {}),
};

export default nextConfig;
