import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        void: "#080B12",
        space: "#101625",
        elevated: "#151C2C",
        neural: "#9B7BFF",
        cyan: "#55D6E8",
        signal: "#477BFF",
        amber: "#F3B969",
        primary: "#F4F5FA",
        secondary: "#9CA3B8",
      },
      fontFamily: {
        sans: ["var(--font-inter)", "Inter", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};

export default config;
