/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        parchment: "#F4F0E7",
        surface: "#FAF8F2",
        ink: "#252720",
        graphite: "#77776C",
        bronze: { DEFAULT: "#A77B43", dark: "#7E5A2C", light: "#C9A473" },
        rule: "#D9D2C4",
        night: "#20221E",
        umber: "#4A3726",
        alert: "#9A3B2E",
        moss: "#56633F",
      },
      fontFamily: {
        serif: ['"Playfair Display"', "Georgia", "serif"],
        sans: ["Manrope", "Inter", "system-ui", "sans-serif"],
        rune: ['"Noto Sans Old Turkic"', '"Segoe UI Historic"', "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "Consolas", "monospace"],
      },
      letterSpacing: { caps: "0.18em" },
    },
  },
  plugins: [],
};
