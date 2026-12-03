/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        display: ['"Plus Jakarta Sans"', "Inter", "system-ui", "sans-serif"],
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        obsidian: {
          950: "#0B0C0B",
          900: "#0E100F",
          850: "#131514",
          800: "#1A1D1B",
          700: "#262928",
        },
        ivory: "#F4F4F0",
      },
    },
  },
  plugins: [],
};
