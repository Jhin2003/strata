/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        obsidian: "#09090B",
        surface: "#0F1014",
        card: "#14151B",
        hairline: "#1F2028",
        ink: {
          primary: "#F4F4F5",
          secondary: "#8B8D98",
          muted: "#5E606E",
        },
        accent: {
          DEFAULT: "#6366F1",
          soft: "rgba(99, 102, 241, 0.10)",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "BlinkMacSystemFont", "Segoe UI", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Menlo", "Monaco", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};
