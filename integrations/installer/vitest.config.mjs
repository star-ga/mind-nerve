import { configDefaults, defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // Vitest 4 no longer skips dist by default, and tsc compiles the tests into it.
    exclude: [...configDefaults.exclude, "dist/**"],
  },
});
