import js from "@eslint/js";
import sonarjs from "eslint-plugin-sonarjs";
import globals from "globals";

export default [
    js.configs.recommended,
    {
        plugins: { sonarjs },
        rules: {
            complexity: ["error", 10],
            "sonarjs/cognitive-complexity": ["error", 15],
            "no-shadow": "error",
            "consistent-return": "error",
            "no-param-reassign": "error",
            eqeqeq: "error",
        },
    },
    {
        files: ["**/*.cjs", "contrib/external/gorisanson_qtp.js"],
        languageOptions: { sourceType: "commonjs", globals: globals.node },
    },
    {
        files: ["quoridor/ui/static/**/*.{js,mjs}"],
        languageOptions: { sourceType: "module", globals: globals.browser },
    },
];
