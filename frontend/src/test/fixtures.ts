import { readFileSync } from "node:fs";
import { resolve } from "node:path";

/** Real responses recorded from the running backend (tests/fixtures). Vitest runs from the project root. */
export const fx = (name: string): string => readFileSync(resolve(process.cwd(), "tests", "fixtures", name), "utf8");
export const fxJson = <T = any>(name: string): T => JSON.parse(fx(name)) as T;     // eslint-disable-line @typescript-eslint/no-explicit-any
