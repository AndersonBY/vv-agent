import {readFile} from "node:fs/promises";
import {fileURLToPath} from "node:url";
import Ajv from "ajv/dist/2020.js";
import standalone from "ajv/dist/standalone/index.js";
import {build} from "esbuild";

const schema = async (name) => JSON.parse(await readFile(new URL(
  `./src/generated/${name}.schema.json`, import.meta.url,
)));
const ajv = new Ajv({strict: false, code: {source: true, esm: true}});
ajv.addSchema(await schema("gateway"), "gateway");
ajv.addSchema(await schema("rpc"), "rpc");
await build({
  stdin: {
    contents: standalone(ajv, {validateOuter: "gateway", validateRpc: "rpc"}),
    resolveDir: fileURLToPath(new URL(".", import.meta.url)),
  },
  bundle: true,
  platform: "browser",
  format: "esm",
  outfile: "dist/validators.js",
});
