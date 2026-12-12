import { createServer } from "node:http";
import { basename, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [runtime, modelPath, port = "18731", contextTokens = "4096"] = process.argv.slice(2);
const contextSize = Number(contextTokens);
if (!runtime || !modelPath || !/^[1-9][0-9]{0,4}$/.test(port) || Number(port) > 65535) {
  throw new Error("Usage: node scripts/serve_mac.mjs NPM_PREFIX MODEL_PATH [PORT] [CONTEXT_TOKENS]");
}
if (!Number.isInteger(contextSize) || contextSize < 1024 || contextSize > 16384) {
  throw new Error("Context size must be an integer between 1024 and 16384 tokens.");
}
const pkg = pathToFileURL(resolve(runtime, "node_modules/node-llama-cpp/dist/index.js"));
const { getLlama, LlamaChatSession } = await import(pkg);
const llama = await getLlama({ gpu: "metal", logLevel: "warn" });
const model = await llama.loadModel({ modelPath });
const modelName = basename(modelPath, ".gguf");

const server = createServer(async (request, response) => {
  response.setHeader("Content-Type", "application/json");
  if (request.method === "GET" && request.url === "/health") {
    response.end(JSON.stringify({ ready: true }));
    return;
  }
  if (request.method !== "POST" || request.url !== "/v1/chat/completions") {
    response.writeHead(404).end(JSON.stringify({ error: "unknown route" }));
    return;
  }

  let context;
  try {
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    const data = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    context = await model.createContext({ contextSize });
    const session = new LlamaChatSession({ contextSequence: context.getSequence() });
    const content = await session.prompt(data.messages[0].content, {
      temperature: data.temperature,
      maxTokens: data.max_tokens,
    });
    response.end(JSON.stringify({ model: modelName, choices: [{ message: { content } }] }));
  } catch (error) {
    console.error(error);
    response.writeHead(500).end(JSON.stringify({ error: String(error) }));
  } finally {
    if (context) await context.dispose();
  }
});

server.listen(Number(port), "127.0.0.1", () => console.log("ready: " + modelName));
