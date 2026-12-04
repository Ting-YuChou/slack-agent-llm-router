import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

test("agent runtime exposes an HTTP server module", () => {
  const modulePath = fileURLToPath(new URL("../src/server.js", import.meta.url));

  assert.equal(existsSync(modulePath), true);
});

test("runtime pins the Pi 1.8.0 package set", () => {
  const packagePath = fileURLToPath(new URL("../../package.json", import.meta.url));
  const packageJson = JSON.parse(readFileSync(packagePath, "utf8"));

  assert.equal(packageJson.dependencies["@earendil-works/pi-agent-core"], "1.8.0");
  assert.equal(packageJson.dependencies["@earendil-works/pi-ai"], "1.8.0");
  assert.equal(packageJson.dependencies["@earendil-works/pi-coding-agent"], "1.8.0");
  assert.equal(packageJson.dependencies["brace-expansion"], "5.0.12");
  assert.equal(packageJson.dependencies.typebox, "1.3.27");
  assert.equal(packageJson.dependencies.undici, "8.12.4");
  // pi-coding-agent pins its own undici; the override keeps that copy on the patched direct pin.
  assert.equal(packageJson.overrides.undici, "$undici");
  // Floors for GHSA-ghv9-86vm-4v8m and GHSA-m6qr-m48x-3xhh (cross-spawn below 7.1.0, which Pi pinned before 1.8.0)
  // and GHSA-37g9-w4hg-h9qr (ws below 8.23.0, reached through the model SDKs): every copy stays on a patched release.
  assert.equal(packageJson.overrides["cross-spawn"], "7.1.2");
  assert.equal(packageJson.overrides.ws, "8.23.1");
  assert.equal(packageJson.scripts["patch-vendored-deps"], undefined);
});

test("lockfile resolves every cross-spawn and ws copy to its patched override", () => {
  const lockPath = fileURLToPath(new URL("../../package-lock.json", import.meta.url));
  const lock = JSON.parse(readFileSync(lockPath, "utf8")) as { packages: Record<string, { version?: string }> };
  const versions = (name: string) =>
    Object.entries(lock.packages)
      .filter(([location]) => location === `node_modules/${name}` || location.endsWith(`/node_modules/${name}`))
      .map(([location, entry]) => `${location}@${entry.version}`);

  assert.deepEqual(versions("cross-spawn"), ["node_modules/cross-spawn@7.1.2"]);
  assert.deepEqual(versions("ws"), ["node_modules/ws@8.23.1"]);
});

test("runtime ships explicit policy extension, plugin and skill locks, and container image", () => {
  for (const relative of [
    "../../extensions/policy.ts",
    "../../extensions/mcp-bootstrap.ts",
    "../../plugins.lock.json",
    "../../skills.lock.json",
    "../../skills/test-gap/SKILL.md",
    "../../Dockerfile.agent",
    "../../Dockerfile.mcp-gateway",
  ]) {
    assert.equal(existsSync(fileURLToPath(new URL(relative, import.meta.url))), true, relative);
  }
});

test("agent image copies every TypeScript build configuration it invokes", () => {
  const dockerfile = readFileSync(
    fileURLToPath(new URL("../../Dockerfile.agent", import.meta.url)),
    "utf8",
  );

  assert.match(dockerfile, /COPY tsconfig\.json tsconfig\.extensions\.json/);
  assert.match(dockerfile, /COPY skills \.\/skills/);
  assert.match(dockerfile, /COPY skills\.lock\.json \.\/skills\.lock\.json/);
  assert.match(dockerfile, /ENV PATH="\/opt\/pi\/node_modules\/\.bin:/);
});

test("agent image bakes in CodeGraph's tree-sitter parsers from a pinned bundle", () => {
  const dockerfile = readFileSync(fileURLToPath(new URL("../../Dockerfile.agent", import.meta.url)), "utf8");
  const [codegraphStage, runtimeStage] = dockerfile.split(/^FROM .*$/m).slice(1);
  // The agent container has no network, so a parser fetched on first use never arrives and CodeGraph indexes nothing.
  for (const stage of [codegraphStage, runtimeStage]) {
    assert.match(stage, /^ENV TREE_SITTER_LANGUAGE_PACK_CACHE_DIR=\/usr\/local\/share\/tree-sitter-language-pack$/m);
  }
  assert.match(codegraphStage, /tree_sitter_language_pack as t; t\.download\(\[[^\]]*'javascript'[^\]]*'python'/);
  for (const arch of ["x86_64", "aarch64"]) assert.match(codegraphStage, new RegExp(`${arch}\\) sum=[a-f0-9]{64} ;;`), arch);
  assert.match(codegraphStage, /sha256sum -c -/);
});

test("demo image setup refreshes the deployment image lock", () => {
  const scriptPath = fileURLToPath(new URL("../../scripts/lock-image.mjs", import.meta.url));
  assert.equal(existsSync(scriptPath), true);
  const source = readFileSync(scriptPath, "utf8");
  assert.match(source, /plugin checksum is invalid/);
  assert.match(source, /skill checksum is invalid/);
  assert.match(source, /docker.*image.*inspect/s);
  assert.match(source, /image_manifest = manifest/);
  assert.match(source, /built from a different tree/);
  // Every source the image is built from, src/ included, not only the files the container loads.
  assert.match(source, /await assertImageMatchesHost\(imageDigest, runtimeRoot\)/);
});

test("every agent-runtime base image is pinned by digest", () => {
  const root = fileURLToPath(new URL("../../", import.meta.url));
  const dockerfiles = readdirSync(root).filter(name => name.startsWith("Dockerfile."));
  assert.ok(dockerfiles.length >= 5, dockerfiles.join(","));
  for (const name of dockerfiles) {
    const froms = readFileSync(`${root}/${name}`, "utf8").split("\n").filter(line => /^FROM\s/i.test(line));
    assert.ok(froms.length > 0, name);
    for (const line of froms) assert.match(line, /^FROM\s+\S+@sha256:[a-f0-9]{64}(\s|$)/, `${name}: ${line}`);
  }
});
